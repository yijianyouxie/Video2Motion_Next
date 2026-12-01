"""ExMR 页签执行器：驱动 video2motion 的 worker stage 链，产出 3ds Max BVH 与 SMPL npz。

网页「ExMR」页签点【生成动作】时由 app.py 以独立进程启动。本脚本只负责 video2motion 侧：

    prepare → track → exmr_preprocess → exmr_features → exmr → [correct] → export → rig
    → copy_bvh(bvh_profile=biped)      # 52 关节 Character Studio 命名
    → clean_bvh_autodesk.py --arm-only # 只做手臂 T-pose→A-pose
    → 从 smpl_params_global 导出与 GVHMR 同格式的 smpl_22.npz

BIP 导出、Blender 渲染、Max 渲染、叠加预览仍由 app.py 复用现有函数完成。

stdout 协议（供 app.py 解析）：
    @@PIPE@@{"pct": 12, "msg": "..."}    进度
    其余行原样输出，由 app.py 写进任务日志

结果文件（--result-file，JSON）：
    {"project", "bvh_biped", "bvh_ta", "npz", "frames", "fps", "result"}

用法示例：
    python exmr_pipeline.py --video2motion-dir <项目>/video2motion \\
        --video <upload.mp4> --work-dir <tasks/<id>> --result-file <tasks/<id>/exmr_result.json \\
        --camera static --smooth 1 --correction 1 --correction-mode flat --foot 0 --hand 0 \\
        --preset normal --auto-floor 1 --floor 0 --pelvis 0 --resource auto
"""
import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

PIPE_PREFIX = '@@PIPE@@'
MOCAP_PREFIX = '@@MOCAP@@'

# 每个 stage 的合理上限（秒）。ExMR 推理在 8GB 卡上可能跑很久，给足余量。
STAGE_TIMEOUT = {
    'prepare': 1800,
    'track': 3600,
    'exmr_preprocess': 7200,
    'exmr_features': 7200,
    'exmr': 7200,
    'correct': 3600,
    'export': 3600,
    'rig': 3600,
    'copy_bvh': 1800,
}

# stage → 进度区间（app.py 从 86% 之后继续渲染/BIP/叠加）
STAGE_RANGE = {
    'prepare': (3, 8),
    'track': (8, 16),
    'exmr_preprocess': (16, 24),
    'exmr_features': (24, 38),
    'exmr': (38, 62),
    'correct': (62, 72),
    'export': (72, 76),
    'rig': (76, 80),
    'copy_bvh': (80, 84),
}


class ExmrError(RuntimeError):
    pass


def emit(pct, msg):
    print(PIPE_PREFIX + json.dumps({'pct': int(pct), 'msg': msg}, ensure_ascii=False), flush=True)


def log(msg):
    print(msg, flush=True)


def stream_process(cmd, cwd, env, timeout, on_line):
    """跑子进程并逐行回调，带超时（不依赖管道 EOF）。"""
    proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                            errors='replace', bufsize=1)
    lines = queue.Queue()

    def reader():
        try:
            for raw in proc.stdout:
                lines.put(raw.rstrip('\n'))
        finally:
            lines.put(None)

    threading.Thread(target=reader, daemon=True).start()
    deadline = time.monotonic() + timeout
    try:
        while True:
            remain = deadline - time.monotonic()
            if remain <= 0:
                raise TimeoutError(f'超时 {timeout}s: {Path(cmd[0]).name} {" ".join(cmd[-2:])}')
            try:
                line = lines.get(timeout=min(remain, 1.0))
            except queue.Empty:
                continue
            if line is None:
                break
            if line:
                on_line(line)
    finally:
        if proc.poll() is None:
            proc.kill()
            try:
                proc.wait(timeout=30)
            except Exception:
                pass
    return proc.returncode


class RgbMocap:
    def __init__(self, root, env):
        self.root = Path(root)
        self.env = env
        sys.path.insert(0, str(self.root))
        from mocap.paths import worker_command
        self._worker_command = worker_command

    def command(self, stage, *args):
        return [str(a) for a in self._worker_command(stage, *map(str, args))]

    def run(self, stage, args, pct_from, pct_to, label, on_project=None):
        cmd = self.command(stage, *args)
        log(f'  [exmr] {stage}: {" ".join(cmd)}')
        emit(pct_from, label)
        state = {'pct': pct_from}

        def on_line(line):
            if line.startswith(MOCAP_PREFIX):
                try:
                    evt = json.loads(line[len(MOCAP_PREFIX):])
                except ValueError:
                    log(line)
                    return
                kind = evt.get('type')
                if kind == 'progress':
                    cur, total = evt.get('current'), evt.get('total')
                    if total and isinstance(cur, (int, float)):
                        pct = pct_from + (pct_to - pct_from) * min(1.0, cur / total)
                        if pct > state['pct']:
                            state['pct'] = pct
                            emit(pct, f'{label} {cur}/{total}')
                    elif evt.get('message'):
                        emit(state['pct'], f'{label}: {evt["message"]}')
                elif kind == 'failed':
                    raise ExmrError(evt.get('message') or f'{stage} 失败')
                elif kind == 'blocked':
                    models = ', '.join(evt.get('models') or [])
                    raise ExmrError(f'{stage} 缺少模型: {models or evt.get("message")}')
                elif kind == 'prepared' and on_project is not None:
                    on_project(evt.get('project'))
                elif kind == 'complete':
                    log(f'  [exmr] {stage} 完成 ({evt.get("elapsed", 0):.1f}s'
                        f'{" 缓存命中" if evt.get("cached") else ""})')
                return
            log(line)

        rc = stream_process(cmd, self.root, self.env, STAGE_TIMEOUT[stage], on_line)
        if rc != 0:
            raise ExmrError(f'{stage} 退出码 {rc}（详情见上面的日志）')
        return rc


def export_npz(project, result, out_path):
    """把 ExMR 的 smpl_params_global 转成 GLB 预览需要的 npz。

    只导出世界系参数（body_pose / betas / global_orient / transl）；
    smpl_params_incam 是世界系的副本、不是相机系，本仓库不使用，故不导出。
    """
    import numpy as np
    import torch

    source = Path(project) / f'{result}.pt'
    if not source.exists():
        source = Path(project) / 'hmr4d_results.pt'
    if not source.exists():
        raise ExmrError(f'找不到 ExMR 结果文件: {source}')

    data = torch.load(str(source), map_location='cpu', weights_only=False)
    glob = data['smpl_params_global']

    def arr(block, key):
        value = block[key]
        if hasattr(value, 'detach'):
            value = value.detach().cpu()
        value = np.asarray(value, dtype=np.float32)
        return value[:, 0] if value.ndim == 3 and value.shape[1] == 1 else value

    payload = {
        'body_pose': arr(glob, 'body_pose'),
        'betas': arr(glob, 'betas'),
        'global_orient': arr(glob, 'global_orient'),
        'transl': arr(glob, 'transl'),
    }
    frames = payload['body_pose'].shape[0]
    for key, value in payload.items():
        if value.shape[0] != frames:
            raise ExmrError(f'ExMR {key} 帧数不一致: {value.shape[0]} != {frames}')

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out_path), **payload)
    return frames


def main():
    ap = argparse.ArgumentParser(description='ExMR (Video2Motion) 段执行器')
    ap.add_argument('--video2motion-dir', required=True)
    ap.add_argument('--video', required=True)
    ap.add_argument('--work-dir', required=True)
    ap.add_argument('--result-file', required=True)
    ap.add_argument('--camera', choices=['static', 'moving'], default='static')
    ap.add_argument('--smooth', type=int, choices=[0, 1], default=1)
    ap.add_argument('--refine-camera', type=int, choices=[0, 1], default=0,
                    help='仅记录：本机 RGBMocap 的 Refine Camera Rotation 只影响相机显示，不改动作')
    ap.add_argument('--correction', type=int, choices=[0, 1], default=1)
    ap.add_argument('--correction-mode', choices=['flat', 'multi_level'], default='flat')
    ap.add_argument('--foot', type=int, choices=[0, 1], default=0)
    ap.add_argument('--hand', type=int, choices=[0, 1], default=0)
    ap.add_argument('--preset', choices=['weak', 'normal', 'strong'], default='normal')
    ap.add_argument('--auto-floor', type=int, choices=[0, 1], default=1)
    ap.add_argument('--floor', type=float, default=0.0)
    ap.add_argument('--pelvis', type=float, default=0.0)
    ap.add_argument('--balance', type=int, choices=[0, 1], default=1,
                    help='Apply sagittal COM-over-support balance in the correction stage')
    ap.add_argument('--spine', type=int, choices=[0, 1], default=1,
                    help='Straighten the export bind spine (rebuilds the exported skeleton)')
    ap.add_argument('--head', type=int, choices=[0, 1], default=1,
                    help='Neutralise a take-wide forward head pitch bias in the correction stage')
    ap.add_argument('--foot-orientation', type=int, choices=[0, 1], default=0,
                    help='同时启用 RGBMocap 的 Foot Orientation：整片脚尖内八(toe-in)与踝内扣(roll)回正')
    ap.add_argument('--resource', choices=['auto', 'low_memory'], default='auto')
    args = ap.parse_args()

    # smooth 也归属总开关：总开关关闭时不引入全局平滑
    smooth = args.smooth if args.correction else 0

    root = Path(args.video2motion_dir)
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)

    missing = [str(p) for p in (
        root / 'worker_boot.py',
        root / 'runtime' / 'python.exe',
        root / 'runtime_exmr' / 'python.exe',
        root / 'models' / 'exmr',
    ) if not p.exists()]
    if missing:
        raise ExmrError('video2motion 环境不完整，缺少: ' + ', '.join(missing))

    env = os.environ.copy()
    # worker_command 读的是本进程的 os.environ，必须同步写回，否则会走开发环境的
    # .venv/Scripts/python.exe（本机不存在）。
    os.environ.update({
        'RGB_MOCAP_MANAGED': '1',
        'RGB_MOCAP_COMPUTE_MODE': args.resource,
        'RGB_MOCAP_EXMR_OPTIONS': json.dumps({
            'static_camera': args.camera == 'static',
            'smoothing': 'global' if smooth else 'none',
        }),
        'PYTHONIOENCODING': 'utf-8',
        'PYTHONUTF8': '1',
    })
    env.update({k: os.environ[k] for k in
                ('RGB_MOCAP_MANAGED', 'RGB_MOCAP_COMPUTE_MODE', 'RGB_MOCAP_EXMR_OPTIONS',
                 'PYTHONIOENCODING', 'PYTHONUTF8')})

    result_kind = 'corrected_initial' if args.correction else 'initial'
    mocap = RgbMocap(root, env)

    # ── 1. prepare：把视频切成 30fps 工作片段并建立工程 ───────────────────
    log(f'[exmr] 视频: {args.video}')
    log(f'[exmr] 模型=exmr result={result_kind} camera={args.camera} '
        f'smooth={smooth} correction={args.correction} mode={args.correction_mode} '
        f'foot={args.foot} hand={args.hand} balance={args.balance} spine={args.spine} head={args.head} '
        f'foot_orientation={args.foot_orientation} preset={args.preset} '
        f'auto_floor={args.auto_floor} floor={args.floor} pelvis={args.pelvis} '
        f'resource={args.resource} refine_camera={args.refine_camera}(仅记录)')

    prepare_args = ['--video', str(Path(args.video).resolve()), '--start', '0',
                    '--motion-tool', 'exmr', '--result', result_kind]
    if args.correction:
        prepare_args += ['--correction-preset', args.preset,
                         '--correction-mode', args.correction_mode,
                         '--foot-lock', str(args.foot),
                         '--hand-lock', str(args.hand),
                         '--pelvis-offset', str(min(0.25, max(-0.25, args.pelvis))),
                         '--balance', str(args.balance),
                         '--spine', str(args.spine),
                         '--head', str(args.head)]
        # RGBMocap 的 Foot Orientation 复选框写一个 --foot-yaw 开关，worker 同时打开
        # foot_yaw(内八) 与 foot_roll(踝内扣) 两项修正。关闭时完全不传该参数，
        # 使 prepare 的 manifest/缓存签名与旧版逐字节一致。
        if args.foot_orientation:
            prepare_args += ['--foot-yaw', '1']
        if not args.auto_floor:
            prepare_args += ['--floor', str(args.floor)]

    project = {}

    def set_project(value):
        if value:
            project['path'] = Path(value)

    mocap.run('prepare', prepare_args, *STAGE_RANGE['prepare'],
              'ExMR: 准备视频与工程', on_project=set_project)
    if 'path' not in project:
        raise ExmrError('prepare 未返回工程路径')
    proj = project['path']
    log(f'[exmr] 工程: {proj}')

    # 总开关关闭时 prepare 只写 result=initial，不会生成 correction 块；
    # RGBMocap 的 rig 阶段读 spine 时缺省为 True，会照常拉直脊柱。
    # 显式写入 spine=False，让「拉直脊柱」随总开关一起关闭（同时使旧缓存失效）。
    if not args.correction:
        manifest_path = proj / 'project.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        manifest.setdefault('correction', {})['spine'] = False
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
        log('[exmr] 总开关关闭：写入 correction.spine=False，rig 不再拉直脊柱')

    # ── 2. 推理链 ─────────────────────────────────────────────────────
    plan = [('track', 'ExMR: 人体跟踪'),
            ('exmr_preprocess', 'ExMR: 身体/手/脚关键点'),
            ('exmr_features', 'ExMR: 身体与手部特征'),
            ('exmr', 'ExMR: 动作重建')]
    if args.correction:
        plan.append(('correct', 'ExMR: 接触修正'))
    plan += [('export', 'ExMR: 导出动作'), ('rig', 'ExMR: 生成角色骨架 BVH')]

    for stage, label in plan:
        stage_args = ['--project', str(proj)]
        if stage in ('correct', 'export', 'rig'):
            stage_args += ['--result', result_kind]
        mocap.run(stage, stage_args, *STAGE_RANGE[stage], label)

    # ── 3. Biped BVH 导出（copy_bvh, 52 关节 Character Studio 命名）──────
    mixamo = proj / f'{result_kind}_mixamo.json'
    if not mixamo.exists():
        raise ExmrError(f'找不到骨架元数据: {mixamo}')
    source_bvh = proj / json.loads(mixamo.read_text(encoding='utf-8'))['bvh_file']

    bvh_biped = work / 'exmr_biped.bvh'
    request = work / 'exmr_bvh_request.json'
    request.write_text(json.dumps([{
        'project': str(proj),
        'kind': result_kind,
        'source': str(source_bvh),
        'target': str(bvh_biped),
        'bvh_profile': 'biped',
        'prepend_tpose': False,
    }], ensure_ascii=False), encoding='utf-8')

    mocap.run('copy_bvh', ['--project', str(proj), '--output', str(request)],
              *STAGE_RANGE['copy_bvh'], 'ExMR: 导出 3ds Max Biped BVH')
    if not bvh_biped.exists():
        raise ExmrError('copy_bvh 未生成 BVH')

    # ── 4. 只做手臂 T-pose→A-pose（保留 52 关节，不清理骨架）─────────────
    emit(85, 'ExMR: 手臂 T-pose→A-pose')
    bvh_ta = work / 'exmr_ta.bvh'
    cleanup = Path(__file__).with_name('clean_bvh_autodesk.py')
    rc = stream_process([sys.executable, str(cleanup), str(bvh_biped), str(bvh_ta), '--arm-only'],
                        Path(__file__).parent, env, 900,
                        lambda line: log(line))
    if rc != 0 or not bvh_ta.exists():
        raise ExmrError(f'手臂 T-pose→A-pose 失败（退出码 {rc}）')

    # ── 5. 导出与 GVHMR 同格式的 npz（渲染/叠加/相机复用）────────────────
    emit(86, 'ExMR: 导出 SMPL 参数')
    npz_path = work / 'smpl_22.npz'
    frames = export_npz(proj, result_kind, npz_path)
    log(f'[exmr] npz: {npz_path} ({frames} 帧)')

    payload = {
        'project': str(proj),
        'result': result_kind,
        'bvh_biped': str(bvh_biped),
        'bvh_ta': str(bvh_ta),
        'npz': str(npz_path),
        'frames': frames,
        'fps': 30,
    }
    Path(args.result_file).write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                     encoding='utf-8')
    log(f'[exmr] 完成: {json.dumps(payload, ensure_ascii=False)}')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except ExmrError as error:
        emit(-1, str(error))
        print(f'[exmr] ERROR: {error}', file=sys.stderr, flush=True)
        sys.exit(1)
    except Exception as error:  # noqa: BLE001 - 独立进程，需把原因带回 app.py
        import traceback
        traceback.print_exc()
        emit(-1, f'{type(error).__name__}: {error}')
        sys.exit(1)
