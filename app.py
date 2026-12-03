"""Video to Motion Web UI — Flask Backend"""
import os
import re
import sys
import json
import uuid
import hashlib
import subprocess
import threading
import webbrowser
import queue
import time
import shutil
import numpy as np
from pathlib import Path
from flask import Flask, request, jsonify, render_template, send_from_directory

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 2 * 1024 * 1024 * 1024  # 单文件上传上限 2GB

# === Configuration ===
BASE_DIR = Path(__file__).parent.absolute()

# 读取本机 config.py（不入库，每台机器各一份）。缺失/异常时用自动探测结果兜底。
# config.py 内只需大写字符串常量，如 VIDEO2MOTION = r'...'。
_CONFIG = {}
if (BASE_DIR / 'config.py').exists():
    try:
        _ns = {'__file__': str(BASE_DIR / 'config.py')}
        exec((BASE_DIR / 'config.py').read_text(encoding='utf-8'), _ns)
        _CONFIG = {k: v for k, v in _ns.items()
                   if k.isupper() and isinstance(v, str)}
    except Exception as e:
        print(f"[config] 读取 config.py 失败，使用默认值: {e}")

def _cfg(name, default):
    """config.py > 环境变量 > 默认值"""
    val = _CONFIG.get(name)
    if val in (None, ''):
        val = os.environ.get(name)
    return val if val not in (None, '') else default

def _first_existing(paths):
    for p in paths:
        if p and Path(p).is_file():
            return str(p)
    return ''

def _detect_blender():
    candidates = []
    if shutil.which('blender'):
        candidates.append(shutil.which('blender'))
    for base in ('C:/Program Files/Blender Foundation', 'C:/Program Files (x86)/Blender Foundation'):
        candidates += sorted(str(p) for p in Path(base).glob('*/blender.exe'))
    return _first_existing(candidates)

def _detect_max():
    candidates = []
    if shutil.which('3dsmax'):
        candidates.append(shutil.which('3dsmax'))
    for base in ('C:/Program Files/Autodesk', 'C:/Program Files (x86)/Autodesk'):
        candidates += sorted(str(p) for p in Path(base).glob('3ds Max */3dsmax.exe'))
    return _first_existing(candidates)

TASKS_DIR = Path(_cfg('TASKS_DIR', BASE_DIR / 'tasks'))
# config.py > 环境变量 > 自动探测常见安装路径；探测不到留空，启动时给出提示
BLENDER_EXE = _cfg('BLENDER_EXE', '') or _detect_blender()
BLENDER_GLB_SCRIPT = str(BASE_DIR / 'blender_export_glb.py')
FBX_TO_GLB_SCRIPT = str(BASE_DIR / 'fbx_to_glb.py')
BLENDER_TIMEOUT = 600
# 3ds Max → BIP 导出
MAX_EXE = _cfg('MAX_EXE', '') or _detect_max()
MAX_SCRIPT = (BASE_DIR / 'bvh_to_bip.ms').as_posix()  # 正斜杠, Max 更兼容
MAX_PARAMS = BASE_DIR / 'bvh_to_bip_params.txt'
MAX_RESULT = BASE_DIR / 'bvh_to_bip_result.txt'
MAX_TIMEOUT = 300  # 5 minutes for Max biped + BVH load + BIP export
# 3D 预览：Max 角色 + BIP → FBX → Blender → GLB
MAX_EXPORT_SCRIPT = (BASE_DIR / 'max_export_fbx.ms').as_posix()
MAX_EXPORT_PARAMS = BASE_DIR / 'max_export_params.txt'
MAX_EXPORT_RESULT = BASE_DIR / 'max_export_result.txt'
MAX_EXPORT_TIMEOUT = 600
MAX_EXPORT_RETRIES = 3
# 网页「预览使用模型」选项值 → (max 文件相对路径, 角色网格节点名)
MAX_RENDER_MODELS = {
    'yingwei': ('3DModelTemplate/male/male.max', 'male'),
    'azi':     ('3DModelTemplate/female/female.max', 'female'),
}

# ── ExMR：调用随仓库携带的 video2motion/ worker 链（只含 ExMR 所需部分）────
VIDEO2MOTION = Path(_cfg('VIDEO2MOTION', BASE_DIR / 'video2motion'))
# 上传视频的暂存目录；prepare 会把它复制进 projects/<视频名>_<hash>_project/exmr/
VIDEO2MOTION_UPLOAD_DIR = Path(_cfg('VIDEO2MOTION_UPLOAD_DIR', str(VIDEO2MOTION / 'cache' / 'uploads')))
EXMR_SCRIPT = str(BASE_DIR / 'exmr_pipeline.py')
EXMR_TIMEOUT = 8 * 3600  # ExMR 推理 + 修正 + 导出的整体上限（脚本内部还有分阶段超时）

TASKS_DIR.mkdir(parents=True, exist_ok=True)

# 确保能 import 同目录的 failure_log（即使 cwd 不同）
sys.path.insert(0, str(BASE_DIR))
import failure_log

# Fix subprocess Unicode errors on Chinese Windows
_BASE_ENV = os.environ.copy()
_BASE_ENV['PYTHONIOENCODING'] = 'utf-8'
_BASE_ENV['CONDA_NO_PLUGINS'] = 'true'
_BASE_ENV['PYTHONUTF8'] = '1'

# === Task queue ===
# 严格串行：同一时刻只允许一个管线任务。所有「出队 + 置运行标记」都在 _task_lock
# 内完成，避免两个请求同时判定「空闲」后各启动一个线程（旧实现的竞态窗口）。
_task_queue = queue.Queue()
_task_lock = threading.Lock()
_task_running = False


def _take_next_locked():
    """持锁调用：没有任务在跑时取下一个并置运行标记，否则返回 None。"""
    global _task_running
    if _task_running:
        return None
    try:
        job = _task_queue.get_nowait()
    except queue.Empty:
        return None
    _task_running = True
    return job


def _launch(job):
    """启动任务线程，并保证结束时一定走 _finish_task()（即使任务函数提前 return/抛异常）。"""
    func, args = job

    def _runner():
        try:
            func(*args)
        finally:
            _finish_task()

    threading.Thread(target=_runner, daemon=True).start()


def _submit_job(func, args, progress_file=None, initial_message='正在初始化任务...'):
    """入队；队列空闲时立即启动。

    判定、出队、置位在同一把锁内，两个并发请求不会同时启动任务。
    Returns:
        (是否已启动, 前面排队的任务数)
    """
    with _task_lock:
        _task_queue.put((func, args))
        ahead = max(0, _task_queue.qsize() - 1)
        job = _take_next_locked()
        if job is not None and progress_file:
            # 先写初始进度再起线程，避免 worker 的首条进度被这里的 0% 覆盖
            write_progress(progress_file, 'generating', 0, initial_message)
    if job is not None:
        _launch(job)
    return job is not None, ahead


def _finish_task():
    """当前任务结束：在同一把锁内清标记并启动下一个，中间不留空窗。"""
    global _task_running
    with _task_lock:
        _task_running = False
        job = _take_next_locked()
    if job is not None:
        _launch(job)


# === Auto-restart on service failure ===
RESTART_EXIT_CODE = 42
RESTART_REASON = BASE_DIR / 'restart_reason.txt'


class RestartRequiredError(Exception):
    """阶段失败，需要全量重启服务。phase 用于失败记录分类。"""
    def __init__(self, phase, message):
        super().__init__(message)
        self.phase = phase
        self.message = message


def _request_restart(phase, reason, task_id=None):
    """标记服务异常并退出（退出码 42，bat 据此重启）。"""
    now = time.strftime('%Y-%m-%d %H:%M:%S')
    print(f"[restart] {now} 服务异常，重启原因: {reason}")
    try:
        RESTART_REASON.write_text(f'[{now}] 阶段失败: {reason}', encoding='utf-8')
        count = failure_log.current_restart_count() + 1
        failure_log.record_failure(phase, task_id, reason, restarted=True, restart_count=count)
    except Exception as e:
        print(f"[restart] 记录失败原因失败: {e}")
    os._exit(RESTART_EXIT_CODE)


# === Progress Reporting ===

# 进度 JSON 的内存副本：文件正在被原子替换时，轮询优先读它，避免半截 JSON。
_progress_cache = {}


def write_progress(progress_file, status, progress, message, bip_url=None,
                   glb_url=None, fps=None, frame_count=None, glb_error=None):
    """Write progress JSON for frontend polling.

    必须原子写：前端 500ms 轮询一次，而 ExMR 阶段每秒会更新多次进度；
    直接 open('w') 会先截断文件，轮询可能读到空文件/半截 JSON 导致 500。
    """
    data = {
        'status': status,
        'progress': progress,
        'message': message,
    }
    if bip_url:
        data['bip_url'] = bip_url
    if glb_url:
        data['glb_url'] = glb_url
    if fps is not None:
        data['fps'] = fps
    if frame_count is not None:
        data['frame_count'] = frame_count
    if glb_error:
        data['glb_error'] = glb_error

    path = Path(progress_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    _progress_cache[path.stem] = data

    temporary = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    try:
        with open(temporary, 'w', encoding='utf-8') as f:
            json.dump(data, f)
        # Windows 上读端短暂持有句柄时 os.replace 会失败，重试几次即可
        for attempt in range(8):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(0.01 * (attempt + 1))
    except Exception as e:
        print(f'[progress] 原子写入失败，回退直接写: {e}', file=sys.stderr)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f)
    finally:
        temporary.unlink(missing_ok=True)


def run_bip_export(bvh_path, bip_path, output_fps, spine_links, elbow_orient):
    """单独跑一次 bvh_to_bip.ms（ExMR 页签的主 BIP 走这里）。"""
    lines = [Path(bvh_path).as_posix(), Path(bip_path).as_posix(), str(output_fps),
             str(spine_links), str(elbow_orient)]
    MAX_PARAMS.write_text('\n'.join(lines + ['']), encoding='utf-8')
    if MAX_RESULT.exists():
        MAX_RESULT.unlink()
    try:
        proc = subprocess.Popen([MAX_EXE, '-q', '-silent', '-mip', '-U', 'MAXScript', MAX_SCRIPT],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                env=_BASE_ENV)
        proc.communicate(timeout=MAX_TIMEOUT)
    except Exception as e:
        return False, f'Max 调用异常: {e}'
    out = MAX_RESULT.read_text(encoding='utf-8').strip() if MAX_RESULT.exists() else ''
    if 'OK' not in out or not Path(bip_path).exists():
        return False, out[-300:]
    return True, 'OK'


# === 3D Preview (GLB) ===

def _npz_frame_count(npz_path):
    with np.load(npz_path) as d:
        return int(len(d['transl']))


def run_blender_glb(npz_path, task_dir, output_fps, tlog, progress_file,
                    pct_start=94, pct_done=98):
    """SMPL npz -> task_dir/model.glb. Non-fatal: returns (False, msg)."""
    task_dir = Path(task_dir).resolve()
    glb = task_dir / 'model.glb'
    log_path = task_dir / 'glb_blender.log'
    try:
        task_dir.mkdir(parents=True, exist_ok=True)
        glb.unlink(missing_ok=True)
        log_path.unlink(missing_ok=True)
        write_progress(progress_file, 'generating', pct_start, '正在生成 3D 预览...')
        cmd = [BLENDER_EXE, '--background', '--python', BLENDER_GLB_SCRIPT,
               '--', str(Path(npz_path)), str(glb), str(int(float(output_fps))),
               str(log_path)]
        tlog(f"GLB: {' '.join(cmd)}")
        res = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8',
                             errors='replace', timeout=BLENDER_TIMEOUT,
                             cwd=str(BASE_DIR), env=_BASE_ENV)
        out = ((res.stdout or '') + (res.stderr or '')).strip()
        if out:
            tlog(out[-1500:])
        if res.returncode != 0 or not glb.exists():
            return False, f'Blender GLB 导出失败(exit={res.returncode}): {out[-300:]}'
        write_progress(progress_file, 'generating', pct_done, '3D 预览已生成')
        return True, 'OK'
    except Exception as e:
        tlog(f'WARN: 3D preview (SMPL) failed: {e}')
        return False, str(e)


def run_max_glb(task_dir, bip_path, output_fps, render_model, frame_count,
                tlog, progress_file, pct_start=94, pct_done=98):
    """Max character + BIP -> FBX -> task_dir/model.glb. Non-fatal."""
    task_dir = Path(task_dir).resolve()
    bip_path = Path(bip_path)
    glb = task_dir / 'model.glb'
    fbx = task_dir / 'preview.fbx'
    try:
        task_dir.mkdir(parents=True, exist_ok=True)
        glb.unlink(missing_ok=True)
        fbx.unlink(missing_ok=True)
        if not bip_path.exists():
            return False, f'BIP 不存在: {bip_path}'
        if render_model not in MAX_RENDER_MODELS:
            return False, f'未知模型: {render_model}'
        max_file_rel, mesh_name = MAX_RENDER_MODELS[render_model]
        fps_i = int(float(output_fps))
        frames_i = int(frame_count)
        MAX_EXPORT_PARAMS.write_text(
            f"{bip_path.as_posix()}\n{fbx.as_posix()}\n{max_file_rel}\n{mesh_name}\n{fps_i}\n{frames_i}\n",
            encoding='utf-8')
        write_progress(progress_file, 'generating', pct_start,
                       '正在生成 3D 预览（3ds Max）...')
        result_txt = ''
        for attempt in range(1, MAX_EXPORT_RETRIES + 1):
            MAX_EXPORT_RESULT.unlink(missing_ok=True)
            try:
                res = subprocess.run(
                    [MAX_EXE, '-q', '-silent', '-mip', '-U', 'MAXScript', MAX_EXPORT_SCRIPT],
                    capture_output=True, text=True, encoding='utf-8', errors='replace',
                    timeout=MAX_EXPORT_TIMEOUT, env=_BASE_ENV)
                result_txt = (MAX_EXPORT_RESULT.read_text(encoding='utf-8').strip()
                              if MAX_EXPORT_RESULT.exists() else f'exit={res.returncode}')
            except Exception as e:
                result_txt = f'exc={e}'
            if 'OK' in result_txt:
                break
            tlog(f'[GLB] Max export attempt {attempt} failed: {result_txt[:200]}')
            time.sleep(5)
        if 'OK' not in result_txt:
            return False, f'Max FBX 导出失败: {result_txt[:300]}'
        if not fbx.exists():
            return False, f'FBX 未生成: {fbx}'
        write_progress(progress_file, 'generating', min(pct_start + 2, pct_done),
                       '正在转换 3D 预览...')
        cmd = [BLENDER_EXE, '--background', '--python', FBX_TO_GLB_SCRIPT,
               '--', str(fbx), str(glb), str(fps_i), str(task_dir / 'fbx_glb.log')]
        tlog(f"GLB: {' '.join(cmd)}")
        res = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8',
                             errors='replace', timeout=BLENDER_TIMEOUT,
                             cwd=str(BASE_DIR), env=_BASE_ENV)
        out = ((res.stdout or '') + (res.stderr or '')).strip()
        if out:
            tlog(out[-1500:])
        if res.returncode != 0 or not glb.exists():
            return False, f'FBX→GLB 失败(exit={res.returncode}): {out[-300:]}'
        fbx.unlink(missing_ok=True)
        write_progress(progress_file, 'generating', pct_done, '3D 预览已生成')
        return True, 'OK'
    except Exception as e:
        tlog(f'WARN: 3D preview (Max) failed: {e}')
        return False, str(e)


def run_preview(task_dir, npz_path, output_fps, render_model, frame_count,
                bip_path, tlog, progress_file, pct_start=94, pct_done=98):
    """Dispatch 3D preview generation for the selected model."""
    if render_model not in MAX_RENDER_MODELS:
        return run_blender_glb(npz_path, task_dir, output_fps, tlog,
                               progress_file, pct_start, pct_done)
    if bip_path is None or not Path(bip_path).exists():
        return False, 'BIP 未生成，无法生成 3D 预览'
    return run_max_glb(task_dir, bip_path, output_fps, render_model, frame_count,
                       tlog, progress_file, pct_start, pct_done)


# === ExMR 页签：RGBMocap 段 + 复用渲染链 ===

def _run_exmr_script(cmd, timeout, on_line):
    """跑 exmr_pipeline.py，逐行回调；整体超时用定时器强杀（不依赖管道 EOF）。"""
    proc = subprocess.Popen(cmd, cwd=str(BASE_DIR), env=_BASE_ENV, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                            errors='replace', bufsize=1)
    state = {'timeout': False}

    def _kill():
        state['timeout'] = True
        try:
            proc.kill()
        except Exception:
            pass

    watchdog = threading.Timer(timeout, _kill)
    watchdog.start()
    try:
        for line in iter(proc.stdout.readline, ''):
            line = line.rstrip('\n')
            if line:
                on_line(line)
        proc.wait()
    finally:
        watchdog.cancel()
    if state['timeout']:
        raise TimeoutError(f'ExMR 执行超时（{timeout}s）')
    return proc.returncode


def run_exmr_task(task_id, video_filename, task_dir, render_model='default', spine_links=4,
                  elbow_orient=1, camera='static', smooth=True, refine_camera=False,
                  correction=True, correction_mode='flat', foot=False, hand=False,
                  preset='normal', auto_floor=True, floor=0.0, pelvis=0.0, resource='auto', balance=True, spine=True, head=True,
                  foot_orientation=False):
    """ExMR 管线：RGBMocap 出 BIP + npz，再走 GLB 预览链。"""
    from convert_npz_22to24 import convert_npz_22to24

    progress_file = str(TASKS_DIR / f'{task_id}.json')
    log_file = str(TASKS_DIR / f'{task_id}.log')

    def tlog(msg):
        ts = time.strftime('%H:%M:%S')
        line = f"[{ts}] {msg}"
        print(line)
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(line + '\n')

    tlog(f"Task started (ExMR): {task_id}")
    tlog("用户参数: "
         f"video={video_filename}, render_model={render_model}, "
         f"camera={camera}, smooth={smooth}, refine_camera={refine_camera}(仅记录), "
         f"correction={correction}, correction_mode={correction_mode}, foot={foot}, hand={hand}, "
         f"preset={preset}, auto_floor={auto_floor}, floor={floor}, pelvis={pelvis}, "
         f"resource={resource}, balance={balance}, spine={spine}, head={head}, foot_orientation={foot_orientation}, "
         f"spine_links={spine_links}, elbow_orient={elbow_orient}")

    task_dir = Path(task_dir)
    task_dir.mkdir(parents=True, exist_ok=True)
    phase = failure_log.PHASE_EXMR

    try:
        video_path = VIDEO2MOTION_UPLOAD_DIR / video_filename
        if not video_path.exists():
            raise RuntimeError(f'上传的视频不存在（可能已被清理）: {video_path}')

        result_file = task_dir / 'exmr_result.json'
        result_file.unlink(missing_ok=True)
        work_dir = task_dir.resolve()

        cmd = [sys.executable, EXMR_SCRIPT,
               '--video2motion-dir', str(VIDEO2MOTION),
               '--video', str(video_path),
               '--work-dir', str(work_dir),
               '--result-file', str(work_dir / 'exmr_result.json'),
               '--camera', camera,
               '--smooth', '1' if smooth else '0',
               '--refine-camera', '1' if refine_camera else '0',
               '--correction', '1' if correction else '0',
               '--correction-mode', correction_mode,
               '--foot', '1' if foot else '0',
               '--hand', '1' if hand else '0',
               '--preset', preset,
               '--auto-floor', '1' if auto_floor else '0',
               '--floor', str(floor),
               '--pelvis', str(pelvis),
               '--balance', '1' if balance else '0',
               '--spine', '1' if spine else '0',
               '--head', '1' if head else '0',
               '--foot-orientation', '1' if foot_orientation else '0',
               '--resource', resource]
        tlog(f"ExMR: {' '.join(cmd)}")

        pct_state = {'pct': 0}

        def on_line(line):
            if line.startswith('@@PIPE@@'):
                try:
                    evt = json.loads(line[len('@@PIPE@@'):])
                except ValueError:
                    tlog(line)
                    return
                pct, msg = evt.get('pct'), evt.get('msg') or ''
                if isinstance(pct, (int, float)) and pct >= 0:
                    pct = int(max(pct_state['pct'], min(86, pct)))
                    pct_state['pct'] = pct
                    write_progress(progress_file, 'generating', pct, msg)
                    tlog(f'[exmr] {msg}')
                else:
                    tlog(f'[exmr] ERROR: {msg}')
                return
            tlog(line)

        rc = _run_exmr_script(cmd, EXMR_TIMEOUT, on_line)
        if rc != 0 or not result_file.exists():
            raise RuntimeError(f'ExMR 执行失败（退出码 {rc}），详见 tasks/{task_id}.log')

        info = json.loads(result_file.read_text(encoding='utf-8'))
        bvh_ta = Path(info['bvh_ta'])
        npz_22 = Path(info['npz'])
        output_fps = str(int(info.get('fps') or 30))
        project = Path(info['project'])
        tlog(f"ExMR 工程: {project}")
        tlog(f"Biped BVH: {info['bvh_biped']}")
        tlog(f"T→A BVH: {bvh_ta}")
        tlog(f"SMPL npz: {npz_22}")

        # ── BIP（主产物，失败致命）─────────────────────────────────────
        write_progress(progress_file, 'generating', 88, '正在 3ds Max 中生成 BIP 文件...')
        bip_path = task_dir / 'motion.bip'
        bip_ok, bip_msg = run_bip_export(bvh_ta, bip_path, output_fps, spine_links, elbow_orient)
        tlog(f"3ds Max result: {bip_msg}")
        if not bip_ok or not bip_path.exists():
            raise RestartRequiredError(failure_log.PHASE_MAX_BIP,
                                       f'3ds Max BIP 导出失败: {bip_msg}')
        bip_url = f'/api/bip/{task_id}'

        # ── 22→24 关节（供渲染/叠加/真实骨长复用）──────────────────────
        write_progress(progress_file, 'generating', 90, '正在转换骨骼数据 (22→24关节)...')
        npz_local = task_dir / 'smpl_22.npz'
        if npz_22.resolve() != npz_local.resolve():
            shutil.copy2(str(npz_22), str(npz_local))
        npz_24_path = task_dir / 'smpl_24.npz'
        convert_npz_22to24(str(npz_local), str(npz_24_path))
        tlog('ExMR: 跳过 2D 重投影精修（ExMR npz 不含 kp2d）')
        npz_24_render = npz_24_path

        # ── 3D preview (GLB) ──────────────────────────────────────────
        frame_count = _npz_frame_count(task_dir / 'smpl_24.npz')
        preview_ok, preview_msg = run_preview(
            task_dir, npz_24_render, output_fps, render_model, frame_count,
            bip_path if render_model in MAX_RENDER_MODELS else None,
            tlog, progress_file, 94, 98)
        glb_url = f'/api/glb/{task_id}' if preview_ok else None
        if not preview_ok:
            tlog(f'WARN: 3D preview skipped: {preview_msg}')
        write_progress(progress_file, 'completed', 100, '处理完成！',
                       bip_url=bip_url, glb_url=glb_url, fps=int(float(output_fps)),
                       frame_count=frame_count,
                       glb_error=None if preview_ok else preview_msg[:200])
        failure_log.reset_restart_counter()

    except RestartRequiredError as e:
        import traceback as _tb
        tlog(f"RESTART-REQUIRED [{e.phase}]: {e}")
        tlog(_tb.format_exc())
        write_progress(progress_file, 'error', 0, f'处理失败，服务将重启: {str(e)[:150]}')
        _request_restart(e.phase, str(e), task_id)
    except Exception as e:
        import traceback as _tb
        _tb.print_exc()
        tlog(f"ERROR: {e}")
        tlog(_tb.format_exc())
        failure_log.record_failure(phase, task_id, str(e)[:200])
        write_progress(progress_file, 'error', 0, f'处理失败: {str(e)[:200]}')


# === Routes ===

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/version')
def api_version():
    """读取管线版本文件（version.json），供网页右上角显示。

    每次请求都重新读文件，改版本号后刷新页面即生效，无需重启服务。
    """
    path = BASE_DIR / 'version.json'
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return jsonify({'version': '未知', 'date': '', 'notes': ''})
    except Exception as e:
        print(f"[version] 读取 version.json 失败: {e}")
        return jsonify({'version': '未知', 'date': '', 'notes': ''})
    return jsonify({
        'version': str(data.get('version', '未知')),
        'date': str(data.get('date', '')),
        'notes': str(data.get('notes', '')),
    })


@app.route('/api/software-status')
def api_software_status():
    """Blender / 3ds Max 是否已安装并配置，供 3D 预览区给出提示。"""
    def ready(path):
        return bool(path) and Path(path).is_file()
    return jsonify({
        'blender': {'ok': ready(BLENDER_EXE), 'path': BLENDER_EXE or ''},
        'max': {'ok': ready(MAX_EXE), 'path': MAX_EXE or ''},
    })


def _safe_video_stem(name):
    """把上传文件的原名清洗成可用作文件/工程名前缀的短标签。

    RGBMocap 的工程目录直接取自源文件名（projects/<原名>_<key>_project），
    所以这里保留原视频名，方便在 RGBMocap 里一眼看出对应哪个素材。
    """
    stem = Path(name or '').stem
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', stem)
    stem = re.sub(r'\s+', ' ', stem).strip(' .')
    return stem[:40].rstrip(' .')


@app.route('/api/video-info', methods=['POST'])
def api_video_info():
    """Accept video upload, return FPS info. File is saved for later use.

    上传到 RGBMocap 的上传暂存目录，供 ExMR worker 直接读取。
    """
    if 'video' not in request.files:
        return jsonify({'error': '请上传视频文件'}), 400

    video_file = request.files['video']
    if not video_file.filename:
        return jsonify({'error': '请选择视频文件'}), 400

    ext = Path(video_file.filename).suffix.lower()

    if not VIDEO2MOTION.exists():
        return jsonify({'error': f'video2motion 目录不存在: {VIDEO2MOTION}'}), 400
    input_dir = VIDEO2MOTION_UPLOAD_DIR
    # 用「原文件名+大小+修改时间」生成稳定名字：同一素材重复上传不产生新文件，
    # 从而复用 RGBMocap 的工程与缓存（project_key 含文件 mtime）。
    # 前缀保留原视频名，RGBMocap 的工程目录名因此可读。
    file_key = request.form.get('file_key') or uuid.uuid4().hex
    digest = hashlib.sha1(file_key.encode('utf-8')).hexdigest()[:8]
    stem = _safe_video_stem(request.form.get('orig_name') or video_file.filename)
    safe_name = f'{stem}_{digest}{ext}' if stem else f'web_{digest}{ext}'

    input_dir.mkdir(parents=True, exist_ok=True)
    video_path = input_dir / safe_name
    temp_path = input_dir / f'.{safe_name}.partial'
    video_file.save(str(temp_path))
    if video_path.exists() and video_path.stat().st_size == temp_path.stat().st_size:
        temp_path.unlink(missing_ok=True)   # 同一文件：保留原 mtime，工程缓存继续有效
    else:
        os.replace(temp_path, video_path)

    try:
        import av
        container = av.open(str(video_path), mode='r')
        video_stream = container.streams.video[0]
        fps = float(video_stream.average_rate)
        duration = float(video_stream.duration * video_stream.time_base) if video_stream.duration else None
        if duration is None and container.duration:
            duration = float(container.duration) / av.time_base
        container.close()
        duration_str = f'{int(duration // 60)}分{int(duration % 60)}秒' if duration else ''
        return jsonify({
            'fps': round(fps, 2),
            'filename': safe_name,
            'size': video_path.stat().st_size,
            'duration_str': duration_str,
            'duration_sec': round(duration, 1) if duration else None,
        })
    except Exception as e:
        video_path.unlink(missing_ok=True)
        return jsonify({'error': f'无法解析视频: {str(e)[:200]}'}), 400


@app.route('/api/demo-use', methods=['POST'])
def api_demo_use():
    """把 static/demo/ 下的示例视频注册到上传目录，供 /api/generate 直接使用。

    浏览器只传示例文件名，文件在服务器端复制，避免「远端下载到浏览器再上传回远端」
    的往返流量。返回值与 /api/video-info 一致。
    """
    name = request.form.get('name', '')

    ext = Path(name).suffix.lower()
    if ext not in ('.mp4', '.webm', '.mov', '.mkv', '.avi'):
        return jsonify({'error': '不支持的示例视频格式'}), 400
    stem = _safe_video_stem(name)
    if not stem:
        return jsonify({'error': '无效的示例名称'}), 400

    # 只允许 static/demo/ 下的文件，防止路径穿越
    demo_dir = (BASE_DIR / 'static' / 'demo').resolve()
    demo_path = (demo_dir / f'{stem}{ext}').resolve()
    if demo_dir not in demo_path.parents or not demo_path.is_file():
        return jsonify({'error': f'示例视频不存在: {stem}{ext}'}), 400

    if not VIDEO2MOTION.exists():
        return jsonify({'error': f'video2motion 目录不存在: {VIDEO2MOTION}'}), 400
    input_dir = VIDEO2MOTION_UPLOAD_DIR
    # 与 /api/video-info 相同的稳定命名：同一示例重复注册得到同一文件名，
    # 保留文件 mtime，RGBMocap 工程与缓存可继续复用。
    digest = hashlib.sha1(f'demo:{stem}{ext}'.encode('utf-8')).hexdigest()[:8]
    safe_name = f'{stem}_{digest}{ext}'

    input_dir.mkdir(parents=True, exist_ok=True)
    video_path = input_dir / safe_name
    if not (video_path.exists() and video_path.stat().st_size == demo_path.stat().st_size):
        shutil.copy2(str(demo_path), str(video_path))

    fps = 30.0
    duration = None
    duration_str = ''
    try:
        import av
        container = av.open(str(video_path), mode='r')
        video_stream = container.streams.video[0]
        fps = float(video_stream.average_rate)
        duration = (float(video_stream.duration * video_stream.time_base)
                    if video_stream.duration else None)
        if duration is None and container.duration:
            duration = float(container.duration) / av.time_base
        container.close()
        duration_str = f'{int(duration // 60)}分{int(duration % 60)}秒' if duration else ''
    except ImportError:
        # 环境未安装 av：注册仍然有效，仅 fps/时长用默认值
        pass
    except Exception as e:
        video_path.unlink(missing_ok=True)
        return jsonify({'error': f'无法解析示例视频: {str(e)[:200]}'}), 400

    return jsonify({
        'fps': round(fps, 2),
        'filename': safe_name,
        'size': video_path.stat().st_size,
        'duration_str': duration_str,
        'duration_sec': round(duration, 1) if duration else None,
    })


def _enqueue_exmr(task_id, task_dir, safe_name):
    """校验 ExMR 参数，放进串行任务队列。"""
    def flag(name, default):
        return request.form.get(name, 'true' if default else 'false').lower() == 'true'

    def number(name, default, low, high):
        try:
            value = float(request.form.get(name, str(default)))
        except (TypeError, ValueError):
            value = default
        return max(low, min(high, value))

    render_model = request.form.get('render_model', 'default')
    if render_model not in ('default', *MAX_RENDER_MODELS):
        render_model = 'default'

    try:
        spine_links = int(request.form.get('spine_links', '4'))
    except (TypeError, ValueError):
        spine_links = 4
    if spine_links not in (2, 3, 4):
        spine_links = 4

    try:
        elbow_orient = int(request.form.get('elbow_orient', '1'))
    except (TypeError, ValueError):
        elbow_orient = 1
    if elbow_orient not in (0, 1):
        elbow_orient = 1

    camera = request.form.get('camera', 'static')
    if camera not in ('static', 'moving'):
        camera = 'static'

    correction_mode = request.form.get('correction_mode', 'flat')
    if correction_mode not in ('flat', 'multi_level'):
        correction_mode = 'flat'

    preset = request.form.get('preset', 'normal')
    if preset not in ('weak', 'normal', 'strong'):
        preset = 'normal'

    resource = request.form.get('resource', 'auto')
    if resource not in ('auto', 'low_memory'):
        resource = 'auto'

    params = dict(
        render_model=render_model,
        spine_links=spine_links,
        elbow_orient=elbow_orient,
        camera=camera,
        smooth=flag('smooth', True),
        refine_camera=flag('refine_camera', False),
        correction=flag('correction', True),
        correction_mode=correction_mode,
        foot=flag('foot', False),
        hand=flag('hand', False),
        preset=preset,
        auto_floor=flag('auto_floor', True),
        floor=number('floor', 0.0, -10.0, 10.0),
        pelvis=number('pelvis_offset', 0.0, -0.25, 0.25),
        resource=resource,
        balance=flag('balance', True),
        spine=flag('spine', True),
        head=flag('head', True),
        foot_orientation=flag('foot_orientation', False),
    )
    print(f"[Task {task_id}] ExMR 用户参数: {params}")

    def job():
        run_exmr_task(task_id, safe_name, task_dir, **params)

    progress_file = str(TASKS_DIR / f'{task_id}.json')
    started, ahead = _submit_job(job, (), progress_file=progress_file)
    if started:
        return jsonify({'task_id': task_id, 'status': 'generating'})

    write_progress(progress_file, 'queued', 0, f'排队中... 前面还有 {ahead} 个任务')
    return jsonify({'task_id': task_id, 'status': 'queued', 'position': ahead + 1})


@app.route('/api/generate', methods=['POST'])
def api_generate():
    """Accept video upload and start processing."""
    task_id = uuid.uuid4().hex
    task_dir = TASKS_DIR / task_id
    task_dir.mkdir(parents=True, exist_ok=True)

    input_dir = VIDEO2MOTION_UPLOAD_DIR

    # Video source: pre-uploaded filename takes priority, then direct upload
    safe_name = request.form.get('filename', '')
    if safe_name:
        # Pre-uploaded by /api/video-info — verify it exists
        if '..' in safe_name or '/' in safe_name:
            return jsonify({'error': '无效的文件名'}), 400
        video_path = input_dir / safe_name
        if not video_path.exists():
            return jsonify({'error': '视频文件已过期，请重新上传'}), 400
        print(f"[Task {task_id}] Using pre-uploaded video: {video_path}")
    else:
        if 'video' not in request.files:
            return jsonify({'error': '请上传视频文件'}), 400
        video_file = request.files['video']
        if not video_file.filename:
            return jsonify({'error': '请选择视频文件'}), 400
        allowed_exts = {'.mp4', '.avi', '.mov', '.mkv', '.webm', '.gif'}
        ext = Path(video_file.filename).suffix.lower()
        if ext not in allowed_exts:
            return jsonify({'error': f'不支持的视频格式: {ext}，请上传 {", ".join(sorted(allowed_exts))}'}), 400
        stem = _safe_video_stem(video_file.filename)
        safe_name = f'{stem}_{task_id[:8]}{ext}' if stem else f'web_{task_id[:8]}{ext}'
        video_path = input_dir / safe_name
        input_dir.mkdir(parents=True, exist_ok=True)
        video_file.save(str(video_path))
        print(f"[Task {task_id}] Video saved: {video_path} ({video_path.stat().st_size} bytes)")

    return _enqueue_exmr(task_id, task_dir, safe_name)


@app.route('/api/progress/<task_id>')
def api_progress(task_id):
    """Return current task progress as JSON."""
    if '..' in task_id or '/' in task_id:
        return jsonify({'status': 'error', 'message': 'Invalid task_id'}), 400

    progress_file = TASKS_DIR / f'{task_id}.json'
    data = None
    try:
        with open(progress_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        data = _progress_cache.get(task_id)
        if data is None:
            return jsonify({'status': 'not_found', 'message': '任务不存在'}), 404
    except (OSError, ValueError):
        # 文件正在被替换/内容不完整：回退到内存副本，绝不让前端拿到 HTML 错误页
        data = _progress_cache.get(task_id)
        if data is None:
            return jsonify({'status': 'generating', 'progress': 0, 'message': '读取进度中...'})
    return jsonify(data)


@app.route('/api/glb/<task_id>')
def api_glb(task_id):
    """Serve the generated GLB preview."""
    if '..' in task_id or '/' in task_id:
        return jsonify({'error': 'Invalid task_id'}), 400

    task_dir = TASKS_DIR / task_id
    if not (task_dir / 'model.glb').exists():
        return jsonify({'error': 'GLB 文件未找到'}), 404

    return send_from_directory(
        str(task_dir), 'model.glb',
        mimetype='model/gltf-binary',
        as_attachment=False,
        conditional=True,
    )


@app.route('/api/bip/<task_id>')
def api_bip(task_id):
    """Serve the generated BIP file as download."""
    if '..' in task_id or '/' in task_id:
        return jsonify({'error': 'Invalid task_id'}), 400

    task_dir = TASKS_DIR / task_id
    bip_file = task_dir / 'motion.bip'
    if not bip_file.exists():
        return jsonify({'error': 'BIP 文件未找到'}), 404

    return send_from_directory(
        str(task_dir), 'motion.bip',
        as_attachment=True,
        mimetype='application/octet-stream',
    )


# === Main ===

if __name__ == '__main__':
    RESTART_REASON.unlink(missing_ok=True)  # 清掉上次残留, 避免崩溃去重失效

    # Port: command line arg > PORT env var > default 8000
    env_port = os.environ.get('PORT', '')
    port = int(sys.argv[1]) if len(sys.argv) > 1 else (int(env_port) if env_port else 8000)

    print(f"\n{'='*60}")
    print(f"Video to Motion Web UI (ExMR)")
    print(f"  Project dir: {BASE_DIR}")
    print(f"  Tasks dir:   {TASKS_DIR}")
    print(f"  Video2Motion: {VIDEO2MOTION}")
    blender_ok = bool(BLENDER_EXE) and Path(BLENDER_EXE).is_file()
    max_ok = bool(MAX_EXE) and Path(MAX_EXE).is_file()
    print(f"  Blender:     {BLENDER_EXE or '(未找到)'}")
    print(f"  3ds Max:     {MAX_EXE or '(未找到)'}")
    print(f"  Web URL:     http://127.0.0.1:{port}")
    if not blender_ok:
        print("  [提示] 未找到 Blender：默认模型的 3D 预览不可用。")
        print("         下载：https://www.blender.org/download/ （另需 smpl_blender_addon）")
        print("         安装后在 config.py 设置 BLENDER_EXE；详见 README「配置 Blender / 3ds Max 可执行文件路径」")
    if not max_ok:
        print("  [提示] 未找到 3ds Max：BIP 导出与「男/女」预览不可用。")
        print("         获取：https://www.autodesk.com/products/3ds-max/overview")
        print("         安装后在 config.py 设置 MAX_EXE；详见 README「配置 Blender / 3ds Max 可执行文件路径」")
    print(f"{'='*60}\n")

    # 登记用户手动放到位的模型（校验 sha256 后补 receipt），避免只用 Web UI
    # 而无法操作 Model Manager 时，模型文件已在正确位置却仍被判为未就绪。
    try:
        sys.path.insert(0, str(VIDEO2MOTION))
        from mocap.models import register_manual_files
        register_manual_files(emit=print)
    except Exception as e:
        print(f"[models] 自动登记模型时跳过: {e}")

    # 端口就绪后自动打开浏览器，避免首次启动看到“无法连接”页
    threading.Timer(1.5, lambda: webbrowser.open(f'http://127.0.0.1:{port}')).start()
    try:
        app.run(host='127.0.0.1', port=port, debug=False)
    except KeyboardInterrupt:
        print("\n[service] 收到 Ctrl+C，正常停止（不触发自动重启）...")
        sys.exit(0)
