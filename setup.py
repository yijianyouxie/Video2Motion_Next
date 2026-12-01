r"""一键搭建 Video2Motion 的运行环境。

安装包内已经包含 ExMR 推理链（video2motion/：两套 Python runtime + 模型权重），
本脚本只负责服务端环境与自检：

  1. 建 .venv 并安装 requirements.txt（flask / numpy / av / torch）
  2. 校验 video2motion/ 的 runtime 与模型是否齐全
  3. 没有 config.py 时从 config.example.py 生成

用法：
  python setup.py              # 完整搭建
  python setup.py --venv-only  # 只建 .venv 并装依赖（Start.bat 首次启动自动用）
  python setup.py --check      # 只自检，不安装任何东西
  python setup.py --clean      # 删除运行产物（tasks/logs/临时参数文件）
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
VIDEO2MOTION = BASE / 'video2motion'
VENV = BASE / '.venv'

# 自检用的关键路径（相对 video2motion）
REQUIRED = [
    'worker_boot.py',
    'runtime/python.exe',
    'runtime_exmr/python.exe',
    'models/exmr/exmr.safetensors',
    'models/exmr/sapiens2_1b_pose.safetensors',
    'models/flowhmr/sam/model.ckpt',
    'models/handflow/hamer.ckpt',
    'models/body_models/smplx/SMPLX_NEUTRAL.npz',
    'third_party/ExMR/exmr',
    'third_party/GVHMR/hmr4d',
    'tools/bin/ffmpeg.exe',
]
# --clean 只删运行产物，不动源码与模型
CLEAN_TARGETS = [
    'tasks', 'logs', '__pycache__',
    'restart_count.txt', 'restart_reason.txt',
    'bvh_to_bip_params.txt', 'bvh_to_bip_result.txt',
    'max_export_params.txt', 'max_export_result.txt', 'max_export_log.txt',
    'video2motion/projects', 'video2motion/cache/uploads',
]


def say(msg: str = '') -> None:
    print(msg, flush=True)


# ── .venv ────────────────────────────────────────────────────────────────
def venv_python() -> Path:
    return VENV / 'Scripts' / 'python.exe'


def build_venv() -> bool:
    if venv_python().exists():
        say(f'[env] .venv 已存在: {VENV}')
        return True
    say('[env] 创建 .venv ...')
    try:
        subprocess.run([sys.executable, '-m', 'venv', str(VENV)], check=True)
    except subprocess.CalledProcessError as exc:
        say(f'[ERROR] 创建 .venv 失败: {exc}')
        return False
    say('[env] 安装依赖（首次需联网，torch 约 200MB）...')
    for args in (['-m', 'pip', 'install', '--upgrade', 'pip'],
                 ['-m', 'pip', 'install', '-r', str(BASE / 'requirements.txt')]):
        if subprocess.run([str(venv_python())] + args).returncode != 0:
            say('[ERROR] pip 安装失败，检查网络后重试:')
            say(f'        "{venv_python()}" -m pip install -r requirements.txt')
            return False
    say('[env] 依赖安装完成')
    return True


# ── 自检 ─────────────────────────────────────────────────────────────────
def check_runtime(profile: str) -> bool:
    python = VIDEO2MOTION / ('runtime_exmr' if profile == 'exmr' else 'runtime') / 'python.exe'
    if not python.exists():
        say(f'[FAIL] {profile}: 缺少 {python}')
        return False
    try:
        res = subprocess.run([str(python), '-I', '-X', 'utf8', 'worker_boot.py',
                              '--runtime-check', profile],
                             cwd=str(VIDEO2MOTION), capture_output=True, text=True,
                             encoding='utf-8', errors='replace', timeout=300)
    except Exception as exc:                    # noqa: BLE001 - 只是自检
        say(f'[FAIL] {profile}: {exc}')
        return False
    if res.returncode != 0:
        say(f'[FAIL] {profile}: {res.stderr.strip()[-300:]}')
        return False
    try:
        info = json.loads(res.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        say(f'[FAIL] {profile}: 输出无法解析')
        return False
    say(f'[ OK ] {profile}: torch={info["packages"]["torch"]} numpy={info["packages"]["numpy"]}')
    return True


def check_install() -> bool:
    ok = True
    say('[check] 环境自检')
    missing = [rel for rel in REQUIRED if not (VIDEO2MOTION / rel).exists()]
    if missing:
        ok = False
        for rel in missing:
            say(f'[FAIL] 安装包缺少 video2motion/{rel}')
    else:
        say('[ OK ] video2motion 关键文件齐全')

    python = venv_python()
    if not python.exists():
        say('[FAIL] 缺少 .venv（先运行 setup.bat）')
        ok = False
    else:
        res = subprocess.run([str(python), '-c', 'import flask,numpy,av,torch'],
                             capture_output=True, text=True)
        if res.returncode == 0:
            say('[ OK ] .venv 依赖可导入')
        else:
            say(f'[FAIL] .venv 依赖缺失: {res.stderr.strip()[-200:]}')
            ok = False

    if all((VIDEO2MOTION / rel).exists() for rel in REQUIRED):
        ok = check_runtime('shared') and ok
        ok = check_runtime('exmr') and ok
    return ok


# ── 其他 ─────────────────────────────────────────────────────────────────
def clean() -> int:
    say('[clean] 删除运行产物（源码与模型不动）')
    removed = 0
    for rel in CLEAN_TARGETS:
        target = BASE / rel
        if not target.exists():
            continue
        try:
            shutil.rmtree(target) if target.is_dir() else target.unlink()
            say(f'      - {rel}')
            removed += 1
        except OSError as exc:
            say(f'[WARN] 删不掉 {rel}: {exc}')
    say(f'[clean] 完成，处理 {removed} 项')
    return 0


def ensure_config() -> None:
    target = BASE / 'config.py'
    if target.exists():
        say('[config] config.py 已存在，保持不动')
        return
    shutil.copyfile(BASE / 'config.example.py', target)
    say('[config] 已生成 config.py（Blender / 3ds Max 路径按需修改）')


def main() -> int:
    ap = argparse.ArgumentParser(description='Video2Motion 一键搭建')
    ap.add_argument('--venv-only', action='store_true', help='只建 .venv 并装依赖')
    ap.add_argument('--check', action='store_true', help='只自检')
    ap.add_argument('--clean', action='store_true', help='删除运行产物')
    args = ap.parse_args()

    say(f'Video2Motion setup  ({BASE})')
    if args.clean:
        return clean()
    if args.check:
        return 0 if check_install() else 1

    if not build_venv():
        return 1
    ensure_config()
    if args.venv_only:
        return 0

    if not check_install():
        say('')
        say('[WARN] 自检未全部通过，服务可能无法生成动作。')
        return 1
    say('')
    say('搭建完成。下一步：双击 Start.bat（或运行 .venv\\Scripts\\python.exe app.py）')
    say('注意：BIP 导出与角色 GLB 预览还需要本机安装 3ds Max 2016，并在 config.py 里填对路径。')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        say('\n已取消')
        sys.exit(130)
