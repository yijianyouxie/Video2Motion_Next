r"""一键搭建 Video2Motion 的运行环境。

不带参数运行时一步做完四件事（已完成的会跳过）：

  1. 网页环境：建 .venv 并安装 requirements.txt（flask / numpy / av / torch）
  2. ffmpeg / ffprobe：下载到 video2motion/tools/bin（约 114MB）
  3. 推理 runtime：按 runtime-lock.json 重建两套 Python 环境（约 10.5GB）
  4. 模型权重：按固定 URL + sha256 下载可公开获取的权重（约 9.4GB）

随后做一次自检，并生成 config.py。需要许可协议 / 登录的文件只打印指引。

用法：
  python setup.py              # 完整搭建
  python setup.py --venv-only  # 只建 .venv 并装依赖（Start.bat 首次启动自动用）
  python setup.py --fetch-tools    # 下载 ffmpeg / ffprobe 到 video2motion/tools/bin
  python setup.py --download   # 下载可公开获取的模型权重（约 9.4GB，断点续传 + sha256）
  python setup.py --build-runtime  # 按 runtime-lock.json 重建两套推理 runtime（7.6GB 下载）
  python setup.py --check      # 只自检，不安装任何东西
  python setup.py --clean      # 删除运行产物（tasks/logs/临时参数文件）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parent
VIDEO2MOTION = BASE / 'video2motion'
VENV = BASE / '.venv'

# 自检用的关键路径（相对 video2motion）
REQUIRED = [
    'worker_boot.py',
    'runtime/python.exe',
    'runtime_exmr/python.exe',
    'third_party/ExMR/exmr',
    'third_party/GVHMR/hmr4d',
    # 人体跟踪
    'models/yolo/yolov8x.pt',
    # 关键点 / 动作重建
    'models/exmr/config.json',
    'models/exmr/exmr.safetensors',
    'models/exmr/sapiens2_1b_pose.safetensors',
    # 身体/手部特征（SAM 3D Body + HaMeR）
    'models/flowhmr/sam/model.ckpt',
    'models/flowhmr/sam/model_config.yaml',
    'models/flowhmr/sam/assets/mhr_model.pt',
    'models/handflow/hamer.ckpt',
    'models/handflow/mano_mean_params.npz',
    # 人体模型
    'models/body_models/smplx/SMPLX_NEUTRAL.npz',
    'models/body_models/mano/MANO_RIGHT.pkl',
]
# --clean 只删运行产物，不动源码与模型
CLEAN_TARGETS = [
    'tasks', 'logs', '__pycache__',
    'restart_count.txt', 'restart_reason.txt',
    'bvh_to_bip_params.txt', 'bvh_to_bip_result.txt',
    'max_export_params.txt', 'max_export_result.txt', 'max_export_log.txt',
    'video2motion/projects', 'video2motion/cache/uploads',
]


# ── 可自动下载的模型权重（rel 相对 video2motion/models）──────────────
HUB = 'https://huggingface.co'
EXMR_REV = '8debd2e34262fcc63384f7e04d39ca784b0aec21'
SAPIENS_REV = 'f5fed8b97b99698d5eea1d14ff0855d0b4c3f000'
WEIGHTS = [
    dict(rel='exmr/config.json',
         url=f'{HUB}/twehrbein/ExMR/resolve/{EXMR_REV}/config.json',
         sha256='b29ad86d7916a7f54154c1a20fb07d3bc9d794da4d671c88ba0cf75a5cec8c43', min_mb=0),
    dict(rel='exmr/exmr.safetensors',
         url=f'{HUB}/twehrbein/ExMR/resolve/{EXMR_REV}/exmr.safetensors',
         sha256='8d3947310c30444ec59dae4662574d7a32bf83af30320eeac87146529ff2fda5', min_mb=225),
    dict(rel='exmr/sapiens2_1b_pose.safetensors',
         url=f'{HUB}/facebook/sapiens2-pose-1b/resolve/{SAPIENS_REV}/sapiens2_1b_pose.safetensors',
         sha256='2dab7014a17e99e460c18817325a71dd7a81ce48d87027f01c2ee7d7b3af969f', min_mb=5797),
    dict(rel='handflow/hamer.ckpt',
         url=f'{HUB}/spaces/geopavlakos/HaMeR/resolve/main/_DATA/hamer_ckpts/checkpoints/hamer.ckpt',
         sha256='e5cc06f294d88a92de24e603480aab04de532b49f0e08200804ee7d90e16f53', min_mb=2564),
    dict(rel='handflow/mano_mean_params.npz',
         url=f'{HUB}/spaces/geopavlakos/HaMeR/resolve/main/_DATA/data/mano_mean_params.npz',
         sha256='efc0ec58e4a5cef78f3abfb4e8f91623b8950be9eff8b8e0dbb0d036ebc63988', min_mb=0),
    dict(rel='yolo/yolov8x.pt',
         url='https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8x.pt',
         sha256='c4d5a3f000d771762f03fc8b57ebd0aae324aeaefdd6e68492a9c4470f2d1e8b', min_mb=130),
]
# 需要人工获取（许可协议 / 登录），脚本只打印指引
MANUAL = [
    ('flowhmr/sam/model.ckpt', '2.1 GB', 'https://huggingface.co/facebook/sam-3d-body-dinov3'),
    ('flowhmr/sam/model_config.yaml', '1.5 KB', 'https://huggingface.co/facebook/sam-3d-body-dinov3'),
    ('flowhmr/sam/assets/mhr_model.pt', '696 MB', 'https://huggingface.co/facebook/sam-3d-body-dinov3'),
    ('body_models/smplx/SMPLX_NEUTRAL.npz', '104 MB', 'https://smpl-x.is.tue.mpg.de/'),
    ('body_models/mano/MANO_RIGHT.pkl', '3.8 MB', 'https://mano.is.tue.mpg.de/'),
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


# ── 下载 ─────────────────────────────────────────────────────────────────
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def receipt_ok(path: Path) -> bool:
    receipt = path.with_suffix(path.suffix + '.receipt.json')
    try:
        data = json.loads(receipt.read_text(encoding='utf-8'))
        stat = path.stat()
        return data.get('stat') == [stat.st_size, stat.st_mtime_ns]
    except (OSError, ValueError):
        return False


def fetch(url: str, dest: Path, sha256: str, min_mb: int) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + '.part')
    have = part.stat().st_size if part.exists() else 0
    request = urllib.request.Request(url, headers={'User-Agent': 'Video2Motion-setup'})
    if have:
        request.add_header('Range', f'bytes={have}-')
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            total = int(response.headers.get('Content-Length') or 0) + have
            mode = 'ab' if have and response.status == 206 else 'wb'
            if mode == 'wb':
                have = 0
            done = have
            mark = 0
            with part.open(mode) as out:
                while True:
                    chunk = response.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    done += len(chunk)
                    if done - mark >= 200 * 1024 * 1024:
                        mark = done
                        pct = f' / {total/1048576:.0f} MB' if total else ''
                        say(f'      {done/1048576:.0f} MB' + pct)
    except Exception as exc:                     # noqa: BLE001 - 网络错误统一提示
        say(f'[FAIL] 下载失败 {dest.name}: {exc}')
        return False
    if min_mb and part.stat().st_size < min_mb * 1024 * 1024:
        say(f'[FAIL] {dest.name} 体积异常，可能没下完，重跑会断点续传')
        return False
    if sha256:
        actual = sha256_file(part)
        if actual != sha256:
            say(f'[FAIL] {dest.name} 校验失败: {actual[:16]}…（已删除，请重试）')
            part.unlink(missing_ok=True)
            return False
    shutil.move(str(part), str(dest))
    stat = dest.stat()
    dest.with_suffix(dest.suffix + '.receipt.json').write_text(
        json.dumps({'source': url, 'sha256': sha256 or '',
                    'stat': [stat.st_size, stat.st_mtime_ns],
                    'manual_import': False}, ensure_ascii=False, indent=2),
        encoding='utf-8')
    return True


def download_weights() -> bool:
    models = VIDEO2MOTION / 'models'
    say('[download] 自动下载可公开获取的权重（约 9.4GB，支持断点续传）')
    ok = True
    for item in WEIGHTS:
        dest = models / item['rel']
        if receipt_ok(dest):
            say(f'[ok  ] 已存在: {item["rel"]}')
            continue
        say(f'[get ] {item["rel"]}')
        ok = fetch(item['url'], dest, item['sha256'], item['min_mb']) and ok
    missing = [rel for rel, _, _ in MANUAL if not (models / rel).exists()]
    if missing:
        say('')
        say('[manual] 以下文件需自行下载后放到对应位置（许可协议限制，脚本不代下）：')
        for rel, size, page in MANUAL:
            if rel in missing:
                say(f'    video2motion/models/{rel:<38} {size:<8} {page}')
        say('    放好后重新运行 setup.bat --check 复核。')
    return ok


# ── ffmpeg ───────────────────────────────────────────────────────────────
FFMPEG_URL = 'https://www.gyan.dev/ffmpeg/builds/packages/ffmpeg-9.1-essentials_build.zip'
FFMPEG_SHA256 = 'b9bbbb3acece000cbeec994f856649354e52c773807841e78908374b24d658fd'
FFMPEG_BYTES = 119467219


def download_file(url: str, dest: Path, sha256: str, expected: int) -> bool:
    part = dest.with_suffix(dest.suffix + '.part')
    if part.is_file() and sha256_file(part) == sha256:
        part.replace(dest)
        return True
    have = part.stat().st_size if part.is_file() else 0
    request = urllib.request.Request(url, headers={'User-Agent': 'Video2Motion-setup'})
    if have:
        request.add_header('Range', f'bytes={have}-')
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            total = int(response.headers.get('Content-Length') or 0) + have
            mode = 'ab' if have and response.status == 206 else 'wb'
            done = have if mode == 'ab' else 0
            mark = 0
            with part.open(mode) as out:
                while True:
                    chunk = response.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    done += len(chunk)
                    if done - mark >= 20 * 1024 * 1024:
                        mark = done
                        pct = f' / {total/1048576:.0f} MB' if total else ''
                        say(f'      {done/1048576:.0f} MB' + pct)
    except Exception as exc:                     # noqa: BLE001 - 网络错误统一提示
        say(f'[FAIL] 下载失败: {exc}')
        return False
    size = part.stat().st_size
    if size < expected:
        say(f'[FAIL] 下载未完成（{size/1048576:.0f} / {expected/1048576:.0f} MB），重跑会接着下')
        return False
    if sha256_file(part) != sha256:
        part.unlink(missing_ok=True)
        say('[FAIL] ffmpeg 压缩包 sha256 不匹配，已删除，请重试')
        return False
    part.replace(dest)
    return True


def extract_tools(archive: Path, target: Path) -> bool:
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for member in z.namelist():
            name = member.rsplit('/', 1)[-1]
            if name in ('ffmpeg.exe', 'ffprobe.exe') and '/bin/' in member:
                with z.open(member) as src, (target / name).open('wb') as dst:
                    shutil.copyfileobj(src, dst)
    return all((target / f'{name}.exe').is_file() for name in ('ffmpeg', 'ffprobe'))


def fetch_tools() -> bool:
    target = VIDEO2MOTION / 'tools' / 'bin'
    if all((target / f'{name}.exe').exists() for name in ('ffmpeg', 'ffprobe')):
        say('[tools] ffmpeg / ffprobe 已存在')
        return True
    if shutil.which('ffmpeg') and shutil.which('ffprobe'):
        say('[tools] 使用 PATH 里的 ffmpeg / ffprobe')
        return True
    say('[tools] 下载 ffmpeg（约 114MB，支持断点续传）...')
    cache = BASE / '.tools'
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / 'ffmpeg.zip'
    if not archive.is_file() and not download_file(FFMPEG_URL, archive, FFMPEG_SHA256, FFMPEG_BYTES):
        return False
    if sha256_file(archive) != FFMPEG_SHA256:
        archive.unlink(missing_ok=True)
        say('[FAIL] 缓存里的 ffmpeg.zip 校验失败，已删除')
        return False
    say('[tools] 解压 ffmpeg / ffprobe ...')
    ok = extract_tools(archive, target)
    say('[tools] 完成' if ok else '[FAIL] 压缩包里没找到 ffmpeg.exe / ffprobe.exe')
    return ok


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

    tools = VIDEO2MOTION / 'tools' / 'bin'
    if all((tools / f'{name}.exe').exists() for name in ('ffmpeg', 'ffprobe')):
        say('[ OK ] ffmpeg / ffprobe（随 video2motion/tools/bin）')
    elif shutil.which('ffmpeg') and shutil.which('ffprobe'):
        say('[ OK ] ffmpeg / ffprobe（来自 PATH）')
    else:
        say('[FAIL] 缺少 ffmpeg / ffprobe：放进 video2motion/tools/bin/ 或加入 PATH')
        ok = False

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


def runtime_ready() -> bool:
    return all((VIDEO2MOTION / rel).exists()
               for rel in ('runtime/python.exe', 'runtime_exmr/python.exe'))


def main() -> int:
    ap = argparse.ArgumentParser(description='Video2Motion 一键搭建')
    ap.add_argument('--venv-only', action='store_true', help='只建 .venv 并装依赖')
    ap.add_argument('--check', action='store_true', help='只自检')
    ap.add_argument('--clean', action='store_true', help='删除运行产物')
    ap.add_argument('--download', action='store_true', help='下载可公开获取的模型权重')
    ap.add_argument('--build-runtime', action='store_true', help='按 runtime-lock.json 重建推理 runtime')
    ap.add_argument('--fetch-tools', action='store_true', help='下载 ffmpeg / ffprobe 到 video2motion/tools/bin')
    args = ap.parse_args()

    say(f'Video2Motion setup  ({BASE})')
    if args.clean:
        return clean()
    if args.build_runtime:
        python = str(venv_python()) if venv_python().exists() else sys.executable
        return subprocess.run([python, str(BASE / 'build_runtime.py')]).returncode
    if args.fetch_tools:
        return 0 if fetch_tools() else 1
    if args.download:
        return 0 if download_weights() else 1
    if args.check:
        return 0 if check_install() else 1

    say('')
    say('== [1/4] 网页环境：.venv + flask / numpy / av / torch ==')
    if not build_venv():
        return 1
    ensure_config()
    if args.venv_only:
        return 0

    say('')
    say('== [2/4] ffmpeg / ffprobe ==')
    fetch_tools()

    say('')
    say('== [3/4] 推理 runtime：Python 3.10 + 3.12，约 10.5GB ==')
    if runtime_ready():
        say('[skip] runtime 已就绪')
    else:
        python = str(venv_python()) if venv_python().exists() else sys.executable
        rc = subprocess.run([python, str(BASE / 'build_runtime.py')]).returncode
        if rc != 0:
            say('[WARN] runtime 未构建完成，重跑 setup.bat 会从中断处继续')

    say('')
    say('== [4/4] 模型权重 ==')
    download_weights()

    say('')
    if not check_install():
        say('')
        say('[WARN] 自检未全部通过，服务可能无法生成动作。')
        return 1
    say('')
    say('搭建完成。下一步：双击 Start.bat（或运行 .venv\\Scripts\\python.exe app.py）')
    say('提示：BIP 导出需要 3ds Max，3D 预览需要 Blender，两者都要在 config.py 里填对路径。')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        say('\n已取消')
        sys.exit(130)
