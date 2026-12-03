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
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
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
         sha256='e5cc06f294d88a92dee24e603480aab04de532b49f0e08200804ee7d90e16f53', min_mb=2564),
    dict(rel='handflow/mano_mean_params.npz',
         url=f'{HUB}/spaces/geopavlakos/HaMeR/resolve/main/_DATA/data/mano_mean_params.npz',
         sha256='efc0ec58e4a5cef78f3abfb4e8f91623b8950be9eff8b8e0dbb0d036ebc63988', min_mb=0),
    dict(rel='yolo/yolov8x.pt',
         # GitHub release 的同名文件实际是 136890692 字节，与锁定的 sha256 不匹配；
         # 这个 HF 副本与 LFS 指针一致（136867539 字节），国内走 hf-mirror 很快。
         url=f'{HUB}/techzizou/yolov8x/resolve/main/yolov8x.pt',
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


def _progress_line(name: str, done: int, total: int, speed: float = 0.0,
                   width: int = 16) -> str:
    """单行进度：左侧文件名，右侧进度条与下载速度（用 \\r 原地刷新）。"""
    def fmt(n: int) -> str:
        if n >= 1073741824:
            return f'{n/1073741824:.1f}G'
        if n >= 1048576:
            return f'{n/1048576:.1f}M'
        if n >= 1024:
            return f'{n/1024:.0f}K'
        return f'{n}B'

    def fmt_speed(kbps: float) -> str:
        if kbps >= 1024:
            return f'{kbps/1024:5.1f} MB/s'
        return f'{kbps:5.0f} KB/s'

    if total > 0:
        filled = int(width * min(done / total, 1.0))
        bar = '#' * filled + '.' * (width - filled)
        right = f'{fmt(done):>6}/{fmt(total):<6}'
    else:
        bar = '.' * width
        right = f'{fmt(done):>6}'
    return f'[get ] {name[:22]:<22} [{bar}] {right} {fmt_speed(speed)}'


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
    index_args = []
    pip_env = dict(os.environ)
    if use_cn_mirror():                        # 国内走清华 PyPI 镜像并直连
        index_args = ['-i', 'https://pypi.tuna.tsinghua.edu.cn/simple']
        for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy'):
            pip_env.pop(key, None)
    for args in (['-m', 'pip', 'install', '--upgrade', 'pip'],
                 ['-m', 'pip', 'install', '-r', str(BASE / 'requirements.txt')]):
        if subprocess.run([str(venv_python())] + args + index_args, env=pip_env).returncode != 0:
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


def fetch(url: str, dest: Path, sha256: str, min_mb: int, opener=None) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + '.part')

    def finish() -> bool:
        """把 .part 落到目标文件并写 receipt。"""
        shutil.move(str(part), str(dest))
        stat = dest.stat()
        dest.with_suffix(dest.suffix + '.receipt.json').write_text(
            json.dumps({'source': url, 'sha256': sha256 or '',
                        'stat': [stat.st_size, stat.st_mtime_ns],
                        'manual_import': False}, ensure_ascii=False, indent=2),
            encoding='utf-8')
        return True

    # 已完整下载但上次没来得及收尾的 .part：直接校验入库，避免 416
    if part.is_file() and sha256 and sha256_file(part) == sha256:
        say(f'[ok  ] {dest.name} 已下载完整，直接校验入库')
        return finish()

    # 国内网络：国外源换国内镜像并直连，避免走 VPN 代理假死
    original = url
    url = mirror_url(url)
    # GitHub 走 gh-proxy 单连接只有几十 KB/s，改用 8 路并行分块
    if 'github.com' in original and url != original:
        say(f'[get ] {dest.name}: 8 路并行下载（gh-proxy）...')
        gh_opener = _no_proxy_opener()
        # min_mb 只是约数，必须取精确大小，否则分块会漏掉文件末尾
        expected = 0
        try:
            head_req = urllib.request.Request(url, method='HEAD',
                                              headers={'User-Agent': 'Video2Motion-setup'})
            with gh_opener.open(head_req, timeout=30) as r:
                expected = int(r.headers.get('Content-Length') or 0)
        except Exception:                        # noqa: BLE001 - 取不到就退回约数
            pass
        expected = expected or min_mb * 1024 * 1024
        if download_file(url, dest, sha256, expected, opener=gh_opener):
            stat = dest.stat()
            dest.with_suffix(dest.suffix + '.receipt.json').write_text(
                json.dumps({'source': url, 'sha256': sha256 or '',
                            'stat': [stat.st_size, stat.st_mtime_ns],
                            'manual_import': False}, ensure_ascii=False, indent=2),
                encoding='utf-8')
            return True
        return False
    if url != original:
        opener = opener or _no_proxy_opener()
    open_fn = opener.open if opener is not None else urllib.request.urlopen

    for attempt in range(2):
        have = part.stat().st_size if part.exists() else 0
        request = urllib.request.Request(url, headers={'User-Agent': 'Video2Motion-setup'})
        if have:
            request.add_header('Range', f'bytes={have}-')
        try:
            with open_fn(request, timeout=60) as response:
                total = int(response.headers.get('Content-Length') or 0) + have
                mode = 'ab' if have and response.status == 206 else 'wb'
                if mode == 'wb':
                    have = 0
                done = have
                last_report = 0.0
                speed_t, speed_done, speed = time.monotonic(), done, 0.0
                print(_progress_line(dest.name, done, total, speed),
                      end='\r', flush=True)
                with part.open(mode) as out:
                    while True:
                        # 小块读取，避免低速下 read(大块) 阻塞到读满才返回
                        chunk = response.read(64 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        done += len(chunk)
                        now = time.monotonic()
                        if now - last_report >= 0.2:  # 每 0.2 秒原地刷新进度条
                            last_report = now
                            if now - speed_t >= 1.0:  # 1 秒窗口平滑速度
                                speed = (done - speed_done) / (now - speed_t) / 1024
                                speed_t, speed_done = now, done
                            print(_progress_line(dest.name, done, total, speed),
                                  end='\r', flush=True)
        except urllib.error.HTTPError as exc:
            print('', flush=True)
            if exc.code == 416 and attempt == 0:
                say(f'[warn] {dest.name}: 续传范围无效，删除 .part 重新下载')
                part.unlink(missing_ok=True)
                continue
            say(f'[FAIL] 下载失败 {dest.name}: HTTP {exc.code}')
            return False
        except Exception as exc:                 # noqa: BLE001 - 网络错误统一提示
            print('', flush=True)                 # 出错换行，避免光标停在半行
            say(f'[FAIL] 下载失败 {dest.name}: {exc}')
            return False
        print(_progress_line(dest.name, done, total, speed),
              flush=True)  # 完成定格成一行
        break

    if min_mb and part.stat().st_size < min_mb * 1024 * 1024:
        say(f'[FAIL] {dest.name} 体积异常，可能没下完，重跑会断点续传')
        return False
    if sha256:
        actual = sha256_file(part)
        if actual != sha256:
            say(f'[FAIL] {dest.name} 校验失败: {actual[:16]}…（已删除，请重试）')
            part.unlink(missing_ok=True)
            return False
    return finish()


def download_weights() -> bool:
    models = VIDEO2MOTION / 'models'
    say('[download] 自动下载可公开获取的权重（约 9.4GB，支持断点续传）')
    if use_cn_mirror():
        say('[download] 国内网络：HF 走 hf-mirror，GitHub 走 gh-proxy（直连）')
    ok = True
    for item in WEIGHTS:
        dest = models / item['rel']
        if receipt_ok(dest):
            say(f'[ok  ] 已存在: {item["rel"]}')
            continue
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
DOWNLOAD_CHUNKS = 8          # 并行分块数
CHUNK_TIMEOUT = 30           # 单个连接读超时，短一些便于假死后快速重试
CHUNK_RETRIES = 3            # 单个分块失败后的重试次数
SLOW_KBPS = 300              # 平均速度低于此值时提示切换网络
SLOW_AFTER_SEC = 15          # 运行超过该秒数后才判断速度，避免误报

# 国内镜像：ffmpeg-static 的 Windows x64 构建（gzip 压缩，国内 CDN 直连）
CN_MIRROR = 'https://registry.npmmirror.com/-/binary/ffmpeg-static/b6.1.1'
CN_TOOLS = (
    # (exe 名, 压缩包文件名, 压缩大小, 解压后大小)
    ('ffmpeg',  'ffmpeg-win32-x64.gz',  29581307, 82797568),
    ('ffprobe', 'ffprobe-win32-x64.gz', 29521644, 82668032),
)
CN_PROBE = 'https://myip.ipip.net'       # 国内 IP 查询服务，用于判断网络位置


def _no_proxy_opener():
    """绕过系统代理的 opener：国内探测和国内镜像下载都用它。"""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def is_mainland_china() -> bool:
    """直连探测是否中国大陆网络，不受 VPN / 系统代理影响。"""
    opener = _no_proxy_opener()
    try:
        with opener.open(CN_PROBE, timeout=5) as r:
            if '中国' in r.read(4096).decode('utf-8', 'replace'):
                return True
    except Exception:                          # noqa: BLE001 - 换备用探针
        pass
    # 备用：国内 CDN 是否快速可达（国外访问通常明显更慢）
    try:
        t0 = time.monotonic()
        with opener.open(CN_MIRROR + '/', timeout=5) as r:
            r.read(512)
        return time.monotonic() - t0 < 2.0
    except Exception:                          # noqa: BLE001 - 探测失败按国外处理
        return False


_CN_RESULT = None


def use_cn_mirror() -> bool:
    """可用环境变量覆盖自动探测：cn 强制国内镜像，intl 强制官方源。"""
    global _CN_RESULT
    override = os.environ.get('VIDEO2MOTION_TOOLS_MIRROR', '').strip().lower()
    if override in ('cn', 'china', 'domestic'):
        return True
    if override in ('intl', 'global', 'official'):
        return False
    if _CN_RESULT is None:
        _CN_RESULT = is_mainland_china()
    return _CN_RESULT


def mirror_url(url: str) -> str:
    """国内网络下把 HuggingFace / GitHub 换成国内镜像，国外原样返回。"""
    if not use_cn_mirror():
        return url
    if 'huggingface.co' in url:
        return url.replace('https://huggingface.co', 'https://hf-mirror.com')
    if 'github.com' in url:
        return 'https://gh-proxy.com/' + url
    return url


def _download_chunk(url: str, start: int, end: int, seg: Path,
                    counter: dict, lock: threading.Lock, errors: list,
                    opener=None) -> None:
    """下载 [start, end] 字节区间到 seg，断点续传；连接假死/失败自动重试。"""
    open_fn = opener.open if opener is not None else urllib.request.urlopen
    want = end - start + 1
    last_exc: Exception = RuntimeError('未知错误')
    for attempt in range(CHUNK_RETRIES):
        have = seg.stat().st_size if seg.is_file() else 0
        if have >= want:
            return
        request = urllib.request.Request(url, headers={'User-Agent': 'Video2Motion-setup'})
        request.add_header('Range', f'bytes={start + have}-{end}')
        try:
            with open_fn(request, timeout=CHUNK_TIMEOUT) as response:
                if response.status != 206:       # 服务器必须接受 Range
                    raise RuntimeError(f'服务器未接受 Range（HTTP {response.status}）')
                with seg.open('ab' if have else 'wb') as out:
                    while True:
                        # 小块读取：低速网络下 read(大块) 会阻塞到读满才返回，
                        # 容易撞上 socket 超时且进度一直显示 0
                        chunk = response.read(64 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        with lock:
                            counter['done'] += len(chunk)
            if seg.stat().st_size >= want:
                return
            last_exc = RuntimeError('连接提前断开，分块未下满')
        except Exception as exc:                 # noqa: BLE001 - 网络错误统一收集
            last_exc = exc
        time.sleep(1)
    with lock:
        errors.append(f'{seg.name}: 重试{CHUNK_RETRIES}次仍失败（{last_exc}）')


def download_file(url: str, dest: Path, sha256: str, expected: int, opener=None) -> bool:
    """多路并行分块下载，断点续传；sha256 为空时只按大小校验。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + '.part')
    if part.is_file() and sha256_file(part) == sha256:
        part.replace(dest)
        return True

    step = (expected + DOWNLOAD_CHUNKS - 1) // DOWNLOAD_CHUNKS
    segments = []
    for i in range(DOWNLOAD_CHUNKS):
        start = i * step
        end = min(start + step - 1, expected - 1)
        if start > end:
            break
        segments.append((start, end))

    counter = {'done': 0}
    lock = threading.Lock()
    errors: list = []
    threads = []
    for i, (start, end) in enumerate(segments):
        seg = part.with_suffix(part.suffix + f'.{i}')
        have = seg.stat().st_size if seg.is_file() else 0
        if have > end - start + 1:                # 损坏的分块从头下
            seg.unlink()
            have = 0
        counter['done'] += have
        threads.append(threading.Thread(
            target=_download_chunk,
            args=(url, start, end, seg, counter, lock, errors, opener),
            daemon=True))

    t0 = time.monotonic()
    last_t, last_done = t0, counter['done']
    speed_t, speed_done, display_speed = t0, counter['done'], 0.0
    slow_warned = False
    for t in threads:
        t.start()
    print(_progress_line(dest.name, counter['done'], expected, display_speed),
          end='\r', flush=True)
    while any(t.is_alive() for t in threads):
        time.sleep(0.2)                            # 单行进度条，每 0.2 秒刷新
        now = time.monotonic()
        done = counter['done']
        if now - speed_t >= 1.0:                   # 1 秒窗口平滑速度
            display_speed = (done - speed_done) / (now - speed_t) / 1024
            speed_t, speed_done = now, done
        print(_progress_line(dest.name, done, expected, display_speed),
              end='\r', flush=True)
        if now - last_t >= 5:                      # 每 5 秒评估一次速度
            speed = (done - last_done) / (now - last_t) / 1024
            last_t, last_done = now, done
            if (not slow_warned and now - t0 > SLOW_AFTER_SEC
                    and speed < SLOW_KBPS):
                slow_warned = True
                print('', flush=True)              # 换行，提示不盖住进度条
                say('[提示] 下载速度偏慢。可尝试切换 VPN 开关后重跑 setup.bat，已下载部分会保留。')
                print(_progress_line(dest.name, done, expected, display_speed),
                      end='\r', flush=True)
    for t in threads:
        t.join()
    print(_progress_line(dest.name, counter['done'], expected, display_speed),
          flush=True)

    if errors:
        for msg in errors[:3]:
            say(f'[FAIL] 分块下载失败 {msg}')
        say('[FAIL] 已下载的分块保留，重跑 setup.bat 会接着下')
        return False

    # 按序合并分块到 .part
    complete = True
    with part.open('wb') as out:
        for i, (start, end) in enumerate(segments):
            seg = part.with_suffix(part.suffix + f'.{i}')
            if not seg.is_file() or seg.stat().st_size != end - start + 1:
                complete = False
                break
            with seg.open('rb') as src:
                shutil.copyfileobj(src, out, 4 * 1024 * 1024)
    if not complete:
        say('[FAIL] 分块不完整，保留已下载部分，重跑会接着下')
        return False
    for i in range(len(segments)):
        part.with_suffix(part.suffix + f'.{i}').unlink(missing_ok=True)

    size = part.stat().st_size
    if size < expected:
        say(f'[FAIL] 下载未完成（{size/1048576:.0f} / {expected/1048576:.0f} MB），重跑会接着下')
        return False
    if sha256 and sha256_file(part) != sha256:
        part.unlink(missing_ok=True)
        say('[FAIL] 压缩包 sha256 不匹配，已删除，请重试')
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


def fetch_tools_cn() -> bool:
    """国内网络：从 npmmirror 下载 gzip 包，直连绕过代理，解压到 tools/bin。"""
    target = VIDEO2MOTION / 'tools' / 'bin'
    target.mkdir(parents=True, exist_ok=True)
    cache = BASE / '.tools'
    cache.mkdir(parents=True, exist_ok=True)
    opener = _no_proxy_opener()
    for name, fname, gz_size, exe_size in CN_TOOLS:
        exe = target / f'{name}.exe'
        if exe.is_file() and exe.stat().st_size == exe_size:
            say(f'[tools] {name}.exe 已存在')
            continue
        gz = cache / fname
        if not gz.is_file() or gz.stat().st_size != gz_size:
            say(f'[tools] 国内镜像下载 {name}（约 {gz_size/1048576:.0f} MB）...')
            if not download_file(f'{CN_MIRROR}/{fname}', gz, '', gz_size, opener=opener):
                return False
        try:
            # gzip.open 读取时会校验 CRC32，文件损坏会直接抛异常
            with gzip.open(gz, 'rb') as src, exe.open('wb') as dst:
                shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
        except Exception as exc:                # noqa: BLE001 - 解压失败统一提示
            say(f'[FAIL] 解压 {name} 失败: {exc}')
            gz.unlink(missing_ok=True)
            return False
        with exe.open('rb') as f:
            head = f.read(2)
        if not exe.is_file() or exe.stat().st_size != exe_size or head != b'MZ':
            say(f'[FAIL] {name}.exe 校验失败，已删除')
            exe.unlink(missing_ok=True)
            return False
        say(f'[tools] {name}.exe 就绪')
    return True


def fetch_tools() -> bool:
    target = VIDEO2MOTION / 'tools' / 'bin'
    if all((target / f'{name}.exe').exists() for name in ('ffmpeg', 'ffprobe')):
        say('[tools] ffmpeg / ffprobe 已存在')
        return True
    if shutil.which('ffmpeg') and shutil.which('ffprobe'):
        say('[tools] 使用 PATH 里的 ffmpeg / ffprobe')
        return True
    if use_cn_mirror():
        say('[tools] 国内网络：使用国内镜像（直连绕过 VPN）')
        return fetch_tools_cn()
    say('[tools] 海外网络：下载 ffmpeg（约 114MB，支持断点续传）...')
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
    # 必须同时有 python.exe 和自检通过后写入的完成标记；
    # 只看 python.exe 会把"复制完但 wheel 没装完"误判为就绪
    return all((VIDEO2MOTION / 'runtime' / rel).exists()
               and (VIDEO2MOTION / 'runtime_exmr' / rel).exists()
               for rel in ('python.exe', '.build-complete'))


def final_summary() -> None:
    """收尾汇总：把"还差什么、去哪找"集中显示一次，避免被前面的日志淹没。"""
    models = VIDEO2MOTION / 'models'
    missing = [rel for rel, _, _ in MANUAL if not (models / rel).exists()]

    say('')
    say('=' * 66)
    say('搭建汇总')
    say('=' * 66)
    if missing:
        say(f'还差 {len(missing)} 个需手动下载的受限文件（脚本不代下）：')
        for rel, size, page in MANUAL:
            if rel in missing:
                say(f'  - video2motion/models/{rel}   ({size})')
                say(f'      下载页: {page}')
        say('  逐个挑选方法见 README.md →「setup.bat 跑完后：手动补 5 个文件」')
    else:
        say('[ OK ] 5 个受限文件已全部就位')

    say('')
    say('软件路径配置（config.py，首次运行已自动生成）：')
    say('  BLENDER_EXE : 3D 预览（默认模型）需要，填 blender.exe 绝对路径')
    say('  MAX_EXE     : BIP 导出 / 男/女预览需要，填 3dsmax.exe 绝对路径')
    say('  留空会自动探测常见安装位置；填写方法见 README.md →「setup.bat 跑完后：手动补 5 个文件」')

    say('')
    say('下一步：双击 Start.bat 启动；完整步骤见 README.md →「快速开始」')
    say('=' * 66)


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
        return subprocess.run([python, str(BASE / 'build_runtime.py'), '--force']).returncode
    if args.fetch_tools:
        return 0 if fetch_tools() else 1
    if args.download:
        return 0 if download_weights() else 1
    if args.check:
        ok = check_install()
        final_summary()
        return 0 if ok else 1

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
        rc = subprocess.run([python, str(BASE / 'build_runtime.py'), '--force']).returncode
        if rc != 0:
            say('[WARN] runtime 未构建完成，重跑 setup.bat 会从中断处继续')

    say('')
    say('== [4/4] 模型权重 ==')
    download_weights()

    say('')
    ok = check_install()
    final_summary()
    if not ok:
        say('')
        say('[WARN] 自检未全部通过，服务可能无法生成动作。')
        return 1
    say('')
    say('搭建完成。下一步：双击 Start.bat（或运行 .venv\\Scripts\\python.exe app.py）')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        say('\n已取消')
        sys.exit(130)
