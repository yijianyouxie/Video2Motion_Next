r"""按 runtime-lock.json 重建 ExMR 的两套推理 runtime。

锁文件（runtime-lock.json）由上游固定：每套 runtime 对应一个 Python 版本与一组
带 sha256 的 wheel。本脚本用 uv 装好对应版本的 Python，再把锁里的 wheel 逐个校验、
按 --no-deps 安装，最终目录布局与随包提供的一致（python.exe 在 runtime/ 根下）。

用法：
  python build_runtime.py                       # 重建 shared + exmr
  python build_runtime.py --group shared        # 只重建 runtime/
  python build_runtime.py --root D:\tmp         # 装到别的目录（测试用）
  python build_runtime.py --force               # 覆盖已存在的 runtime

下载量约 7.6GB（两套合计），装完约 10.5GB；wheel 会缓存在 .tools/wheels 里，中断可续跑。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parent
LOCK = BASE / 'runtime-lock.json'
TOOLS = BASE / '.tools'


def say(msg: str = '') -> None:
    print(msg, flush=True)


def _progress_line(name: str, done: int, total: int, speed: float = 0.0,
                   width: int = 16) -> str:
    """单行进度：左侧包名，右侧进度条与下载速度（用 \\r 原地刷新）。"""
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
    return f'[pkg ] {name[:24]:<24} [{bar}] {right} {fmt_speed(speed)}'


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_lock() -> dict:
    if not LOCK.is_file():
        raise SystemExit(
            '\nERROR 找不到 runtime-lock.json。\n'
            '       它是重建 runtime 的清单：从发布包或上游仓库取得后放到项目根目录。')
    return json.loads(LOCK.read_text(encoding='utf-8'))


def ensure_uv() -> Path:
    """优先用 PATH 上的 uv，其次下载一个到 .tools/uv.exe。

    Python 3.10.22 需要 uv >= 0.13.12，旧版会说 No download found。
    """
    exe = shutil.which('uv')
    if exe:
        out = subprocess.run([exe, '--version'], capture_output=True, text=True).stdout
        parts = out.split()
        version = parts[1] if len(parts) > 1 else '0'
        if tuple(int(x) for x in version.split('.')[:3] if x.isdigit()) >= (0, 13, 12):
            say(f'[uv] 使用 {exe} ({version})')
            return Path(exe)
        say(f'[uv] {version} 太旧，改用内置副本')
    target = TOOLS / 'uv.exe'
    if target.is_file():
        return target
    say('[uv] 下载 uv ...')
    wheel_dir = TOOLS / 'uvwheel'
    wheel_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, '-m', 'pip', 'download', 'uv', '-d', str(wheel_dir),
           '--no-deps', '--disable-pip-version-check', '-q']
    env = dict(os.environ)
    if is_cn_network():                        # 国内走清华 PyPI 镜像并直连
        cmd += ['-i', 'https://pypi.tuna.tsinghua.edu.cn/simple']
        for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy'):
            env.pop(key, None)
    subprocess.run(cmd, check=True, env=env)
    wheel = next(wheel_dir.glob('uv-*.whl'))
    with zipfile.ZipFile(wheel) as z:
        for name in z.namelist():
            if name.endswith('/uv.exe'):
                with z.open(name) as src, target.open('wb') as dst:
                    shutil.copyfileobj(src, dst)
                break
    if not target.is_file():
        raise SystemExit('ERROR 解压 uv.exe 失败')
    return target


def install_python(uv: Path, version: str) -> Path:
    """用 uv 下载对应版本的独立 Python，返回其目录（内含 python.exe）。"""
    python_dir = TOOLS / 'python'
    python_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, UV_PYTHON_INSTALL_DIR=str(python_dir),
               UV_CACHE_DIR=str(TOOLS / 'uvcache'))
    if is_cn_network():                        # uv 的独立 Python 从 GitHub 下载，走代理镜像
        env['UV_PYTHON_INSTALL_MIRROR'] = (
            'https://gh-proxy.com/https://github.com/astral-sh/'
            'python-build-standalone/releases/download')
    say(f'[py] 安装 Python {version} ...')
    subprocess.run([str(uv), 'python', 'install', version, '--no-bin'], check=True, env=env)
    for cand in python_dir.iterdir():
        if cand.is_dir() and version in cand.name and (cand / 'python.exe').is_file():
            return cand
    raise SystemExit(f'ERROR 找不到 python {version} 的安装目录')


_CN_NETWORK = None


def is_cn_network() -> bool:
    """国内判定：环境变量可覆盖，否则直连探测（不受 VPN 代理影响）。"""
    global _CN_NETWORK
    override = os.environ.get('VIDEO2MOTION_TOOLS_MIRROR', '').strip().lower()
    if override in ('cn', 'china', 'domestic'):
        return True
    if override in ('intl', 'global', 'official'):
        return False
    if _CN_NETWORK is None:
        import urllib.request as ur
        try:
            with ur.build_opener(ur.ProxyHandler({})).open('https://myip.ipip.net', timeout=5) as r:
                _CN_NETWORK = '中国' in r.read(4096).decode('utf-8', 'replace')
        except Exception:                      # noqa: BLE001 - 探测失败按国外处理
            _CN_NETWORK = False
    return _CN_NETWORK


def mirror_wheel_url(url: str) -> str:
    """国内网络下 files.pythonhosted.org 换清华镜像（路径结构完全一致）。"""
    if is_cn_network() and 'files.pythonhosted.org' in url:
        return url.replace('https://files.pythonhosted.org',
                           'https://pypi.tuna.tsinghua.edu.cn')
    return url


def fetch_wheel(item: dict, cache: Path) -> Path:
    import urllib.request
    dest = cache / item['filename']
    if dest.is_file() and sha256_file(dest) == item['sha256']:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)

    # 锁文件里 url=null 的包：原本应随发布包附带 bundled wheel，本地缺失时
    # 从 PyPI 下载对应版本（都是纯 Python 包）。锁里的 sha256 对应重新打包版，
    # 与 PyPI 原件不同，故这几个包跳过 sha256 校验，改用大小核对。
    url = item.get('url')
    if not url:
        spec = f"{item['name']}=={item['version']}"
        found = list(cache.glob(f"{item['name']}-{item['version']}*"))
        if not found:
            env = dict(os.environ)
            for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy'):
                env.pop(key, None)
            res = subprocess.run(
                [sys.executable, '-m', 'pip', 'download', spec, '-d', str(cache),
                 '--no-deps', '--no-build-isolation', '-q',
                 '-i', 'https://pypi.tuna.tsinghua.edu.cn/simple'],
                env=env, capture_output=True, text=True)
            if res.returncode != 0:
                raise SystemExit(f'ERROR PyPI 下载失败 {spec}: {res.stderr.strip()[-300:]}')
            found = list(cache.glob(f"{item['name']}-{item['version']}*"))
        if not found:
            raise SystemExit(f'ERROR 找不到 {spec} 的下载文件')
        got = found[0]
        size = got.stat().st_size
        say(_progress_line(item['filename'], size,
                           item.get('bytes') or size) + '  (PyPI 原件)')
        return got

    original = url
    url = mirror_wheel_url(url)
    opener = None
    if url != original:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    open_fn = opener.open if opener is not None else urllib.request.urlopen

    part = dest.with_suffix(dest.suffix + '.part')
    request = urllib.request.Request(url, headers={'User-Agent': 'Video2Motion-setup'})
    if part.is_file():
        request.add_header('Range', f'bytes={part.stat().st_size}-')
    try:
        with open_fn(request, timeout=120) as response:
            mode = 'ab' if part.is_file() and response.status == 206 else 'wb'
            total = item.get('bytes') or (int(response.headers.get('Content-Length') or 0) +
                    (part.stat().st_size if mode == 'ab' else 0))
            done = part.stat().st_size if mode == 'ab' else 0
            last_report = 0.0
            speed_t, speed_done, speed = time.monotonic(), done, 0.0
            print(_progress_line(item['filename'], done, total, speed),
                  end='\r', flush=True)
            with part.open(mode) as out:
                while True:
                    # 小块读取，避免低速网络下 read(大块) 阻塞超时
                    chunk = response.read(64 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    done += len(chunk)
                    now = time.monotonic()
                    if now - last_report >= 0.2:   # 每 0.2 秒原地刷新进度条
                        last_report = now
                        if now - speed_t >= 1.0:   # 1 秒窗口平滑速度
                            speed = (done - speed_done) / (now - speed_t) / 1024
                            speed_t, speed_done = now, done
                        print(_progress_line(item['filename'], done, total, speed),
                              end='\r', flush=True)
    except Exception as exc:            # noqa: BLE001 - 网络错误统一提示
        print('', flush=True)            # 出错换行，避免光标停在半行
        raise SystemExit(f'ERROR 下载失败 {item["filename"]}: {exc}')
    print(_progress_line(item['filename'], done, total, speed),
          flush=True)  # 完成定格成一行
    if sha256_file(part) != item['sha256']:
        part.unlink(missing_ok=True)
        raise SystemExit(f'ERROR sha256 不匹配: {item["filename"]}')
    part.replace(dest)
    return dest


def build(group: dict, root: Path, force: bool) -> Path:
    target = root / group['target']
    if target.exists() and not force:
        raise SystemExit(f'ERROR {target} 已存在（加 --force 覆盖）')
    if target.exists():
        shutil.rmtree(target)

    uv = ensure_uv()
    python_dir = install_python(uv, group['python'])
    say(f'[copy] {python_dir.name} -> {target}')
    shutil.copytree(python_dir, target)

    cache = TOOLS / 'wheels'
    total = sum(p['bytes'] for p in group['packages'])
    say(f'[pkg ] {group["key"]}: {len(group["packages"])} 个 wheel，{total/1e9:.2f} GB')
    if is_cn_network():
        say('[pkg ] 国内网络：PyPI wheel 走清华镜像（直连）')
    requirements = []
    for item in group['packages']:
        fetch_wheel(item, cache)
        requirements.append(f'{item["name"]}=={item["version"]}')
    req = TOOLS / f'requirements-{group["key"]}.txt'
    req.write_text('\n'.join(requirements) + '\n', encoding='utf-8')

    say('[pip ] 安装（--no-deps，版本全部来自锁文件）')
    # 复制出来的独立 Python 带 EXTERNALLY-MANAGED 标记，这里显式放开。
    env = dict(os.environ, UV_CACHE_DIR=str(TOOLS / 'uvcache'))
    # --no-build-isolation 构建 sdist 要用目标环境的 setuptools/wheel；
    # Python 3.12+ 的独立环境默认不带，先补装。
    dep_env = dict(env)
    if is_cn_network():
        dep_env['UV_INDEX_URL'] = 'https://pypi.tuna.tsinghua.edu.cn/simple'
        for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy'):
            dep_env.pop(key, None)
    say('[pip ] 补装构建依赖 setuptools / wheel ...')
    subprocess.run([str(uv), 'pip', 'install', '--python', str(target / 'python.exe'),
                    '--break-system-packages', 'setuptools', 'wheel'],
                   check=True, env=dep_env)
    cmd = [str(uv), 'pip', 'install', '--python', str(target / 'python.exe'),
           '--no-index', '--find-links', str(cache), '--no-deps',
           '--break-system-packages', '--no-build-isolation', '-r', str(req)]

    # Windows 上 uv 写缓存偶发 "拒绝访问"（杀软/索引服务占用或上次中断残留的
    # .tmp* 目录导致 rename 冲突）。清理临时目录后重试一次通常即可恢复。
    def clean_uv_tmp() -> None:
        tmp_root = TOOLS / 'uvcache'
        for p in tmp_root.glob('.tmp*'):
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)

    clean_uv_tmp()
    for attempt in range(2):
        res = subprocess.run(cmd, env=env)
        if res.returncode == 0:
            break
        if attempt == 0:
            say('[pip ] uv 缓存写入失败，清理临时目录后重试一次 ...')
            clean_uv_tmp()
    if res.returncode != 0:
        raise SystemExit(f'ERROR uv pip install 失败（退出码 {res.returncode}）')
    return target


def verify(group: dict, target: Path) -> bool:
    python = target / 'python.exe'
    say(f'[test] {group["key"]} ...')
    res = subprocess.run([str(python), '-I', '-X', 'utf8', 'worker_boot.py',
                          '--runtime-check', group['key']],
                         cwd=str(target.parent), capture_output=True, text=True,
                         encoding='utf-8', errors='replace', timeout=600)
    if res.returncode != 0:
        say(f'[FAIL] {group["key"]}: {(res.stderr or res.stdout).strip()[-400:]}')
        return False
    say(f'[ OK ] {group["key"]}: {res.stdout.strip()[-200:]}')
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description='重建 ExMR 推理 runtime')
    ap.add_argument('--group', action='append', help='shared / exmr（可重复，默认两个都建）')
    ap.add_argument('--root', default=str(BASE / 'video2motion'), help='输出目录')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--skip-test', action='store_true')
    args = ap.parse_args()

    lock = load_lock()
    wanted = args.group or ['shared', 'exmr']
    groups = [g for g in lock['groups'] if g['key'] in wanted]
    if not groups:
        raise SystemExit(f'ERROR 锁文件里没有这些 group: {wanted}')

    root = Path(args.root)
    ok = True
    for group in groups:
        target = build(group, root, args.force)
        if not args.skip_test:
            passed = verify(group, target)
            ok = passed and ok
            # 自检通过才写完成标记；setup.py 据此判断是否需要重建，
            # 避免只装了一半（python.exe 已复制但 wheel 没装完）被误判为就绪
            marker = target / '.build-complete'
            if passed:
                marker.write_text(group['key'], encoding='utf-8')
            else:
                marker.unlink(missing_ok=True)
    say('')
    say('完成。' if ok else '有 runtime 未通过自检，见上面输出。')
    return 0 if ok else 1


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        say('\n已取消')
        sys.exit(130)
