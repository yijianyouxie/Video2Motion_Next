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
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parent
LOCK = BASE / 'runtime-lock.json'
TOOLS = BASE / '.tools'


def say(msg: str = '') -> None:
    print(msg, flush=True)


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
    subprocess.run([sys.executable, '-m', 'pip', 'download', 'uv', '-d', str(wheel_dir),
                    '--no-deps', '--disable-pip-version-check', '-q'], check=True)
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
    say(f'[py] 安装 Python {version} ...')
    subprocess.run([str(uv), 'python', 'install', version, '--no-bin'], check=True, env=env)
    for cand in python_dir.iterdir():
        if cand.is_dir() and version in cand.name and (cand / 'python.exe').is_file():
            return cand
    raise SystemExit(f'ERROR 找不到 python {version} 的安装目录')


def fetch_wheel(item: dict, cache: Path) -> Path:
    import urllib.request
    dest = cache / item['filename']
    if dest.is_file() and sha256_file(dest) == item['sha256']:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + '.part')
    request = urllib.request.Request(item['url'], headers={'User-Agent': 'Video2Motion-setup'})
    if part.is_file():
        request.add_header('Range', f'bytes={part.stat().st_size}-')
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            mode = 'ab' if part.is_file() and response.status == 206 else 'wb'
            with part.open(mode) as out:
                shutil.copyfileobj(response, out, 1024 * 1024)
    except Exception as exc:            # noqa: BLE001 - 网络错误统一提示
        raise SystemExit(f'ERROR 下载失败 {item["filename"]}: {exc}')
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
    requirements = []
    for index, item in enumerate(group['packages'], 1):
        fetch_wheel(item, cache)
        requirements.append(f'{item["name"]}=={item["version"]}')
        if index % 10 == 0 or index == len(group['packages']):
            say(f'       {index}/{len(group["packages"])}')
    req = TOOLS / f'requirements-{group["key"]}.txt'
    req.write_text('\n'.join(requirements) + '\n', encoding='utf-8')

    say('[pip ] 安装（--no-deps，版本全部来自锁文件）')
    # 复制出来的独立 Python 带 EXTERNALLY-MANAGED 标记，这里显式放开。
    cmd = [str(uv), 'pip', 'install', '--python', str(target / 'python.exe'),
           '--no-index', '--find-links', str(cache), '--no-deps',
           '--break-system-packages', '-r', str(req)]
    env = dict(os.environ, UV_CACHE_DIR=str(TOOLS / 'uvcache'))
    subprocess.run(cmd, check=True, env=env)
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
            ok = verify(group, target) and ok
    say('')
    say('完成。' if ok else '有 runtime 未通过自检，见上面输出。')
    return 0 if ok else 1


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        say('\n已取消')
        sys.exit(130)
