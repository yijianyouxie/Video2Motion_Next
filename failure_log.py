"""服务失败记录（含日志轮转）+ 重启计数器读取/清零。

- record_failure(...)     任务失败时调用（含不触发重启的失败）
- record_crash(exit_code) app.py 崩溃时由 bat 用同一 python 补写
- current_restart_count() 当前连续失败重启次数（bat 维护的文件）
- reset_restart_counter() 任务成功时清零连续失败计数
"""
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).parent
LOG_DIR = BASE_DIR / 'logs'
FAILURE_LOG = LOG_DIR / 'failures.log'
RESTART_COUNT_FILE = BASE_DIR / 'restart_count.txt'
MAX_LOG_BYTES = 5 * 1024 * 1024  # 5 MB 触发轮转

PHASE_EXMR = 'ExMR 动捕'
PHASE_MAX_BIP = 'Max-BIP 导出'
PHASE_CRASH = '服务崩溃'


def _append(entry):
    """追加一条记录；超过 MAX_LOG_BYTES 则先轮转。best-effort，永不抛出。"""
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        if FAILURE_LOG.exists() and FAILURE_LOG.stat().st_size >= MAX_LOG_BYTES:
            ts = time.strftime('%Y%m%d_%H%M%S')
            target = LOG_DIR / f'failures_{ts}.log'
            if not target.exists():
                FAILURE_LOG.rename(target)
        with open(FAILURE_LOG, 'a', encoding='utf-8') as f:
            f.write(entry)
    except Exception as e:
        print(f'[failure_log] 记录失败: {e}', file=sys.stderr)


def _entry(phase, task_id, reason, restarted, restart_count=0):
    restart_txt = f'是（第 {restart_count}/3 次）' if restarted else '否'
    task_txt = f'tasks/{task_id}' if task_id else '-'
    lines = [
        '=' * 43,
        f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] 失败记录',
        f'任务目录 : {task_txt}',
        f'阶段     : {phase}',
        f'原因     : {reason}',
        f'触发重启 : {restart_txt}',
        '=' * 43,
        '',
    ]
    return '\n'.join(lines)


def record_failure(phase, task_id, reason, restarted=False, restart_count=0):
    _append(_entry(phase, task_id, reason, restarted, restart_count))


def record_crash(exit_code):
    count = current_restart_count()
    _append(_entry(PHASE_CRASH, None, f'app.py 异常退出 code={exit_code}', True, count))


def current_restart_count():
    """读取 bat 维护的连续失败重启计数；文件缺失/损坏时返回 0。"""
    try:
        if RESTART_COUNT_FILE.exists():
            return int(RESTART_COUNT_FILE.read_text(encoding='utf-8').strip() or 0)
    except (ValueError, OSError):
        pass
    return 0


def reset_restart_counter():
    try:
        RESTART_COUNT_FILE.unlink(missing_ok=True)
    except OSError:
        pass
