@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul
cd /d "%~dp0"

REM ============================================================
REM 1) config.py  (machine-specific, not committed)
REM ============================================================
if not exist config.py (
    if exist config.example.py (
        copy /y config.example.py config.py >nul
        echo [setup] config.py created from config.example.py - check the Blender / 3ds Max paths.
    )
)

REM ============================================================
REM 2) Python environment: .venv (created on first run)
REM ============================================================
set "VENV_PY=%~dp0.venv\Scripts\python.exe"
if exist "%VENV_PY%" goto :have_python

echo [setup] no Python environment yet - building .venv (first run only)...
where py >nul 2>nul && goto :boot_py
where python >nul 2>nul && goto :boot_python
echo [ERROR] Python 3.10+ not found on PATH.
echo         Install from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
pause
exit /b 1

:boot_py
py -3 setup.py --venv-only
goto :boot_done
:boot_python
python setup.py --venv-only
:boot_done
if errorlevel 1 (
    echo [ERROR] environment setup failed. See the messages above.
    pause
    exit /b 1
)
if not exist "%VENV_PY%" (
    echo [ERROR] .venv was not created. See the messages above.
    pause
    exit /b 1
)

:have_python
echo [OK] Python: %VENV_PY%

REM ============================================================
REM 3) video2motion (ExMR worker chain, shipped with this package)
REM ============================================================
set "VIDEO2MOTION=%~dp0video2motion"
if not exist "!VIDEO2MOTION!\worker_boot.py" (
    echo.
    echo [ERROR] video2motion is missing: !VIDEO2MOTION!
    echo         This folder ships with the package (ExMR runtimes + weights).
    echo         Re-download / re-extract the whole package, then run Start.bat again.
    echo.
    pause
    exit /b 1
)
if not exist "!VIDEO2MOTION!\runtime\python.exe" echo [WARN] video2motion\runtime is incomplete
if not exist "!VIDEO2MOTION!\runtime_exmr\python.exe" echo [WARN] video2motion\runtime_exmr is incomplete
echo [OK] video2motion: !VIDEO2MOTION!

REM ============================================================
REM 4) Run with auto-restart (max 3 consecutive failures)
REM ============================================================
set MAX_RESTARTS=3
set COUNT_FILE=restart_count.txt
set REASON_FILE=restart_reason.txt
set COOLDOWN=10

if exist "%COUNT_FILE%" del "%COUNT_FILE%"
if exist "%REASON_FILE%" del "%REASON_FILE%"

start "" "http://127.0.0.1:8000"

:loop
"%VENV_PY%" app.py
set EXIT_CODE=%errorlevel%
if "%EXIT_CODE%"=="0" goto clean_exit

set /a C=0
if exist "%COUNT_FILE%" set /p C=<"%COUNT_FILE%"
set /a C+=1
> "%COUNT_FILE%" echo %C%

if "%EXIT_CODE%"=="42" (
    echo [restart] Stage failure detected. Reason:
    if exist "%REASON_FILE%" type "%REASON_FILE%"
) else (
    echo [restart] Service crashed with code %EXIT_CODE%. Logging to failures.log...
    "%VENV_PY%" -c "import failure_log; failure_log.record_crash(%EXIT_CODE%)"
)

if %C% GEQ %MAX_RESTARTS% goto give_up
echo [restart] Restarting in %COOLDOWN% seconds (attempt %C%/%MAX_RESTARTS%)...
timeout /t %COOLDOWN% >nul
goto loop

:clean_exit
echo Service exited normally.
if exist "%COUNT_FILE%" del "%COUNT_FILE%"
if exist "%REASON_FILE%" del "%REASON_FILE%"
pause
exit /b 0

:give_up
echo.
echo ============================================
echo Service failed %MAX_RESTARTS% times in a row. Auto-restart stopped.
if exist "%REASON_FILE%" type "%REASON_FILE%"
echo Failure details: logs\failures.log
echo ============================================
pause
