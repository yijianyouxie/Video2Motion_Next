@echo off
chcp 65001 >nul
cd /d "%~dp0"
setlocal

set "BOOT="
where py >nul 2>nul && set "BOOT=py -3"
if not defined BOOT ( where python >nul 2>nul && set "BOOT=python" )
if not defined BOOT (
    echo [ERROR] Python 3.10+ not found on PATH.
    echo         Install from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
    pause
    exit /b 1
)

%BOOT% setup.py %*
set RC=%errorlevel%
echo.
if not "%RC%"=="0" echo [FAILED] setup exit code %RC%
pause
exit /b %RC%
