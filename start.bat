@echo off
setlocal enabledelayedexpansion
title Hive
cd /d "%~dp0"

echo.
echo   +==============================+
echo   :         H I V E              :
echo   +==============================+
echo.

:: ── Step 1: Find 64-bit Python 3 ──────────────────────────────────
set "PY="
for %%c in (python python3 "py -3") do (
    if not defined PY (
        for /f "tokens=*" %%v in ('%%~c -c "import sys,struct; exit(0 if sys.version_info.major==3 and struct.calcsize('P')*8==64 else 1)" 2^>nul ^&^& echo ok') do (
            if "%%v"=="ok" set "PY=%%~c"
        )
    )
)

if not defined PY (
    echo   [ERROR] 64-bit Python 3 is required but was not found in PATH.
    echo   Download it from https://python.org
    echo.
    pause
    exit /b 1
)

for /f "tokens=*" %%v in ('!PY! --version 2^>^&1') do set "PYVERSTR=%%v"
echo   [OK] Found !PYVERSTR!

:: ── Step 2: Create venv if missing ───────────────────────────────
if not exist "venv\Scripts\python.exe" (
    echo   [1/3] Creating virtual environment...
    !PY! -m venv venv
    if !errorlevel! neq 0 (
        echo   [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
    echo         Done.
) else (
    echo   [1/3] Virtual environment found.
)

set "VPYTHON=.\venv\Scripts\python.exe"

:: ── Step 3: Install core dependencies ─────────────────────────────
echo   [2/3] Installing dependencies...
%VPYTHON% -m pip install -q --upgrade pip 2>nul
%VPYTHON% -m pip install -q -r requirements.txt 2>nul
if !errorlevel! neq 0 (
    echo   [WARN] Some packages may have failed. Continuing anyway...
) else (
    echo         Done.
)

:: ── Step 4: Ensure GPU-aware llama-cpp-python backend ─────────────
%VPYTHON% -m backend.gpu_detect --ensure-backend
if !errorlevel! neq 0 (
    echo   [ERROR] Failed to install llama-cpp-python.
    pause
    exit /b 1
)

:: ── Step 5: Ensure models folder & launch server ──────────────────
if not exist "models" mkdir models

for /f "tokens=5" %%a in ('netstat -ano 2^>nul ^| findstr ":8080 " ^| findstr "LISTENING"') do (
    echo   [!] Port 8080 in use by PID %%a. Stopping previous process...
    taskkill /F /PID %%a >nul 2>&1
    ping -n 2 127.0.0.1 >nul
)

echo   [3/3] Starting Hive server...
echo.
echo   ----------------------------------------
echo     App:     http://127.0.0.1:8080
echo     Stop:    Press CTRL+C in this window
echo     GPU:     Delete .gpu_backend to re-detect
echo   ----------------------------------------
echo.

start /b %VPYTHON% -c "import time,webbrowser; time.sleep(2); webbrowser.open('http://127.0.0.1:8080')"
%VPYTHON% -m uvicorn backend.main:app --host 127.0.0.1 --port 8080

echo.
echo   Hive stopped.
pause
