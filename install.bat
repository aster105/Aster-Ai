@echo off
setlocal
title ASTER AI — Dependency Installer
cd /d "%~dp0"

echo ========================================================
echo   ASTER AI - Offline Desktop Assistant Installer
echo ========================================================
echo.

set "PY_CMD="
where python >nul 2>nul && (
    python -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" >nul 2>nul && set "PY_CMD=python"
)
if not defined PY_CMD (
    if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
        set "PY_CMD=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
    )
)
if not defined PY_CMD (
    where py >nul 2>nul && (
        py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" >nul 2>nul && set "PY_CMD=py -3"
    )
)

if not defined PY_CMD (
    echo [ERROR] Python 3.10+ was not found on this system.
    echo Install Python 3.12 via:
    echo   winget install --id Python.Python.3.12 --scope user
    pause
    exit /b 1
)

echo [1/4] Using Python: %PY_CMD%
if not exist ".venv\Scripts\python.exe" (
    echo [2/4] Creating local virtual environment (.venv)...
    "%PY_CMD%" -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
) else (
    echo [2/4] Existing .venv detected.
)

echo [3/4] Installing core offline dependencies...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Dependency installation failed.
    pause
    exit /b 1
)

echo [4/4] Verifying core imports...
".venv\Scripts\python.exe" -c "import PySide6, httpx, psutil, numpy; print('OK: All core packages verified!')"
if errorlevel 1 (
    echo [ERROR] Import verification failed.
    pause
    exit /b 1
)

echo.
echo [DONE] ASTER AI is ready for 100%% offline use!
echo Run launch.bat to start ASTER AI.
echo.
pause
