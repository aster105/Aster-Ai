@echo off
setlocal
title ASTER AI
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [INFO] Virtual environment not found. Running install.bat first...
    call "%~dp0install.bat"
    if not exist ".venv\Scripts\python.exe" exit /b 1
)

start "" ".venv\Scripts\pythonw.exe" "%~dp0run.py"
if errorlevel 1 (
    ".venv\Scripts\python.exe" "%~dp0run.py"
    pause
)
