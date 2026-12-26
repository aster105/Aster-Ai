@echo off
setlocal
title ASTER AI — Optional Voice Installer
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] ASTER AI virtual environment was not found.
    echo Run install.bat first, then run install_voice.bat again.
    pause
    exit /b 1
)

echo Installing optional microphone and offline speech recognition packages...
".venv\Scripts\python.exe" -m pip install -r requirements-voice.txt
if errorlevel 1 (
    echo [ERROR] Voice dependency installation failed. Check the pip output above.
    pause
    exit /b 1
)

echo [DONE] Voice packages installed. Restart ASTER AI, then use Settings ^> Voice ^& Safety.
pause
