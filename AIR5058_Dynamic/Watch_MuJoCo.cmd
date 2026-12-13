@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -B scene.py %*
) else if exist "..\aloha_code\.venv\Scripts\python.exe" (
    "..\aloha_code\.venv\Scripts\python.exe" -B scene.py %*
) else (
    py -3.13 -B scene.py %*
)
if errorlevel 1 (
    echo See README.md for setup instructions.
    pause
    exit /b 1
)
