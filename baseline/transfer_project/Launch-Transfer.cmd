@echo off
setlocal
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%~dp0..\work\mujoco-env\Scripts\python.exe"
if not exist "%PY%" (
    echo Python environment missing. Run Setup-Transfer.cmd first.
    pause
    exit /b 1
)
"%PY%" -B "%~dp0Carry-Lab\run_transfer.py" --view %*
if errorlevel 1 pause
