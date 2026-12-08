@echo off
setlocal
set "VENV=%~dp0.venv"
if exist "%VENV%\Scripts\python.exe" goto install
if "%~1"=="" goto use_launcher
"%~1" -m venv "%VENV%"
if errorlevel 1 exit /b 1
goto install

:use_launcher
py -3.13 -m venv "%VENV%"
if errorlevel 1 exit /b 1

:install
"%VENV%\Scripts\python.exe" -m pip install -r "%~dp0requirements-transfer.txt"
exit /b %errorlevel%
