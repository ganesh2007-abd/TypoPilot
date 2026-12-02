@echo off
setlocal
cd /d "%~dp0"
if exist "%~dp0.venv\Scripts\python.exe" goto venv
where py >nul 2>nul
if errorlevel 1 (
    echo Python was not found. Create the virtual environment first.
    exit /b 1
)
py -3 -m core.lifecycle
exit /b %errorlevel%

:venv
"%~dp0.venv\Scripts\python.exe" -m core.lifecycle
exit /b %errorlevel%
