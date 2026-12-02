@echo off
setlocal
cd /d "%~dp0"
if exist "%~dp0.venv\Scripts\pythonw.exe" goto venv
where pyw >nul 2>nul
if errorlevel 1 (
    echo Python was not found. Create the virtual environment first.
    exit /b 1
)
start "" pyw -3 "%~dp0main.py"
exit /b %errorlevel%

:venv
start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0main.py"
exit /b %errorlevel%
