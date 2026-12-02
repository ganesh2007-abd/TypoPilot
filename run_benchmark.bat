@echo off
setlocal
cd /d "%~dp0"
"%~dp0.venv\Scripts\python.exe" -m benchmark.evaluator %*
set "result=%errorlevel%"
if "%~1"=="" pause
exit /b %result%
