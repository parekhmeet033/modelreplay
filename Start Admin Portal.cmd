@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" "run_admin_local.py"
if errorlevel 1 pause
