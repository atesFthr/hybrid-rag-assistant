@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Starting FastAPI backend on http://localhost:8000 ...
".venv\Scripts\uvicorn.exe" src.api.main:app --host 0.0.0.0 --port 8000
pause
