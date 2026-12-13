@echo off
chcp 65001 >nul
cd /d "%~dp0"
set BACKEND_URL=http://localhost:8000
echo Starting Streamlit UI on http://localhost:8501 ...
".venv\Scripts\streamlit.exe" run ui/app.py --server.port 8501
pause
