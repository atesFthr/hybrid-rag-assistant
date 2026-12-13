@echo off
chcp 65001 >nul
cd /d "%~dp0"
start "Hybrid RAG API (8000)" cmd /k call "%~dp0start_api.bat"
timeout /t 3 /nobreak >nul
start "Hybrid RAG UI (8501)" cmd /k call "%~dp0start_ui.bat"
