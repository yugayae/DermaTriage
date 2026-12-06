@echo off
chcp 65001 > nul
cd /d "%~dp0"

echo ============================================================
echo   DermaTriage: Starting Backend (FastAPI) + Telegram Bot
echo ============================================================

where wt >nul 2>&1
if %errorlevel%==0 (
    wt.exe -w new --title "DermaTriage - FastAPI Backend" -d "%CD%" cmd /k "chcp 65001 > nul && python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000" ; split-pane -V --title "DermaTriage - Telegram Bot" -d "%CD%" cmd /k "chcp 65001 > nul && echo Waiting 6s for model.onnx... && timeout /t 6 /nobreak > nul && python -m bot.main"
) else (
    start "DermaTriage - FastAPI Backend" conhost.exe cmd /k "chcp 65001 > nul && python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000"
    timeout /t 6 /nobreak > nul
    start "DermaTriage - Telegram Bot" conhost.exe cmd /k "chcp 65001 > nul && python -m bot.main"
)
