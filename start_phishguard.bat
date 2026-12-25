@echo off
title PhishGuard - Local Explainable SMS Detector
cd /d "%~dp0"

echo ========================================================
echo   PhishGuard: Explainable Multilingual SMS Detector
echo   Starting local server on http://127.0.0.1:8000 ...
echo   Press Ctrl+C in this window to stop the server.
echo ========================================================
echo.

:: Open default browser automatically after 3 seconds in background
start "" /b cmd /c "timeout /t 3 /nobreak >nul && start http://127.0.0.1:8000"

python app\server.py
echo.
pause
