@echo off
REM Stops the BI-RADS app (whatever is running on port 8501).
for /f "tokens=5" %%a in ('netstat -ano ^| findstr :8501 ^| findstr LISTENING') do taskkill /PID %%a /F >nul
echo The BI-RADS app is stopped. You can close this window.
pause
