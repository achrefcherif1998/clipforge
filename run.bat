@echo off
:: ClipForge: double-click to process the newest CaseOh VOD (or: run.bat <vod_id>).
:: Safe to re-run; finished stages are skipped. Logs go to logs\.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo ERROR: venv not found. Run setup.bat first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m clipforge all %* --open
set "CODE=%errorlevel%"
echo.
if not "%CODE%"=="0" echo Something failed. See the messages above and the newest file in logs\.
pause
exit /b %CODE%
