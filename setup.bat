@echo off
:: ClipForge environment setup (M0)
:: - Creates the venv at C:\ClipForge\.venv
:: - Installs Python dependencies from requirements.txt
:: - Verifies ffmpeg with NVENC and records the CUDA/fallback path
setlocal enabledelayedexpansion

set "ROOT=C:\ClipForge"
set "VENV=%ROOT%\.venv"
set "PYTHON=%VENV%\Scripts\python.exe"
set "FFMPEG=C:\ffmpeg\bin\ffmpeg.exe"
set "TOOLS=%ROOT%\tools"

if not exist "%ROOT%" (
    echo Project root not found at %ROOT%
    exit /b 1
)

echo [1/5] Creating virtual environment at %VENV%...
if not exist "%VENV%" (
    python -m venv "%VENV%"
    if errorlevel 1 (
        echo ERROR: failed to create venv
        exit /b 1
    )
)

echo [2/5] Upgrading pip...
"%PYTHON%" -m pip install --upgrade pip >nul 2>&1

echo [3/5] Installing Python dependencies...
"%PYTHON%" -m pip install -r "%ROOT%\requirements.txt"
if errorlevel 1 (
    echo ERROR: failed to install dependencies
    exit /b 1
)

echo [4/5] Checking ffmpeg with NVENC at %FFMPEG%...
if not exist "%FFMPEG%" (
    echo WARNING: ffmpeg not found at %FFMPEG% - install a build with h264_nvenc (e.g. gyan.dev full build)
) else (
    "%FFMPEG%" -hide_banner -encoders | findstr /i "h264_nvenc" >nul
    if errorlevel 1 (
        echo WARNING: ffmpeg at %FFMPEG% does not list h264_nvenc
    ) else (
        echo OK: ffmpeg lists h264_nvenc
    )
)

echo [5/5] Tools directory at %TOOLS%...
if not exist "%TOOLS%" mkdir "%TOOLS%"
if not exist "%TOOLS%\TwitchDownloaderCLI.exe" (
    echo NOTE: TwitchDownloaderCLI.exe not found in %TOOLS%.
    echo       Download it from https://github.com/TwitchDownloader/TwitchDownloader/releases
    echo       and place TwitchDownloaderCLI.exe in %TOOLS% (needed for M1 chat download).
) else (
    echo OK: TwitchDownloaderCLI.exe present
)

echo.
echo Setup complete. Run:  cd /d %ROOT% && .venv\Scripts\python -m clipforge doctor
endlocal
