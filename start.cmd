@echo off
REM =============================================================
REM  Subtitle Studio - launch Web UI
REM  Starts the local server and opens the browser.
REM =============================================================
setlocal
set "ROOT=%~dp0"
set "VPY=%ROOT%runtime\Scripts\python.exe"

if not exist "%VPY%" (
  echo [ERROR] Not installed yet.
  echo         Run install.cmd first.
  pause & exit /b 1
)

REM Keep caches inside the repo so it stays self-contained
set "LOCALAPPDATA=%ROOT%runtime-cache"
set "HF_HOME=%ROOT%runtime-cache\hf"
set "TORCH_HOME=%ROOT%runtime-cache\torch"
set "HF_HUB_OFFLINE=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"

echo.
echo   ============================================
echo     Subtitle Studio
echo     Starting server, browser opens shortly...
echo   ============================================
echo.

cd /d "%ROOT%"
"%VPY%" webui.py --open

if errorlevel 1 (
  echo.
  echo [Stopped] Press any key to close.
  pause >nul
)
