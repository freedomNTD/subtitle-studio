@echo off
REM =============================================================
REM  Subtitle Studio - one-click installer
REM
REM  Creates a local Python venv, installs dependencies, downloads
REM  models, and builds a ready-to-run portable install tree.
REM
REM  Requirements: Python 3.11+ on PATH, ffmpeg on PATH or in bin\
REM  Internet access for pip and model download.
REM =============================================================
setlocal EnableDelayedExpansion
set "ROOT=%~dp0"
set "PYROOT=%ROOT%runtime"
set "MODELS=%ROOT%models"

echo.
echo  ============================================
echo    Subtitle Studio - installer
echo  ============================================
echo.

REM ---- 1. find python -------------------------------------------------
set "PY="
for %%P in (python python3) do (
  if not defined PY (
    where %%P >nul 2>&1 && set "PY=%%P"
  )
)
if not defined PY (
  echo [ERROR] Python 3.11+ not found on PATH.
  echo         Install it from https://www.python.org/downloads/
  echo         and tick "Add Python to PATH".
  pause & exit /b 1
)

for /f "tokens=2 delims= " %%V in ('%PY% --version 2^>^&1') do set "PYVER=%%V"
echo [1/6] Python found: %PY% %PYVER%

%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3,11) else 1)" >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Python 3.11 or newer is required ^(found %PYVER%^).
  pause & exit /b 1
)

REM ---- 2. create venv -------------------------------------------------
if not exist "%PYROOT%\Scripts\python.exe" (
  echo [2/6] Creating virtual environment...
  %PY% -m venv "%PYROOT%"
  if errorlevel 1 (
    echo [ERROR] Failed to create venv.
    pause & exit /b 1
  )
) else (
  echo [2/6] Virtual environment already exists, reusing.
)

set "VPY=%PYROOT%\Scripts\python.exe"

REM ---- 3. install deps ------------------------------------------------
echo [3/6] Installing dependencies ^(this takes a few minutes^)...
"%VPY%" -m pip install --upgrade pip -q
if errorlevel 1 goto :pipslow

"%VPY%" -m pip install -q torch --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 (
  echo      CUDA build failed, falling back to default index...
  "%VPY%" -m pip install -q torch
)

"%VPY%" -m pip install -q faster-whisper "av==13.1.0" onnxruntime numpy soundfile tqdm soxr
if errorlevel 1 goto :pipfail

echo [3/6] Dependencies installed.

REM ---- 4. bundled CUDA runtime for ctranslate2 -------------------------
echo [4/6] Preparing CUDA runtime for ctranslate2...
"%VPY%" -m pip install -q nvidia-cublas-cu12 nvidia-cudnn-cu12
if errorlevel 1 (
  echo      [warn] Could not install nvidia packages; GPU inference may fail.
) else (
  "%VPY%" "%ROOT%tools\copy_cuda_dlls.py"
)

REM ---- 5. download models --------------------------------------------
echo [5/6] Downloading models ^(about 3.5 GB, one time^)...
if not exist "%MODELS%" mkdir "%MODELS%"
"%VPY%" "%ROOT%tools\download_models.py"
if errorlevel 1 (
  echo [ERROR] Model download failed. Check your network / proxy and rerun.
  pause & exit /b 1
)

REM ---- 6. check ffmpeg -----------------------------------------------
echo [6/6] Checking ffmpeg...
set "FF=0"
if exist "%ROOT%bin\ffmpeg.exe" set "FF=1"
if "%FF%"=="0" (
  where ffmpeg >nul 2>&1 && set "FF=2"
)
if "%FF%"=="0" (
  echo.
  echo [WARN] ffmpeg not found.
  echo        Put ffmpeg.exe into: %ROOT%bin\
  echo        Download: https://www.gyan.dev/ffmpeg/builds/
) else (
  echo      ffmpeg OK
)

echo.
echo  ============================================
echo    Install complete.
echo    Double-click:  start.cmd
echo  ============================================
echo.
pause
exit /b 0

:pipslow
echo [ERROR] pip upgrade failed. If you are behind a proxy, set it first:
echo         set HTTPS_PROXY=http://127.0.0.1:7897
pause & exit /b 1

:pipfail
echo [ERROR] Dependency installation failed.
echo         For users in mainland China, try a mirror:
echo         "%VPY%" -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
pause & exit /b 1
