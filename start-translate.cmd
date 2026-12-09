@echo off
REM =============================================================
REM  Start the local translation service (Hy-MT3-1.8B)
REM
REM  This is OPTIONAL. The Web UI can start it on demand
REM  (the "check translation service" button).
REM
REM  Requires llama-server in bin\llama\ (download separately,
REM  see README "Translation service" section).
REM =============================================================
setlocal
set "ROOT=%~dp0"
set "LLAMA=%ROOT%bin\llama"
set "MODEL=%ROOT%models\translate\Hy-MT3-1.8B-Q8_0.gguf"

if not exist "%MODEL%" (
  echo [ERROR] Translation model not found:
  echo   %MODEL%
  echo Run install.cmd first.
  pause & exit /b 1
)
if not exist "%LLAMA%\llama-server.exe" (
  echo [ERROR] llama-server not found in:
  echo   %LLAMA%
  echo.
  echo Download a llama.cpp Windows release and extract
  echo llama-server.exe plus its DLLs into that folder.
  echo See README section "Translation service".
  pause & exit /b 1
)

cd /d "%LLAMA%"
echo [translate] model:    %MODEL%
echo [translate] endpoint: http://127.0.0.1:8095
echo.

llama-server.exe ^
  --model "%MODEL%" ^
  --host 127.0.0.1 --port 8095 ^
  --ctx-size 16384 ^
  --n-gpu-layers 99 ^
  --flash-attn on ^
  --threads 12 ^
  --parallel 2 ^
  --jinja ^
  --alias Hy-MT3-1.8B ^
  --no-warmup

if errorlevel 1 (
  echo.
  echo [ERROR] exited with code %errorlevel%
  echo Common causes: not enough VRAM, or missing DLLs in bin\llama
  pause
)
