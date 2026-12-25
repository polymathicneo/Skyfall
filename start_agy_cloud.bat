@echo off
cd /d "%~dp0"
set "PY=%~dp0.venv-gpu\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" "%~dp0run_gpu_live.py" --hud --brain antigravity --no-local-caption --agy-vision-fallback --agy-executor-model gemini-helium-low --fast-reflexes --prewarm-agy --stream-fps 6 --agy-single-model --voice-to-agy --whisper-model base %*
if errorlevel 1 if "%~1"=="" pause
