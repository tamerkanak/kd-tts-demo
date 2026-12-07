@echo off
REM Start the classroom demo without touching the internet (models are cached).
cd /d "%~dp0"
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
"%USERPROFILE%\.venvs\kd-tts-demo\Scripts\python.exe" app.py %*
pause
