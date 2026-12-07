@echo off
setlocal
set "PYTHONIOENCODING=utf-8"
set "PYTHONPATH=%~dp0"
"%~dp0.venv-speech\Scripts\python.exe" -m app.ptt_cli %*
exit /b %ERRORLEVEL%
