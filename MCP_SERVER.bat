@echo off
setlocal
set "PYTHONIOENCODING=utf-8"
set "PYTHONPATH=%~dp0"
"%~dp0.venv-speech\Scripts\python.exe" -m app.mcp_server %*
exit /b %ERRORLEVEL%
