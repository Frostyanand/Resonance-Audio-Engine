@echo off
setlocal
set "OMNIVOICE_DATA_DIR=%~dp0..\..\workspaces\audio-engine"
if not exist "%~dp0..\..\modules" set "OMNIVOICE_DATA_DIR=%~dp0workspace"
"%~dp0.venv\Scripts\python.exe" -m backend.mcp_server %*
exit /b %ERRORLEVEL%
