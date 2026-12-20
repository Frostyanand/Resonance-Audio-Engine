@echo off
setlocal
set "OMNIVOICE_DATA_DIR=%~dp0..\..\workspaces\audio-engine"
if not exist "%~dp0..\..\modules" set "OMNIVOICE_DATA_DIR=%~dp0workspace"
if "%OMNIVOICE_PORT%"=="" set "OMNIVOICE_PORT=11460"
if "%JARVIS_CORE_URL%"=="" (
    if exist "%~dp0..\..\core\START_CORE.bat" set "JARVIS_CORE_URL=http://127.0.0.1:11440"
)
"%~dp0.venv\Scripts\python.exe" -m backend.mcp_server %*
exit /b %ERRORLEVEL%
