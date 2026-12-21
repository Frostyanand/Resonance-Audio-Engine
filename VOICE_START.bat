@echo off
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start_voice.ps1" %*
exit /b %ERRORLEVEL%
