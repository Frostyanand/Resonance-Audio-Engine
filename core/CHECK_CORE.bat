@echo off
setlocal
"%~dp0bin\jarvis-core.exe" status --port 11440 %*
endlocal
