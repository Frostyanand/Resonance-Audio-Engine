@echo off
setlocal
"%~dp0bin\jarvis-core.exe" stop --port 11440 %*
endlocal
