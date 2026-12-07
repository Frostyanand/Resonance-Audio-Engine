@echo off
setlocal
title Jarvis Core Runtime Provisioner
"%~dp0bin\jarvis-core.exe" ensure --port 11440 %*
endlocal
