@echo off
setlocal
node "%~dp0release.ts" %*
set "code=%ERRORLEVEL%"
if "%~1"=="" pause
exit /b %code%
