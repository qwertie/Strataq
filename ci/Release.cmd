@echo off
setlocal
node --experimental-transform-types --disable-warning=ExperimentalWarning "%~dp0release.ts" %*
set "code=%ERRORLEVEL%"
if "%~1"=="" pause
exit /b %code%
