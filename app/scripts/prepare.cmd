@echo off
rem Readies the app folder for the checkout's launchers: checks for Node.js, installs the packages on the first start
rem and builds what is out of date with build-if-stale.ts, which gets this script's arguments.
setlocal
cd /d "%~dp0.."
where node >nul 2>nul || (echo Strataq needs Node.js 24 or newer: https://nodejs.org & exit /b 1)
if not exist node_modules (
    echo Installing Strataq's packages...
    call npm ci || exit /b 1
)
node scripts\build-if-stale.ts %*
exit /b %errorlevel%
