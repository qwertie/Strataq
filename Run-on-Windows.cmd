@echo off
rem Starts Strataq from a source checkout: the desktop window if it has been built (npm run desktop in app\),
rem otherwise the server, with its page in your browser. The first start installs the packages; the page and the
rem desktop app are built again whenever their sources changed.
setlocal
cd /d "%~dp0app"
where node >nul 2>nul || (echo Strataq needs Node.js 24 or newer: https://nodejs.org & pause & exit /b 1)
if not exist node_modules (
    echo Installing Strataq's packages...
    call npm ci || (pause & exit /b 1)
)
node scripts\build-if-stale.ts --desktop || (pause & exit /b 1)
if exist desktop\target\release\strataq.exe (
    start "" desktop\target\release\strataq.exe
    exit /b 0
)
node src\server\main.ts --open %*
if errorlevel 1 pause
