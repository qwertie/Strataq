@echo off
rem Readies the app folder for the checkout's launchers: checks for Node.js, installs the packages on the first start
rem and builds what is out of date with build-if-stale.ts, which gets this script's arguments.
setlocal
cd /d "%~dp0.."
node -e "process.exit(Number(process.versions.node.split('.')[0] < 24))" >nul 2>nul || (
    echo Strataq needs Node.js 24 or newer. Install it from https://nodejs.org, then open a new terminal.
    exit /b 1
)
if not exist node_modules (
    echo Installing Strataq's packages...
    call npm ci || exit /b 1
)
node --experimental-transform-types --disable-warning=ExperimentalWarning scripts\build-if-stale.ts %*
exit /b %errorlevel%
