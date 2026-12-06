@echo off
rem Records a standard benchmark of profiles made on the Models tab into the benchmarks folder, then shows the
rem benchmarks page with the new results. It asks which profiles to use; see app\scripts\benchmark.ts for its options.
setlocal
where node >nul 2>nul || (echo Strataq needs Node.js 24 or newer: https://nodejs.org & pause & exit /b 1)
pushd "%~dp0app"
if not exist node_modules (
    echo Installing Strataq's packages...
    call npm ci || (pause & exit /b 1)
)
if not exist dist\benchmarks.html (
    call npm run build || (pause & exit /b 1)
)
popd
node "%~dp0app\scripts\benchmark.ts" %*
set "benchmark_exit=%errorlevel%"
rem (double-clicked: keep the window open to show an error)
if not "%benchmark_exit%"=="0" if "%~1"=="" pause
exit /b %benchmark_exit%
