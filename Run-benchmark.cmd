@echo off
rem Records a standard benchmark of profiles made on the Models tab into the benchmarks folder; the benchmarks page
rem (benchmarks.html) shows the results. It asks which profiles to use; see app\scripts\benchmark.ts for its options.
setlocal
where node >nul 2>nul || (echo Strataq needs Node.js 24 or newer: https://nodejs.org & pause & exit /b 1)
if not exist "%~dp0app\node_modules" (
    echo Installing Strataq's packages...
    pushd "%~dp0app" && call npm ci && popd || (pause & exit /b 1)
)
node "%~dp0app\scripts\benchmark.ts" %*
set "benchmark_exit=%errorlevel%"
if "%~1"=="" pause
exit /b %benchmark_exit%
