@echo off
rem Records a standard benchmark of model configurations made on the Models page into the benchmarks folder, then
rem shows the benchmarks page with the new results. It asks which ones to use; see app\scripts\benchmark.ts for options.
setlocal
call "%~dp0app\scripts\prepare.cmd" || (pause & exit /b 1)
node --experimental-transform-types --disable-warning=ExperimentalWarning "%~dp0app\scripts\benchmark.ts" %*
set "benchmark_exit=%errorlevel%"
rem (double-clicked: keep the window open to show an error)
if not "%benchmark_exit%"=="0" if "%~1"=="" pause
exit /b %benchmark_exit%
