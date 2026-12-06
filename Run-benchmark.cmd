@echo off
rem Records a standard benchmark of profiles made on the Models tab into the benchmarks folder, then shows the
rem benchmarks page with the new results. It asks which profiles to use; see app\scripts\benchmark.ts for its options.
setlocal
call "%~dp0app\scripts\prepare.cmd" || (pause & exit /b 1)
node "%~dp0app\scripts\benchmark.ts" %*
set "benchmark_exit=%errorlevel%"
rem (double-clicked: keep the window open to show an error)
if not "%benchmark_exit%"=="0" if "%~1"=="" pause
exit /b %benchmark_exit%
