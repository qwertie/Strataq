@echo off
rem Starts Strataq's server from a source checkout, with its page in your browser. The first start installs the
rem packages and builds the page; it is built again whenever its sources changed. Run-on-Windows.cmd starts the
rem desktop window instead. Arguments go to the server (see npm start -- --help in app), after this
rem checkout's folder (--checkout), which holds its engine builds and user-data folder. --auto-expose lets other
rem computers on your network use it, unless the Models tab's Connect section says otherwise.
setlocal
cd /d "%~dp0app"
call scripts\prepare.cmd || (pause & exit /b 1)
node --experimental-transform-types --disable-warning=ExperimentalWarning ^
    src\server\main.ts --checkout "%~dp0." --open --auto-expose %*
if errorlevel 1 pause
