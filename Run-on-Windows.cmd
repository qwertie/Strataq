@echo off
rem Starts Strataq's desktop window from a source checkout. The first start installs the packages and builds the
rem page and the desktop app, which needs Rust (https://rustup.rs); they are built again whenever their sources
rem changed. Run-WebUI-on-Windows.cmd starts Strataq with its page in your browser instead.
call "%~dp0app\scripts\prepare.cmd" --desktop || (pause & exit /b 1)
start "" "%~dp0app\desktop\target\release\strataq.exe"
