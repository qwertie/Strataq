@echo off
rem Starts Strataq's desktop window from a source checkout. The first start installs the packages and builds the
rem page and the desktop app, which needs Rust (https://rustup.rs); they are built again whenever their sources
rem changed. Run-WebUI-on-Windows.cmd starts Strataq with its page in your browser instead. "--shortcut" also adds
rem Strataq to the Start menu, as a shortcut to this file. The window's server gets this checkout's folder
rem (--checkout), which holds its engine builds and user-data folder.
setlocal
set "STRATAQ_LAUNCHER=%~f0"
if "%~1"=="--shortcut" powershell -NoProfile -Command ^
    "$link = [Environment]::GetFolderPath('Programs') + '\Strataq.lnk';" ^
    "$s = (New-Object -ComObject WScript.Shell).CreateShortcut($link);" ^
    "$s.TargetPath = $env:STRATAQ_LAUNCHER; $s.WorkingDirectory = Split-Path $env:STRATAQ_LAUNCHER;" ^
    "$s.IconLocation = Join-Path $s.WorkingDirectory 'app\desktop\icons\icon.ico';" ^
    "$s.WindowStyle = 7; $s.Save(); 'Strataq is in the Start menu now.'"
call "%~dp0app\scripts\prepare.cmd" --desktop || (pause & exit /b 1)
start "" "%~dp0app\desktop\target\release\strataq.exe" --checkout "%~dp0." --grant-agent-access
