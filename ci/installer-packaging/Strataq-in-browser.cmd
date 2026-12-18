@echo off
rem Starts the installed Strataq's server and opens its page in your browser. The installer puts this file in the
rem Strataq folder and a "Strataq in browser" shortcut to it in the Start menu (installer-hooks.nsh). This window
rem shows the page's address and the server's messages; close it to stop Strataq. --auto-expose lets other computers
rem on your network use Strataq, unless the Models tab's Connect section says otherwise. Arguments go to the server
rem (--help lists them).
title Strataq in browser
"%~dp0app\node\node.exe" --experimental-transform-types --disable-warning=ExperimentalWarning ^
    "%~dp0app\src\server\main.ts" --open --auto-expose %*
if errorlevel 1 pause
