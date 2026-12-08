@echo off
rem Installs, with winget, the tools that running Strataq from its source needs and that this PC lacks: Node.js,
rem Rust (for the desktop window), Visual Studio's C++ Build Tools with CMake and, for an NVIDIA card, the CUDA
rem Toolkit. It asks Build-engine.cmd --check what is missing. AMD's HIP SDK is not on winget, so for an AMD card it
rem opens AMD's download page. Each installer may ask for permission to change the PC.
setlocal EnableExtensions
rem The parts of Visual Studio that the engine's build needs: the C++ tools, and CMake with Ninja
set "vs_parts=--add Microsoft.VisualStudio.Workload.VCTools --add Microsoft.VisualStudio.Component.VC.CMake.Project"
set "checkout=%~dp0"
set "failed="
set "vs_package=Microsoft.VisualStudio.2022.BuildTools"
where winget >nul 2>nul || (
    echo winget, Windows' package installer, was not found. Install "App Installer" from the Microsoft Store, or
    echo install the tools by hand: see "Build from source" in README.md.
    pause
    exit /b 1
)
set "winget=winget install --exact --source winget --accept-package-agreements --accept-source-agreements --id"

rem Node.js 24 or newer
set "node_major=0"
for /f "tokens=1 delims=." %%v in ('node --version 2^>nul') do set "node_major=%%v"
set "node_major=%node_major:v=%"
if %node_major% LSS 24 (
    echo Installing Node.js...
    %winget% OpenJS.NodeJS.LTS || set "failed=1"
)
rem Rust, which builds the desktop window
where cargo >nul 2>nul || if not exist "%USERPROFILE%\.cargo\bin\cargo.exe" (
    echo Installing Rust...
    %winget% Rustlang.Rustup || set "failed=1"
)
rem Keep the check's advice visible for tools that cannot be installed here.
call "%checkout%Build-engine.cmd" --check
for /f "tokens=2 delims=[]" %%t in ('call "%checkout%Build-engine.cmd" --check ^| findstr /b "Missing"') do (
    call :install %%t
)
echo.
if defined failed (
    echo Some tools could not be installed. Read the errors above and try again.
    pause
    exit /b 1
)
echo Done. Close this window and open Run-on-Windows.cmd: a new window sees the newly installed tools.
pause
exit /b 0

rem Installs the tool that Build-engine.cmd --check tagged %1, or says what to do.
:install
if "%~1"=="vs" (
    echo Installing Visual Studio's C++ Build Tools with CMake. This takes a while.
    %winget% %vs_package% --override "--wait --passive --norestart %vs_parts% --includeRecommended" || set "failed=1"
) else if "%~1"=="cmake" (
    echo Adding C++ CMake tools to Visual Studio...
    call :add_cmake
) else if "%~1"=="cuda" (
    echo Installing NVIDIA's CUDA Toolkit...
    %winget% Nvidia.CUDA || set "failed=1"
) else if "%~1"=="hip" (
    echo AMD's HIP SDK must be installed by hand. Opening its download page...
    start "" "https://www.amd.com/en/developer/resources/rocm-hub/hip-sdk.html"
) else (
    echo This one cannot be installed for you; Build-engine.cmd --check above says what to do.
)
exit /b 0

rem Adds the C++ CMake tools to the newest Visual Studio that has the C++ tools.
:add_cmake
set "installer=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer"
set "find_vs=-latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64"
for /f "usebackq delims=" %%i in (`"%installer%\vswhere.exe" %find_vs% -property installationPath`) do (
    start "" /wait "%installer%\setup.exe" modify --installPath "%%i" %vs_parts% --passive --norestart
    if errorlevel 1 set "failed=1"
)
exit /b 0
