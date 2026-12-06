@echo off
rem Builds Strataq's engine programs for this PC's graphics card into engine\build\cuda-release (NVIDIA) or
rem engine\build\hip-release (AMD), where the app finds them. "Build-engine.cmd strata-q38" builds one engine
rem (strata-q38, strata-ds41 or strata-q36); without a name it builds all three. The Models tab runs it in a new window
rem when a model's engine is missing. It needs Visual Studio's C++ tools with CMake, and NVIDIA's CUDA Toolkit or
rem AMD's HIP SDK. STRATAQ_HIP_ARCH (e.g. gfx1100) sets the AMD chip when it cannot be detected. "--tests" builds
rem everything, the test programs included, for ctest (docs/DEVELOPING.md, "GPU tests").
rem Delayed expansion requires checkout and SDK paths without exclamation marks.
setlocal EnableExtensions EnableDelayedExpansion
set "checkout=%~dp0"
set "tests=OFF"
set "targets="
for %%a in (%*) do (
    if "%%a"=="--tests" (
        set "tests=ON"
    ) else (
        set "targets=!targets! %%a"
    )
)
if not defined targets set "targets=strata-q38 strata-ds41 strata-q36"
for %%t in (%targets%) do (
    if not "%%t"=="strata-q38" if not "%%t"=="strata-ds41" if not "%%t"=="strata-q36" (
        echo There is no engine called "%%t". The engines are strata-q38, strata-ds41 and strata-q36.
        goto :failed
    )
)

rem Visual Studio's C++ tools, which also bring CMake and Ninja
set "vs="
set "find_vs=-latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64"
pushd "%ProgramFiles(x86)%\Microsoft Visual Studio\Installer" 2>nul && (
    for /f "usebackq delims=" %%i in (`.\vswhere.exe %find_vs% -property installationPath`) do (
        set "vs=%%i"
    )
    popd
)
if not defined vs (
    echo Visual Studio's C++ tools were not found. Install "Build Tools for Visual Studio" from
    echo https://visualstudio.microsoft.com/downloads/ and choose "Desktop development with C++", then try again.
    goto :failed
)
call "%vs%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul || goto :failed
where cmake >nul 2>nul && where ninja >nul 2>nul || (
    echo CMake or Ninja was not found. In the Visual Studio Installer, modify your Build Tools and add
    echo "C++ CMake tools for Windows", then try again.
    goto :failed
)

rem The graphics card: an NVIDIA card wins over an AMD one, which may be the processor's own
set "backend="
for /f "delims=" %%n in ('powershell -NoProfile -Command "(Get-CimInstance Win32_VideoController).Name"') do (
    echo %%n| findstr /i "NVIDIA" >nul && set "backend=cuda"
    if not defined backend echo %%n| findstr /i "AMD Radeon" >nul && set "backend=hip"
)
if not defined backend (
    echo No NVIDIA or AMD graphics card was found. Strataq's engines need one of them.
    goto :failed
)
set "build=%checkout%engine\build\%backend%-release"
set "options=-DCMAKE_BUILD_TYPE=Release -DSTRATA_BUILD_DSV41=ON -DSTRATA_BUILD_TESTS=%tests%"
if "%backend%"=="cuda" (
    where nvcc >nul 2>nul || if defined CUDA_PATH set "PATH=!CUDA_PATH!\bin;!PATH!"
    where nvcc >nul 2>nul || (
        echo NVIDIA's CUDA Toolkit was not found. Install it from https://developer.nvidia.com/cuda-downloads,
        echo then try again.
        goto :failed
    )
    set "options=!options! -DSTRATA_ENABLE_CUDA=ON -DSTRATA_ENABLE_HIP=OFF -DCMAKE_CUDA_ARCHITECTURES=native"
) else (
    call :find_hip || goto :failed
)

set "what=%targets%"
set "build_targets=--target %targets%"
if "%tests%"=="ON" (
    set "what=the engines and their tests"
    set "build_targets="
)
echo Building %what% for %backend% in "%build%"
cmake -S "%checkout%engine" -B "%build%" -G Ninja %options% || goto :failed
cmake --build "%build%" %build_targets% || goto :failed
if "%backend%"=="hip" (
    rem Beside the engine, the HIP runtime is loaded instead of the graphics driver's copy in System32, which may not
    rem match the SDK the engine was built with
    for %%d in ("%rocm%\bin\amdhip64_*.dll" "%rocm%\bin\amd_comgr*.dll" "%rocm%\bin\rocm_kpack.dll") do (
        if exist "%%~d" copy /y "%%~d" "%build%\" >nul
    )
    rem The engine looks for the prompt's matrix tuning tables of its card in the tuning folder beside it
    if not exist "%build%\tuning" mkdir "%build%\tuning"
    copy /y "%checkout%engine\tools\hip\*.txt" "%build%\tuning\" >nul
)
echo.
echo Done: %what% in "%build%". Strataq's Models tab finds them by itself.
if "%tests%"=="ON" echo Run the tests with: ctest --test-dir "%build%" --output-on-failure
if "%~1"=="" pause
exit /b 0

:failed
echo.
echo The build did not finish. The messages above say why.
rem (double-clicked: keep the window open)
if "%~1"=="" pause
exit /b 1

rem Finds the HIP SDK (ROCM_PATH, HIP_PATH, the checkout's .rocm-win or the rocm-sdk command), its compiler and the
rem card's chip, and adds the HIP options. Sets rocm to the SDK's folder.
:find_hip
set "rocm=%ROCM_PATH%"
if not defined rocm set "rocm=%HIP_PATH%"
if not defined rocm if exist "%checkout%.rocm-win\Lib\site-packages\_rocm_sdk_devel" (
    set "rocm=%checkout%.rocm-win\Lib\site-packages\_rocm_sdk_devel"
)
if not defined rocm for /f "delims=" %%r in ('rocm-sdk path --root 2^>nul') do set "rocm=%%r"
if not defined rocm goto :no_hip
rem (a trailing backslash would end the quoted CMake options early)
if "%rocm:~-1%"=="\" set "rocm=%rocm:~0,-1%"
set "llvm=%rocm%\lib\llvm\bin"
if not exist "%llvm%\clang++.exe" set "llvm=%rocm%\bin"
if not exist "%llvm%\clang++.exe" goto :no_hip
rem The chips of the AMD cards, each once (amdgpu-arch lists one line per card), separated by ";"
set "arch=%STRATAQ_HIP_ARCH%"
if not defined arch (
    set "found=;"
    pushd "%llvm%"
    for /f %%a in ('.\amdgpu-arch.exe') do if "!found:;%%a;=!"=="!found!" set "found=!found!%%a;"
    popd
    if not "!found!"==";" set "arch=!found:~1,-1!"
)
if not defined arch (
    echo The AMD graphics chip could not be detected. Set STRATAQ_HIP_ARCH to its name, for example
    echo "set STRATAQ_HIP_ARCH=gfx1100" for a Radeon RX 7900, and run this again.
    exit /b 1
)
rem CMake is told the SDK's folder: it would otherwise ask the first hipconfig on PATH, which may be another SDK's
set "clang=%llvm:\=/%"
set "options=%options% -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF "-DCMAKE_HIP_ARCHITECTURES=%arch%""
set "options=%options% "-DCMAKE_PREFIX_PATH=%rocm:\=/%" "-DCMAKE_HIP_COMPILER_ROCM_ROOT=%rocm:\=/%""
set "options=%options% "-DCMAKE_HIP_COMPILER=%clang%/clang++.exe""
rem The compiler needs the SDK's folder and its device library too, which the pip SDK keeps under lib\llvm. The flags
rem are split at spaces, so a folder with spaces in its name goes by its short name
set "flag_path=%rocm%"
if not "%rocm: =%"=="%rocm%" for %%p in ("%rocm%") do set "flag_path=%%~fsp"
set "flag_path=%flag_path:\=/%"
set "hip_flags=--rocm-path=%flag_path%"
set "bitcode=lib/llvm/amdgcn/bitcode"
if exist "%rocm%\%bitcode%" set "hip_flags=%hip_flags% --rocm-device-lib-path=%flag_path%/%bitcode%"
set "options=%options% "-DCMAKE_HIP_FLAGS=%hip_flags%""
set "options=%options% "-DCMAKE_C_COMPILER=%clang%/clang.exe" "-DCMAKE_CXX_COMPILER=%clang%/clang++.exe""
set "ROCM_PATH=%rocm%"
set "PATH=%rocm%\bin;%PATH%"
exit /b 0

:no_hip
echo AMD's HIP SDK was not found. Install it from https://www.amd.com/en/developer/resources/rocm-hub/hip-sdk.html
echo or set ROCM_PATH to a ROCm folder, then try again.
exit /b 1
