@echo off
rem Builds Strataq's engine programs and its picture reader for this PC's graphics card into engine\build\cuda-release
rem (NVIDIA) or engine\build\hip-release (AMD), where the app finds them. "Build-engine.cmd strata-qwen4" builds one
rem engine (strata-qwen4, strata-ds41 or strata-q36) and the picture reader; "Build-engine.cmd strata-vision" builds
rem only the picture reader; without a name it builds all three engines and the reader. strata-q38 is the old name of
rem strata-qwen4. The Models tab runs it in a new window when a model's engine is missing. It needs Visual Studio's C++
rem tools with CMake, NVIDIA's CUDA Toolkit or AMD's HIP SDK, and Git for the picture reader's llama.cpp source.
rem STRATAQ_HIP_ARCH (e.g. gfx1100) sets the AMD chip when it cannot be detected. "--tests" builds everything, the
rem test programs included, for ctest (docs/DEVELOPING.md, "GPU tests").
rem Delayed expansion requires checkout and SDK paths without exclamation marks.
setlocal EnableExtensions EnableDelayedExpansion
set "checkout=%~dp0"
set "tests=OFF"
set "targets="
for %%a in (%*) do (
    if "%%a"=="--tests" (
        set "tests=ON"
    ) else if "%%a"=="strata-q38" (
        set "targets=!targets! strata-qwen4"
    ) else (
        set "targets=!targets! %%a"
    )
)
if not defined targets set "targets=strata-qwen4 strata-ds41 strata-q36"
rem The engines among the targets; the picture reader is built in any case
set "engines="
for %%t in (%targets%) do (
    if not "%%t"=="strata-vision" set "engines=!engines! %%t"
    if not "%%t"=="strata-qwen4" if not "%%t"=="strata-ds41" if not "%%t"=="strata-q36" if not "%%t"=="strata-vision" (
        echo There is nothing called "%%t" to build. The engines are strata-qwen4, strata-ds41 and strata-q36, and the
        echo picture reader is strata-vision.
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
rem gpu_options: the compiler options of the card, which the picture reader's GPU build takes too
set "gpu_options="
if "%backend%"=="cuda" (
    where nvcc >nul 2>nul || if defined CUDA_PATH set "PATH=!CUDA_PATH!\bin;!PATH!"
    where nvcc >nul 2>nul || (
        echo NVIDIA's CUDA Toolkit was not found. Install it from https://developer.nvidia.com/cuda-downloads,
        echo then try again.
        goto :failed
    )
    set "gpu_options=-DSTRATA_ENABLE_CUDA=ON -DSTRATA_ENABLE_HIP=OFF -DCMAKE_CUDA_ARCHITECTURES=native"
) else (
    call :find_hip || goto :failed
)

set "what=%engines%"
set "build_targets=--target%engines%"
if "%tests%"=="ON" (
    set "what= the engines and their tests"
    set "build_targets="
)
if not "%engines%"=="" (
    echo Building%what% for %backend% in "%build%"
    cmake -S "%checkout%engine" -B "%build%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_BUILD_DSV41=ON ^
        -DSTRATA_BUILD_TESTS=%tests% %gpu_options% || goto :failed
    cmake --build "%build%" %build_targets% || goto :failed
)
if not exist "%build%" mkdir "%build%"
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
set "reader=the picture reader"
call :build_readers || (
    set "reader="
    echo.
    echo The picture reader was not built, so models will run without pictures. The messages above say why.
)
echo.
echo Done:%what% %reader% in "%build%". Strataq's Models tab finds them by itself.
if "%tests%"=="ON" echo Run the tests with: ctest --test-dir "%build%" --output-on-failure
if "%~1"=="" pause
exit /b 0

:failed
echo.
echo The build did not finish. The messages above say why.
rem (double-clicked: keep the window open)
if "%~1"=="" pause
exit /b 1

rem Builds the picture reader (engine\tools\vision) into the engines' folder: llama.cpp's picture library, from its
rem source at the commit the engine's ggml comes from, for this PC's processor and, on an AMD card, the card too (an
rem NVIDIA build reads on the card or the processor). Fails if Git or the download is missing.
:build_readers
where git >nul 2>nul || (
    echo Git, which gets the picture reader's llama.cpp source, was not found. Install it from https://git-scm.com,
    echo then try again.
    exit /b 1
)
set /p commit=<"%checkout%engine\third_party\llama.cpp.commit"
set "llama=%checkout%engine\third_party\llama.cpp"
set "have="
if exist "%llama%\.git" for /f %%h in ('git -C "%llama%" rev-parse HEAD 2^>nul') do set "have=%%h"
if not "%have%"=="%commit%" (
    echo Getting llama.cpp %commit% for the picture reader
    if not exist "%llama%\.git" git init -q "%llama%" || exit /b 1
    git -C "%llama%" remote remove origin >nul 2>nul
    git -C "%llama%" remote add origin https://github.com/ggml-org/llama.cpp.git || exit /b 1
    git -C "%llama%" fetch -q --depth 1 origin %commit% || exit /b 1
    git -C "%llama%" checkout -q --force FETCH_HEAD || exit /b 1
)
if "%backend%"=="cuda" (
    set "reader_options=-DSTRATA_VISION_CUDA=ON %gpu_options%"
    call :build_reader vision-cuda strata-vision || exit /b 1
) else (
    set "reader_options="
    call :build_reader vision-cpu strata-vision || exit /b 1
    rem (ggml compiles its HIP sources as C++, so the SDK's flags go to the C++ compiler too)
    set "reader_options=-DSTRATA_VISION_HIP=ON "-DSTRATA_VISION_HIP_ARCHS=%arch%" %gpu_options% "-DCMAKE_CXX_FLAGS=%hip_flags%""
    call :build_reader vision-hip strata-vision-hip || exit /b 1
)
exit /b 0

rem Builds one picture reader in engine\build\<%1> with reader_options and copies it, as %2.exe, beside the engines.
rem It is built for this PC's processor only (STRATA_PORTABLE=OFF), as the engines are.
:build_reader
set "folder=%checkout%engine\build\%~1"
echo Building the picture reader %~2 in "%folder%"
cmake -S "%checkout%engine\tools\vision" -B "%folder%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=OFF ^
    "-DLLAMA_DIR=%llama:\=/%" %reader_options% || exit /b 1
cmake --build "%folder%" --target strata-vision || exit /b 1
copy /y "%folder%\bin\%~2.exe" "%build%\" >nul || exit /b 1
exit /b 0

rem Finds the HIP SDK (ROCM_PATH, HIP_PATH, the checkout's .rocm-win or the rocm-sdk command), its compiler and the
rem card's chip, and adds the HIP options to gpu_options. Sets rocm to the SDK's folder and arch to the chips.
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
set "gpu_options=%gpu_options% -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF "-DCMAKE_HIP_ARCHITECTURES=%arch%""
set "gpu_options=%gpu_options% "-DCMAKE_PREFIX_PATH=%rocm:\=/%" "-DCMAKE_HIP_COMPILER_ROCM_ROOT=%rocm:\=/%""
set "gpu_options=%gpu_options% "-DCMAKE_HIP_COMPILER=%clang%/clang++.exe""
rem The compiler needs the SDK's folder and its device library too, which the pip SDK keeps under lib\llvm. The flags
rem are split at spaces, so a folder with spaces in its name goes by its short name
set "flag_path=%rocm%"
if not "%rocm: =%"=="%rocm%" for %%p in ("%rocm%") do set "flag_path=%%~fsp"
set "flag_path=%flag_path:\=/%"
set "hip_flags=--rocm-path=%flag_path%"
set "bitcode=lib/llvm/amdgcn/bitcode"
if exist "%rocm%\%bitcode%" set "hip_flags=%hip_flags% --rocm-device-lib-path=%flag_path%/%bitcode%"
set "gpu_options=%gpu_options% "-DCMAKE_HIP_FLAGS=%hip_flags%""
set "gpu_options=%gpu_options% "-DCMAKE_C_COMPILER=%clang%/clang.exe" "-DCMAKE_CXX_COMPILER=%clang%/clang++.exe""
set "ROCM_PATH=%rocm%"
set "PATH=%rocm%\bin;%PATH%"
exit /b 0

:no_hip
echo AMD's HIP SDK was not found. Install it from https://www.amd.com/en/developer/resources/rocm-hub/hip-sdk.html
echo or set ROCM_PATH to a ROCm folder, then try again.
exit /b 1
