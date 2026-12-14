@echo off
rem Builds Strataq's engine programs and its picture reader for this PC's graphics card into engine\build\cuda-release
rem (NVIDIA) or engine\build\hip-release (AMD), where the app finds them. "Build-engine.cmd strata-qwen4" builds one
rem engine (strata-qwen4, strata-ds41 or strata-q36) and the picture reader; "Build-engine.cmd strata-vision" builds
rem only the picture reader; without a name it builds all three engines and the reader. Engines come with strataq-util,
rem which reads the GPUs for the app's Monitor tab. strata-q38 is the old name of strata-qwen4.
rem The Models tab runs it in a new window when a model's engine is missing. It needs Visual Studio's C++
rem tools with CMake, and NVIDIA's CUDA Toolkit or AMD's HIP SDK (Install-build-tools.cmd installs them); it downloads
rem the picture reader's llama.cpp source with Windows' own curl and tar. STRATAQ_HIP_ARCH (e.g. gfx1100) sets the AMD
rem chip when it cannot be detected. "--tests" builds everything, the test programs included, for ctest
rem (docs/DEVELOPING.md, "GPU tests"). "--check" builds nothing: it prints a "Missing [tool] ..." line for each tool
rem that is not there (tool: vs, cmake, gpu, cuda, hip, hip-arch or download), which the Models tab and
rem Install-build-tools.cmd read. For release packages (ci/installer-packaging/README.md), built on PCs without the
rem card:
rem STRATAQ_BACKEND (cuda or hip) sets the kind of card, STRATAQ_CUDA_ARCH the NVIDIA architectures (CMake's list;
rem default: this PC's card), STRATAQ_PORTABLE=ON builds for any x86-64 processor with AVX2, and STRATAQ_SKIP_VISION=ON
rem skips building the picture reader (used by CI when restoring a cached reader).
rem Delayed expansion requires checkout and SDK paths without exclamation marks.
rem "Build-engine.cmd strata-onnx" builds only the optional CPU text engine (docs/ONNX.md).
setlocal EnableExtensions EnableDelayedExpansion
set "checkout=%~dp0"
set "tests=OFF"
set "check="
set "targets="
set "onnx="
for %%a in (%*) do (
    if "%%a"=="--tests" (
        set "tests=ON"
    ) else if "%%a"=="--check" (
        set "check=1"
    ) else if "%%a"=="strata-onnx" (
        set "onnx=1"
    ) else if "%%a"=="strata-q38" (
        set "targets=!targets! strata-qwen4"
    ) else (
        set "targets=!targets! %%a"
    )
)
if defined onnx (
    if defined targets (
        echo Build strata-onnx separately.
        goto :failed
    )
    goto :tools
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

:tools
rem The tools: each one that is missing is reported, so that one try lists everything to install
set "problems=0"
rem Visual Studio's C++ tools, which also bring CMake and Ninja
set "vs="
set "find_vs=-latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64"
pushd "%ProgramFiles(x86)%\Microsoft Visual Studio\Installer" 2>nul && (
    for /f "usebackq delims=" %%i in (`.\vswhere.exe %find_vs% -property installationPath`) do (
        set "vs=%%i"
    )
    popd
)
if defined vs call "%vs%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul || set "vs="
if not defined vs (
    call :missing vs "Visual Studio's C++ tools were not found. Install Build Tools for Visual Studio from" ^
        "https://visualstudio.microsoft.com/downloads/ with Desktop development with C++ and C++ CMake tools" ^
        "for Windows."
) else (
    where cmake >nul 2>nul && where ninja >nul 2>nul || call :missing cmake "CMake or Ninja was not found. In the" ^
        "Visual Studio Installer, modify your Build Tools and add C++ CMake tools for Windows."
)

if defined onnx (
    if not "%problems%"=="0" goto :failed
    if defined check exit /b 0
    cmake -S "%checkout%engine" -B "%checkout%engine\build\onnx-cpu" -G Ninja -DCMAKE_BUILD_TYPE=Release ^
        -DSTRATA_BUILD_ONNX=ON -DSTRATA_NATIVE_EXPERTS=OFF -DSTRATA_BUILD_TESTS=OFF || goto :failed
    cmake --build "%checkout%engine\build\onnx-cpu" --target strata-onnx || goto :failed
    exit /b 0
)

rem The graphics card: an NVIDIA card wins over an AMD one, which may be the processor's own
set "backend=%STRATAQ_BACKEND%"
if not defined backend for /f "delims=" %%n in (
    'powershell -NoProfile -Command "(Get-CimInstance Win32_VideoController).Name"') do (
    echo %%n| findstr /i "NVIDIA" >nul && set "backend=cuda"
    if not defined backend echo %%n| findstr /i "AMD Radeon" >nul && set "backend=hip"
)
rem gpu_options: the compiler options of the card, which the picture reader's GPU build takes too
set "gpu_options="
set "cuda_arch=native"
if defined STRATAQ_CUDA_ARCH set "cuda_arch=%STRATAQ_CUDA_ARCH%"
set "portable=OFF"
if /i "%STRATAQ_PORTABLE%"=="ON" set "portable=ON"
if not defined backend (
    call :missing gpu "No NVIDIA or AMD graphics card was found. Strataq's engines need one of them."
) else if "%backend%"=="cuda" (
    where nvcc >nul 2>nul || if defined CUDA_PATH set "PATH=!CUDA_PATH!\bin;!PATH!"
    where nvcc >nul 2>nul || call :missing cuda "NVIDIA's CUDA Toolkit was not found. Install it from" ^
        "https://developer.nvidia.com/cuda-downloads."
    set "gpu_options=-DSTRATA_ENABLE_CUDA=ON -DSTRATA_ENABLE_HIP=OFF -DCMAKE_CUDA_ARCHITECTURES=%cuda_arch%"
) else (
    call :find_hip
)
rem Windows' own copies: GNU tar, which Git for Windows puts on the PATH, takes "C:" for the name of another computer
set "windows_curl=%SystemRoot%\System32\curl.exe"
set "windows_tar=%SystemRoot%\System32\tar.exe"
if not exist "%windows_curl%" call :missing download "Windows' curl, which downloads the picture reader's source," ^
    "was not found. Windows 10 and 11 come with it."
if not exist "%windows_tar%" call :missing download "Windows' tar, which unpacks the picture reader's source, was" ^
    "not found. Windows 10 and 11 come with it."
if not "%problems%"=="0" (
    echo.
    echo Install what is missing ^(Install-build-tools.cmd installs most of it^), then try again.
    goto :failed
)
if defined check (
    echo Everything needed to build is here.
    exit /b 0
)
set "build=%checkout%engine\build\%backend%-release"

set "what=%engines%"
rem (strataq-util, which describes the cards, tells Strataq's app the chip of an AMD card)
set "build_targets=--target%engines% strataq-util"
if "%tests%"=="ON" (
    set "what= the engines and their tests"
    set "build_targets="
)
if not "%engines%"=="" (
    echo Building%what% for %backend% in "%build%"
    del "%build%\strataq-commit.txt" 2>nul
    cmake -S "%checkout%engine" -B "%build%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_BUILD_DSV41=ON ^
        -DSTRATA_BUILD_TESTS=%tests% -DSTRATA_PORTABLE=%portable% %gpu_options% || goto :failed
    cmake --build "%build%" %build_targets% || goto :failed
    call :record_commit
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
set "reader="
if /i not "%STRATAQ_SKIP_VISION%"=="ON" (
    set "reader=the picture reader"
    call :build_readers || (
        set "reader="
        echo.
        echo The picture reader was not built, so models will run without pictures. The messages above say why.
    )
)
rem What was built, as a list with commas (the picture reader is copied beside the engines)
set "built="
if "%tests%"=="ON" (
    set "built=,%what%"
) else (
    for %%t in (%engines%) do (
        set "built=!built!, %%t"
    )
)
if defined reader set "built=!built!, %reader%"
echo.
echo Done in "%build%": !built:~2!. Strataq's Models tab finds them by itself.
if "%tests%"=="ON" echo Run the tests with: ctest --test-dir "%build%" --output-on-failure
if "%~1"=="" pause
exit /b 0

:failed
rem (an "exit /b 1" inside a parenthesized block does not reach a caller that started this file without "call")
if defined check exit /b 1
echo.
echo The build did not finish. The messages above say why.
rem (double-clicked: keep the window open)
if "%~1"=="" pause
exit /b 1

rem Records the commit the engines were built from, which the release manifest reports (package-engines.ts); nothing
rem when the engine sources have changes Git has not committed, or Git cannot say.
:record_commit
set "dirty="
for /f %%f in ('git -C "%checkout%." status --porcelain -- engine 2^>nul') do set "dirty=1"
if defined dirty exit /b 0
git -C "%checkout%." rev-parse HEAD >"%build%\strataq-commit.txt" 2>nul || del "%build%\strataq-commit.txt" 2>nul
exit /b 0

rem Reports a missing tool: %1 is its tag, %2 to %4 the parts of what to do about it.
:missing
echo Missing [%~1] %~2 %~3 %~4
set /a problems+=1
exit /b 0

rem Builds the picture reader (engine\tools\vision) into the engines' folder: llama.cpp's picture library, from its
rem source at the shared llama.cpp pin, for this PC's processor and, on an AMD card, the card too (an
rem NVIDIA build reads on the card or the processor). Fails if the download fails.
:build_readers
set /p commit=<"%checkout%engine\third_party\llama.cpp.commit" || exit /b 1
set "llama=%checkout%engine\third_party\llama.cpp"
rem The source is an unpacked archive, not a Git checkout, so its commit is kept in a file of its own
set "have="
if exist "%llama%\strataq-commit.txt" set /p have=<"%llama%\strataq-commit.txt"
if not "%have%"=="%commit%" (
    echo Getting llama.cpp %commit% for the picture reader
    if exist "%llama%" rmdir /s /q "%llama%"
    mkdir "%llama%" || exit /b 1
    "%windows_curl%" -fsSL -o "%llama%.tar.gz" "https://github.com/ggml-org/llama.cpp/archive/%commit%.tar.gz" ^
        || exit /b 1
    "%windows_tar%" -xzf "%llama%.tar.gz" -C "%llama%" --strip-components=1 || exit /b 1
    del "%llama%.tar.gz"
    >"%llama%\strataq-commit.txt" echo %commit%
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

rem Keep build folders per llama.cpp revision so Ninja never reuses objects from an older download.
rem Builds the reader with reader_options and copies %2.exe beside the engines.
rem It is built for the processors the engines are built for (STRATA_PORTABLE).
:build_reader
set "folder=%checkout%engine\build\%~1-%commit:~0,12%"
echo Building the picture reader %~2 in "%folder%"
cmake -S "%checkout%engine\tools\vision" -B "%folder%" -G Ninja -DCMAKE_BUILD_TYPE=Release ^
    -DSTRATA_PORTABLE=%portable% "-DLLAMA_DIR=%llama:\=/%" %reader_options% || exit /b 1
cmake --build "%folder%" --target strata-vision || exit /b 1
copy /y "%folder%\bin\%~2.exe" "%build%\" >nul || exit /b 1
exit /b 0

rem Finds the HIP SDK (ROCM_PATH, HIP_PATH, the checkout's .rocm-win or the rocm-sdk command), its compiler and the
rem card's chip, and adds the HIP options to gpu_options, or reports what is missing. Sets rocm to the SDK's folder
rem and arch to the chips.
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
    call :missing hip-arch "The AMD graphics chip could not be detected. Set STRATAQ_HIP_ARCH to its name, for" ^
        "example set STRATAQ_HIP_ARCH=gfx1100 for a Radeon RX 7900."
    exit /b 0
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
call :missing hip "AMD's HIP SDK was not found. Install it from" ^
    "https://www.amd.com/en/developer/resources/rocm-hub/hip-sdk.html or set ROCM_PATH to a ROCm folder."
exit /b 0
