#!/bin/sh
# Builds Strataq's engine programs and its picture reader for this PC's graphics card into engine/build/cuda-release
# (NVIDIA) or engine/build/hip-release (AMD), where the app finds them. "./Build-engine.sh strata-qwen4" builds one
# engine (strata-qwen4, strata-ds41 or strata-q36) and the picture reader; "./Build-engine.sh strata-vision" builds only
# the picture reader; without a name it builds all three engines and the reader. Engines come with strataq-util, which
# reads the GPUs for the app's Monitor tab. strata-q38 is the old name of strata-qwen4.
# The Models tab runs it in a new window when a model's engine is missing. It needs CMake, a C++
# compiler, NVIDIA's CUDA Toolkit or AMD's ROCm, and curl and tar for the picture reader's llama.cpp source.
# STRATAQ_HIP_ARCH (e.g. gfx1100) sets the AMD chip when it cannot be detected. "--tests" builds everything, the test
# programs included, for ctest (docs/DEVELOPING.md, "GPU tests"). "--check" builds nothing: it prints a
# "Missing [tool] ..." line for each tool that is not there (tool: cmake, compiler, gpu, cuda, hip, hip-arch or
# download), which the Models tab reads. For release packages (ci/installer-packaging/README.md), built on PCs without
# the card:
# STRATAQ_BACKEND (cuda or hip) sets the kind of card, STRATAQ_CUDA_ARCH the NVIDIA architectures (CMake's list;
# default: this PC's card), STRATAQ_PORTABLE=ON builds for any x86-64 processor with AVX2, and STRATAQ_SKIP_VISION=ON
# skips building the picture reader (used by CI when restoring a cached reader).
# "./Build-engine.sh strata-onnx" builds only the optional CPU text engine (docs/ONNX.md).
set -e
portable=OFF
[ "$STRATAQ_PORTABLE" != ON ] || portable=ON
checkout=$(cd "$(dirname "$0")" && pwd)
tests=OFF
check=
targets=
onnx=
for a in "$@"; do
    if [ "$a" = --tests ]; then
        tests=ON
    elif [ "$a" = --check ]; then
        check=1
    elif [ "$a" = strata-onnx ]; then
        onnx=1
    elif [ "$a" = strata-q38 ]; then
        targets="$targets strata-qwen4"
    else
        targets="$targets $a"
    fi
done

fail() {
    printf '%s\n' "$@"
    [ -z "$check" ] || exit 1
    printf '\n%s\n' "The build did not finish. The messages above say why."
    exit 1
}

# Reports a missing tool: $1 is its tag, $2 what to do about it.
problems=0
missing() {
    echo "Missing [$1] $2"
    problems=$((problems + 1))
}
# The start of the command that installs packages on this Linux, for the messages
if command -v apt-get >/dev/null; then
    install="sudo apt install"
    build_packages="cmake ninja-build g++"
elif command -v dnf >/dev/null; then
    install="sudo dnf install"
    build_packages="cmake ninja-build gcc-c++"
elif command -v pacman >/dev/null; then
    install="sudo pacman -S"
    build_packages="cmake ninja gcc"
else
    install="your package manager:"
    build_packages="CMake, Ninja and a C++ compiler"
fi

if [ -n "$onnx" ]; then
    [ -z "$targets" ] || fail "Build strata-onnx separately."
else
    targets=${targets:-strata-qwen4 strata-ds41 strata-q36}
fi
# GPU builds include the picture reader.
engines=
for t in $targets; do
    case $t in
    strata-qwen4|strata-ds41|strata-q36) engines="$engines $t" ;;
    strata-vision) ;;
    *) fail "There is nothing called \"$t\" to build. The engines are strata-qwen4, strata-ds41 and strata-q36, and" \
        "the picture reader is strata-vision." ;;
    esac
done
# The tools: each one that is missing is reported, so that one try lists everything to install
command -v cmake >/dev/null || missing cmake "CMake was not found. Install it with $install $build_packages"
command -v c++ >/dev/null || missing compiler "No C++ compiler was found. Install one with $install $build_packages"
generator=
if command -v ninja >/dev/null; then
    generator="-G Ninja"
elif ! command -v make >/dev/null; then
    missing cmake "Ninja or Make is needed. Install it with $install $build_packages"
fi
if [ -n "$onnx" ]; then
    [ "$problems" = 0 ] || fail "Install the missing tools and try again."
    [ -z "$check" ] || exit 0
    build="$checkout/engine/build/onnx-cpu"
    # shellcheck disable=SC2086 # the generator is two words
    cmake -S "$checkout/engine" -B "$build" $generator -DCMAKE_BUILD_TYPE=Release \
        -DSTRATA_BUILD_ONNX=ON -DSTRATA_NATIVE_EXPERTS=OFF -DSTRATA_BUILD_TESTS=OFF
    cmake --build "$build" --target strata-onnx
    exit 0
fi
command -v curl >/dev/null && command -v tar >/dev/null || missing download \
    "curl or tar, which download the picture reader's source, was not found. Install them with $install curl tar"

# The graphics card: an NVIDIA card wins over an AMD one, which may be the processor's own
backend=$STRATAQ_BACKEND
if [ -n "$backend" ]; then
    :
elif command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then
    backend=cuda
elif command -v rocminfo >/dev/null || lspci 2>/dev/null | grep -Eiq '(VGA|Display|3D).*(AMD|ATI)'; then
    backend=hip
else
    missing gpu "No NVIDIA or AMD graphics card was found. Strataq's engines need one of them."
fi
# The positional parameters hold the card's compiler options, which the picture reader's GPU build takes too
set --
if [ "$backend" = cuda ]; then
    if ! command -v nvcc >/dev/null && [ -x /usr/local/cuda/bin/nvcc ]; then
        PATH="/usr/local/cuda/bin:$PATH"
    fi
    command -v nvcc >/dev/null || missing cuda \
        "NVIDIA's CUDA Toolkit was not found. Install it from https://developer.nvidia.com/cuda-downloads."
    set -- "$@" -DSTRATA_ENABLE_CUDA=ON -DSTRATA_ENABLE_HIP=OFF \
        "-DCMAKE_CUDA_ARCHITECTURES=${STRATAQ_CUDA_ARCH:-native}"
elif [ "$backend" = hip ]; then
    rocm=${ROCM_PATH:-/opt/rocm}
    # The compiler's folder: AMD's wheels (ci/installer-packaging/get-rocm-sdk.ts) keep it under lib
    llvm=$rocm/llvm/bin
    [ -x "$llvm/clang++" ] || llvm=$rocm/lib/llvm/bin
    # The chips of the AMD cards, each once (amdgpu-arch lists one line per card), separated by ";"
    arch=${STRATAQ_HIP_ARCH:-$( ("$llvm/amdgpu-arch" 2>/dev/null || rocminfo 2>/dev/null) \
        | grep -o 'gfx[0-9a-f]*' | grep -v '^gfx000$' | sort -u | paste -sd ';' -)}
    if [ ! -x "$llvm/clang++" ]; then
        missing hip "ROCm was not found in $rocm. Install it (https://rocm.docs.amd.com/projects/install-on-linux/)\
 or set ROCM_PATH to its folder."
    elif [ -z "$arch" ]; then
        missing hip-arch "The AMD graphics chip could not be detected. Set STRATAQ_HIP_ARCH to its name, for\
 example \"STRATAQ_HIP_ARCH=gfx1100 $0\" for a Radeon RX 7900."
    fi
    # The compiler needs the SDK's folder and its device library too, which AMD's wheels keep under lib/llvm
    hip_flags="--rocm-path=$rocm"
    bitcode=$rocm/lib/llvm/amdgcn/bitcode
    [ ! -d "$bitcode" ] || hip_flags="$hip_flags --rocm-device-lib-path=$bitcode"
    # CMake is told the SDK's folder: it would otherwise ask the first hipconfig on PATH, which may be another SDK's
    set -- "$@" -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF "-DCMAKE_HIP_ARCHITECTURES=$arch" \
        "-DCMAKE_PREFIX_PATH=$rocm" "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$rocm" "-DCMAKE_HIP_COMPILER=$llvm/clang++" \
        "-DCMAKE_HIP_FLAGS=$hip_flags"
    export ROCM_PATH="$rocm" PATH="$rocm/bin:$PATH"
fi
[ "$problems" = 0 ] || fail "" "Install what is missing, then try again."
if [ -n "$check" ]; then
    echo "Everything needed to build is here."
    exit 0
fi
build="$checkout/engine/build/$backend-release"

what=$engines
[ "$tests" = OFF ] || what=" the engines and their tests"
if [ -n "$engines" ]; then
    echo "Building$what for $backend in $build"
    rm -f "$build/strataq-commit.txt"
    # shellcheck disable=SC2086 # the generator is two words; one target per word
    cmake -S "$checkout/engine" -B "$build" $generator -DCMAKE_BUILD_TYPE=Release -DSTRATA_BUILD_DSV41=ON \
        "-DSTRATA_BUILD_TESTS=$tests" "-DSTRATA_PORTABLE=$portable" "$@" || fail
    if [ "$tests" = ON ]; then
        cmake --build "$build" --parallel || fail
    else
        # (strataq-util, which describes the cards, tells Strataq's app the chip of an AMD card)
        # shellcheck disable=SC2086
        cmake --build "$build" --parallel --target $engines strataq-util || fail
    fi
    # Records the commit the engines were built from, which the release manifest reports (package-engines.ts);
    # nothing when the engine sources have changes Git has not committed, or Git cannot say
    if [ -z "$(git -C "$checkout" status --porcelain -- engine 2>/dev/null)" ]; then
        git -C "$checkout" rev-parse HEAD >"$build/strataq-commit.txt" 2>/dev/null || rm -f "$build/strataq-commit.txt"
    fi
fi
mkdir -p "$build"
if [ "$backend" = hip ]; then
    # The engine looks for the prompt's matrix tuning tables of its card in the tuning folder beside it
    mkdir -p "$build/tuning"
    cp "$checkout"/engine/tools/hip/*.txt "$build/tuning/"
fi
# Builds one picture reader (engine/tools/vision) with the options after $2 and copies it, as $2,
# beside the engines. It is built for the processors the engines are built for (STRATA_PORTABLE).
build_reader() {
    # Keep build folders per llama.cpp revision so Ninja never reuses objects from an older download.
    folder="$checkout/engine/build/$1-$(printf '%.12s' "$commit")"
    program=$2
    shift 2
    echo "Building the picture reader $program in $folder"
    # shellcheck disable=SC2086 # the generator is two words
    cmake -S "$checkout/engine/tools/vision" -B "$folder" $generator -DCMAKE_BUILD_TYPE=Release \
        "-DSTRATA_PORTABLE=$portable" \
        "-DLLAMA_DIR=$llama" "$@" && cmake --build "$folder" --parallel --target strata-vision \
        && cp "$folder/bin/$program" "$build/"
}

# Builds the picture readers from llama.cpp's source at the shared pin,
# for this PC's processor and, on an AMD card, the card too (an NVIDIA build reads on the card or the processor)
build_readers() {
    commit=$(cat "$checkout/engine/third_party/llama.cpp.commit") || return 1
    [ -n "$commit" ] || return 1
    llama="$checkout/engine/third_party/llama.cpp"
    # The source is an unpacked archive, not a Git checkout, so its commit is kept in a file of its own
    if [ "$(cat "$llama/strataq-commit.txt" 2>/dev/null)" != "$commit" ]; then
        echo "Getting llama.cpp $commit for the picture reader"
        rm -rf "$llama" && mkdir -p "$llama" \
            && curl -fsSL -o "$llama.tar.gz" "https://github.com/ggml-org/llama.cpp/archive/$commit.tar.gz" \
            && tar -xzf "$llama.tar.gz" -C "$llama" --strip-components=1 && rm "$llama.tar.gz" \
            && echo "$commit" >"$llama/strataq-commit.txt" || return 1
    fi
    if [ "$backend" = cuda ]; then
        build_reader vision-cuda strata-vision -DSTRATA_VISION_CUDA=ON "$@"
    else
        build_reader vision-cpu strata-vision \
            && build_reader vision-hip strata-vision-hip -DSTRATA_VISION_HIP=ON "-DSTRATA_VISION_HIP_ARCHS=$arch" "$@"
    fi
}

reader=
if [ "$STRATAQ_SKIP_VISION" != ON ]; then
    reader="the picture reader"
    if ! build_readers "$@"; then
        reader=
        printf '\n%s\n' "The picture reader was not built, so models will run without pictures. The messages above say why."
    fi
fi
# What was built, as a list with commas (the picture reader is copied beside the engines)
built=
if [ "$tests" = ON ]; then
    built=",$what"
else
    for t in $engines; do
        built="$built, $t"
    done
fi
[ -z "$reader" ] || built="$built, $reader"
echo
echo "Done in $build: ${built#, }. Strataq's Models tab finds them by itself."
[ "$tests" = OFF ] || echo "Run the tests with: ctest --test-dir \"$build\" --output-on-failure"
