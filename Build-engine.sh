#!/bin/sh
# Builds Strataq's engine programs for this PC's graphics card into engine/build/cuda-release (NVIDIA) or
# engine/build/hip-release (AMD), where the app finds them. "./Build-engine.sh strata-q38" builds one engine
# (strata-q38, strata-ds41 or strata-q36); without a name it builds all three. The Models tab runs it in a new window
# when a model's engine is missing. It needs CMake and a C++ compiler, and NVIDIA's CUDA Toolkit or AMD's ROCm.
# STRATAQ_HIP_ARCH (e.g. gfx1100) sets the AMD chip when it cannot be detected. "--tests" builds everything, the test
# programs included, for ctest (docs/DEVELOPING.md, "GPU tests").
set -e
checkout=$(cd "$(dirname "$0")" && pwd)
tests=OFF
targets=
for a in "$@"; do
    if [ "$a" = --tests ]; then
        tests=ON
    else
        targets="$targets $a"
    fi
done
targets=${targets:-strata-q38 strata-ds41 strata-q36}

fail() {
    printf '%s\n' "$@" "" "The build did not finish. The messages above say why."
    exit 1
}

for t in $targets; do
    case $t in
    strata-q38|strata-ds41|strata-q36) ;;
    *) fail "There is no engine called \"$t\". The engines are strata-q38, strata-ds41 and strata-q36." ;;
    esac
done
command -v cmake >/dev/null || fail "CMake was not found. Install it with your package manager, for example:" \
    "sudo apt install cmake ninja-build g++"

# The graphics card: an NVIDIA card wins over an AMD one, which may be the processor's own
if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then
    backend=cuda
elif command -v rocminfo >/dev/null || lspci 2>/dev/null | grep -Eiq '(VGA|Display|3D).*(AMD|ATI)'; then
    backend=hip
else
    fail "No NVIDIA or AMD graphics card was found. Strataq's engines need one of them."
fi
build="$checkout/engine/build/$backend-release"
set -- -DCMAKE_BUILD_TYPE=Release -DSTRATA_BUILD_DSV41=ON "-DSTRATA_BUILD_TESTS=$tests"
if command -v ninja >/dev/null; then
    set -- "$@" -G Ninja
fi
if [ "$backend" = cuda ]; then
    if ! command -v nvcc >/dev/null && [ -x /usr/local/cuda/bin/nvcc ]; then
        PATH="/usr/local/cuda/bin:$PATH"
    fi
    command -v nvcc >/dev/null || fail "NVIDIA's CUDA Toolkit was not found. Install it from" \
        "https://developer.nvidia.com/cuda-downloads, then try again."
    set -- "$@" -DSTRATA_ENABLE_CUDA=ON -DSTRATA_ENABLE_HIP=OFF -DCMAKE_CUDA_ARCHITECTURES=native
else
    rocm=${ROCM_PATH:-/opt/rocm}
    [ -x "$rocm/llvm/bin/clang++" ] || fail "ROCm was not found in $rocm. Install it" \
        "(https://rocm.docs.amd.com/projects/install-on-linux/) or set ROCM_PATH to its folder, then try again."
    # The chips of the AMD cards, each once (amdgpu-arch lists one line per card), separated by ";"
    arch=${STRATAQ_HIP_ARCH:-$( ("$rocm/llvm/bin/amdgpu-arch" 2>/dev/null || rocminfo 2>/dev/null) \
        | grep -o 'gfx[0-9a-f]*' | grep -v '^gfx000$' | sort -u | paste -sd ';' -)}
    [ -n "$arch" ] || fail "The AMD graphics chip could not be detected. Set STRATAQ_HIP_ARCH to its name, for" \
        "example \"STRATAQ_HIP_ARCH=gfx1100 $0\" for a Radeon RX 7900."
    # CMake is told the SDK's folder: it would otherwise ask the first hipconfig on PATH, which may be another SDK's
    set -- "$@" -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF "-DCMAKE_HIP_ARCHITECTURES=$arch" \
        "-DCMAKE_PREFIX_PATH=$rocm" "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$rocm" "-DCMAKE_HIP_COMPILER=$rocm/llvm/bin/clang++"
    export ROCM_PATH="$rocm" PATH="$rocm/bin:$PATH"
fi

what=$targets
[ "$tests" = OFF ] || what="the engines and their tests"
echo "Building $what for $backend in $build"
cmake -S "$checkout/engine" -B "$build" "$@" || fail
if [ "$tests" = ON ]; then
    cmake --build "$build" --parallel || fail
else
    # shellcheck disable=SC2086 # one target per word
    cmake --build "$build" --parallel --target $targets || fail
fi
if [ "$backend" = hip ]; then
    # The engine looks for the prompt's matrix tuning tables of its card in the tuning folder beside it
    mkdir -p "$build/tuning"
    cp "$checkout"/engine/tools/hip/*.txt "$build/tuning/"
fi
echo
echo "Done: $what in $build. Strataq's Models tab finds them by itself."
[ "$tests" = OFF ] || echo "Run the tests with: ctest --test-dir \"$build\" --output-on-failure"
