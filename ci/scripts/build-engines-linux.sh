#!/bin/sh
# Builds Strataq's Linux release engines or picture readers in CI with ccache.
# Usage:
#   sh ci/scripts/build-engines-linux.sh engines <cuda|hip>
#   sh ci/scripts/build-engines-linux.sh vision <cuda|hip>
set -e

phase=${1:?Usage: build-engines-linux.sh <engines|vision> <cuda|hip>}
backend=${2:?Usage: build-engines-linux.sh <engines|vision> <cuda|hip>}
build="engine/build/$backend-release"

export STRATAQ_BACKEND="$backend"
export STRATAQ_PORTABLE=ON
export CMAKE_C_COMPILER_LAUNCHER=ccache
export CMAKE_CXX_COMPILER_LAUNCHER=ccache
export CMAKE_CUDA_COMPILER_LAUNCHER=ccache
export CMAKE_HIP_COMPILER_LAUNCHER=ccache

vision_bins="strata-vision"
if [ "$backend" = hip ]; then
    vision_bins="strata-vision strata-vision-hip"
fi

if [ "$phase" = engines ]; then
    STRATAQ_SKIP_VISION=ON STRATAQ_CUDA_ARCH="$CUDA_ARCHS" STRATAQ_HIP_ARCH="$HIP_ARCHS" \
        ./Build-engine.sh strata-qwen4 strata-ds41 strata-nemochonk strata-glimmer
elif [ "$phase" = vision ]; then
    mkdir -p "$build"
    if [ "${VISION_CACHE_HIT:-false}" = true ]; then
        echo "Restoring cached picture reader into $build"
        for bin in $vision_bins; do
            if [ ! -f ".vision-cache/$bin" ]; then
                echo "Missing cached binary: .vision-cache/$bin" >&2
                exit 1
            fi
            cp -f ".vision-cache/$bin" "$build/$bin"
            chmod +x "$build/$bin"
        done
    else
        STRATAQ_CUDA_ARCH="$CUDA_ARCHS" STRATAQ_HIP_ARCH="$HIP_ARCHS" ./Build-engine.sh strata-vision
        rm -rf .vision-cache
        mkdir -p .vision-cache
        for bin in $vision_bins; do
            if [ ! -f "$build/$bin" ]; then
                echo "Picture reader build did not produce $build/$bin" >&2
                exit 1
            fi
            cp -f "$build/$bin" ".vision-cache/$bin"
        done
    fi
else
    echo "Unknown phase: $phase (expected engines or vision)" >&2
    exit 1
fi
