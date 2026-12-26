// include/strata/common/kernels/launch_check.hpp - how the kernels' launchers stop on a caller's or a GPU error.
#pragma once

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace strata::kernels {

inline void check_arguments(bool ok, const char* launcher) {
    if (ok)
        return;
    std::fprintf(stderr, "error: %s: invalid arguments\n", launcher);
    std::exit(1);
}

inline void check_launch(const char* launcher) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess)
        return;
    std::fprintf(stderr, "error: %s: %s\n", launcher, cudaGetErrorString(e));
    std::exit(1);
}

}  // namespace strata::kernels
