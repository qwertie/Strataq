// include/strata/common/kernels/dp4a.hpp - portable wrappers for __dp4a and doorbell spin backoff.
#pragma once

#include <cstdint>
#if defined(STRATA_HIP_GFX906)
#include <cuda_runtime.h>   // gfx906: the compat layer (__forceinline__, __nanosleep, __dp4a)
#endif

#define STRATA_DP4A(a, b, c) __dp4a((a), (b), (c))

/// Yield the thread while a doorbell flag is being polled.
__device__ __forceinline__ void strata_spin_pause() {
    __nanosleep(100);
}
