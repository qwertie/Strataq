// src/models/qwen38/prefill/kernels_internal.cuh - shared device helpers for prefill kernels.cu and gdn_kernels.cu.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::prefill {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    return v;
}

__device__ __forceinline__ float sigm(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ uint16_t hf(float f) {
    return __half_as_ushort(__float2half_rn(f));
}

/// The nearest BF16 value's bits.
__device__ __forceinline__ uint16_t bf(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

inline void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "error: prefill %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

inline unsigned blocks_for(int64_t n, int t = 256) {
    return (unsigned) ((n + t - 1) / t);
}

}  // namespace
}  // namespace strata::prefill
