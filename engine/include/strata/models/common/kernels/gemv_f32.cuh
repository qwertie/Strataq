// include/strata/models/common/kernels/gemv_f32.cuh - matrix-vector products with F32 weights (a router's).  Each
// family's .cu launches the kernel, so it keeps the family's compile flags.
//
// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya,
// v1.1.17).  Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of
// this file and of src/models/deepseekv41/ds4_kernels.cu, where the kernel was.
#pragma once

#include "strata/common/kernels/s26_tsum.cuh"

#include <cuda_runtime.h>

namespace strata::models {

/// Loads four floats that are read once, past the caches.
__device__ __forceinline__ float4 k_nt_ld_f4(const float4* p) {
#if defined(__HIPCC__)
    using f32x4 = float __attribute__((ext_vector_type(4)));
    const f32x4 v = __builtin_nontemporal_load(reinterpret_cast<const f32x4*>(p));
    return make_float4(v[0], v[1], v[2], v[3]);
#else
    return __ldcs(p);
#endif
}

/// y[t ldy + r] = sum_k W[r][k] x[t][k] (W [n][k], k a multiple of 128): a warp a row, the same summing order for any
/// number of vectors.  Launch it with ceil(n / 8) x vectors blocks of 256 threads.
static __global__ void __launch_bounds__(256) gemv_f32_kernel(const float* __restrict__ W, const float* __restrict__ x,
                                                              int n, int k, float* __restrict__ y, int ldy) {
    const int row = blockIdx.x * (8) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, t = blockIdx.y;
    if (row >= n) return;
    const float4* w = (const float4*) (W + (size_t) row * k);
    const float4* xv = (const float4*) (x + (size_t) t * k);
    const auto add = [&](float acc, float4 a, float4 b) {
        return fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, fmaf(a.x, b.x, acc))));
    };
    constexpr int kAhead = 8;   // (W's loads kept in flight: a decode step's few rows leave the bus idle otherwise)
    float acc = 0.0f;
    int c = lane;
    for (; c + 32 * (kAhead - 1) < k / 4; c += 32 * kAhead) {
        float4 a[kAhead];
#pragma unroll
        for (int u = 0; u < kAhead; ++u) a[u] = k_nt_ld_f4(w + c + 32 * u);
#pragma unroll
        for (int u = 0; u < kAhead; ++u) acc = add(acc, a[u], xv[c + 32 * u]);
    }
    for (; c < k / 4; c += 32)
        acc = add(acc, k_nt_ld_f4(w + c), xv[c]);
    acc = strata::kernels::s26ts::tplain<16>(acc);
    if (lane == 0) y[(size_t) t * ldy + row] = acc;
}

}  // namespace strata::models
