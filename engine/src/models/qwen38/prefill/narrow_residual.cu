// src/models/qwen38/prefill/narrow_residual.cu - the hyper-connection write and read of a prompt chunk whose residual
// rows are BF16 (prefill/kernels.hpp, "narrow residual"): half the bytes of the FP32 rows, which are what limits these
// kernels.
//
// write_read_kernel is adapted from Basalt-Ampere's hc_read_kernel (MIT, third_party/basalt-ampere/NOTICE.md), whose
// form is ninfer's combine_norm_encode (Apache-2.0, third_party/ninfer/NOTICE.md). Changed: the output that is written
// stays FP32, and Strataq's shapes.
#include "strata/core/geometry.hpp"
#include "strata/models/qwen38/prefill/kernels.hpp"
#include "kernels_internal.cuh"

namespace strata::prefill {
namespace {

__device__ __forceinline__ float widen(uint32_t bits) { return __uint_as_float(bits << 16); }
/// Eight adjacent BF16 values, read or written at once (16-byte aligned).
__device__ __forceinline__ void read_eight(const uint16_t* from, float (&v)[8]) {
    const uint4 u = *reinterpret_cast<const uint4*>(from);
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = widen(w[e / 2] >> (e % 2 * 16));
}
__device__ __forceinline__ void write_eight(uint16_t* to, const float (&v)[8]) {
    uint32_t w[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) w[e] = (uint32_t) bf(v[2 * e]) | (uint32_t) bf(v[2 * e + 1]) << 16;
    *reinterpret_cast<uint4*>(to) = make_uint4(w[0], w[1], w[2], w[3]);
}
__device__ __forceinline__ void read_eight(const float* from, float (&v)[8]) {
    const float4 a = *reinterpret_cast<const float4*>(from), b = *reinterpret_cast<const float4*>(from + 4);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

/// Block a token: 256 threads a stream, 8 adjacent values a thread at a time.
template <class Shape, bool WRITE>
__global__ void __launch_bounds__(256 * Shape::g.hc)
write_read_kernel(uint16_t* __restrict__ rows, const float* __restrict__ bo, float* inj,
                  const float* __restrict__ w_norm, const uint16_t* __restrict__ w_inj, float eps,
                  float* __restrict__ rs, uint16_t* __restrict__ xn16) {
    constexpr int N = Shape::g.n_embd, HC = Shape::g.hc, D = N * HC, EIGHTS = N / 8, PASSES = (EIGHTS + 255) / 256;
    static_assert(N % 8 == 0 && HC * 8 <= 32);
    __shared__ float sums[HC + 1][32];   // by warp: the squares, then the products with each inject row
    const int64_t t = blockIdx.x;
    const int stream = threadIdx.x >> 8, thread = threadIdx.x & 255, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int64_t at = t * D + stream * N;
    const float scale = WRITE ? 2.0f * sigm(inj[t * HC + stream] / (float) HC) : 0.0f;
    float v[PASSES][8], square = 0.0f;
#pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int i = (thread + p * 256) * 8;
        if (i >= N) continue;
        read_eight(rows + at + i, v[p]);
        if (WRITE) {
            float add[8];
            read_eight(bo + t * N + i, add);
#pragma unroll
            for (int e = 0; e < 8; ++e) v[p][e] = widen(bf(fmaf(add[e], scale, v[p][e])));
            write_eight(rows + at + i, v[p]);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) square = fmaf(v[p][e], v[p][e], square);
    }
    square = warp_sum(square);
    if (lane == 0) sums[HC][warp] = square;
    __syncthreads();
    const float norm = rsqrtf(warp_sum(lane < 8 ? sums[HC][stream * 8 + lane] : 0.0f) / (float) N + eps);
    if (thread == 0) rs[t * HC + stream] = norm;
    float product[HC] = {};
#pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int i = (thread + p * 256) * 8;
        if (i >= N) continue;
        float w[8];
        read_eight(w_norm + stream * N + i, w);
#pragma unroll
        for (int e = 0; e < 8; ++e) v[p][e] = v[p][e] * norm * w[e];
#pragma unroll
        for (int j = 0; j < HC; ++j) {
            read_eight(w_inj + j * D + stream * N + i, w);
#pragma unroll
            for (int e = 0; e < 8; ++e) product[j] = fmaf(v[p][e], w[e], product[j]);
        }
        write_eight(xn16 + at + i, v[p]);
    }
#pragma unroll
    for (int j = 0; j < HC; ++j) {
        const float sum = warp_sum(product[j]);
        if (lane == 0) sums[j][warp] = sum;
    }
    __syncthreads();   // (and every thread has read this half's inj)
    if (warp < HC) {
        const float sum = warp_sum(lane < HC * 8 ? sums[warp][lane] : 0.0f);
        if (lane == 0) inj[t * HC + warp] = sum;
    }
}

template <class Shape>
__global__ void narrow_kernel(const float* __restrict__ R, uint16_t* __restrict__ rows, int64_t eights) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= eights) return;
    float v[8];
    read_eight(R + i * 8, v);
    write_eight(rows + i * 8, v);
}

template <class Shape>
__global__ void write_wide_kernel(const uint16_t* __restrict__ rows, const float* __restrict__ bo,
                                  const float* __restrict__ inj, float* __restrict__ R, int64_t eights) {
    constexpr int N = Shape::g.n_embd, HC = Shape::g.hc, D = N * HC;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= eights) return;
    const int64_t t = i * 8 / D, stream = i * 8 % D / N, col = i * 8 % N;
    const float scale = 2.0f * sigm(inj[t * HC + stream] / (float) HC);
    float v[8], add[8];
    read_eight(rows + i * 8, v);
    read_eight(bo + t * N + col, add);
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = fmaf(add[e], scale, v[e]);
    reinterpret_cast<float4*>(R)[2 * i] = make_float4(v[0], v[1], v[2], v[3]);
    reinterpret_cast<float4*>(R)[2 * i + 1] = make_float4(v[4], v[5], v[6], v[7]);
}

}  // namespace

void gr_narrow(const float* R, uint16_t* rows, int64_t T, void* stream) {
    core::with_kernel_shape([&]<class Shape>() {
        const int64_t eights = T * Shape::g.n_embd * Shape::g.hc / 8;
        narrow_kernel<Shape><<<blocks_for(eights), 256, 0, (cudaStream_t) stream>>>(R, rows, eights);
        check("gr_narrow");
    });
}

void gr_write_read_narrow(uint16_t* rows, const float* bo, float* inj, const float* w_norm, const uint16_t* w_inj,
                          float eps, float* rs, uint16_t* xn16, int64_t T, void* stream) {
    core::with_kernel_shape([&]<class Shape, int THREADS = 256 * Shape::g.hc>() {
        if (bo != nullptr)
            write_read_kernel<Shape, true><<<(unsigned) T, THREADS, 0, (cudaStream_t) stream>>>(rows, bo, inj, w_norm, w_inj,
                                                                                                eps, rs, xn16);
        else
            write_read_kernel<Shape, false><<<(unsigned) T, THREADS, 0, (cudaStream_t) stream>>>(rows, bo, inj, w_norm, w_inj,
                                                                                                 eps, rs, xn16);
        check("gr_write_read_narrow");
    });
}

void gr_write_wide(const uint16_t* rows, const float* bo, const float* inj, float* R, int64_t T, void* stream) {
    core::with_kernel_shape([&]<class Shape>() {
        const int64_t eights = T * Shape::g.n_embd * Shape::g.hc / 8;
        write_wide_kernel<Shape><<<blocks_for(eights), 256, 0, (cudaStream_t) stream>>>(rows, bo, inj, R, eights);
        check("gr_write_wide");
    });
}

}  // namespace strata::prefill
