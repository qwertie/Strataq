// include/strata/models/common/kernels/index_search.cuh - the kernels that find the cached positions a token attends
// to: an indexer's score of every position's key, and the positions with the highest scores.  Each family's .cu
// launches them, so they keep the family's compile flags.
//
// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya,
// v1.1.17).  Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of
// this file and of src/models/deepseekv41/ds4_kernels.cu, where the kernels were.
#pragma once

#include "strata/models/common/kernels/index_search.hpp"
#include "strata/models/common/kv_rows.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace strata::models {

/// Gets the positions `n` that query t searches and the number `k` it keeps.
__device__ __forceinline__ void rows_at(const QuerySizes& r, int t, int& n, int& k) {
    if (r.gen == 0) {
        n = r.n[t];
        k = r.k[t];
        return;
    }
    const long long p0 = r.p0_ptr != nullptr ? (long long) (*r.p0_ptr) : r.p0;
    const int nn = (int) ((p0 + t + 1) / r.R);
    const int cb = min(r.ccap, (nn + r.blk - 1) / r.blk);
    switch (r.gen) {
    case 1: n = nn, k = min(r.kcap, nn); break;
    case 2: n = nn, k = cb; break;
    case 3: n = cb * r.blk, k = min(r.kcap, nn); break;
    default: n = (nn + r.blk - 1) / r.blk, k = r.kcap; break;
    }
}

/// Keys stored as BF16 rows, for index_score_kernel.
struct Bf16Keys {
    /// Gets values c .. c + 7 of the key at `row` (c a multiple of 8).
    __device__ __forceinline__ static void read(const uint8_t* row, int c, float (&v)[8]) {
        const uint4 raw = *(const uint4*) (row + c * 2);
        const uint16_t* b = (const uint16_t*) &raw;
#pragma unroll
        for (int x = 0; x < 8; ++x) v[x] = __uint_as_float((uint32_t) b[x] << 16);
    }
};

/// The same for keys stored as FP16 rows.
struct Fp16Keys {
    __device__ __forceinline__ static void read(const uint8_t* row, int c, float (&v)[8]) {
        const uint4 raw = *(const uint4*) (row + c * 2);
        const uint16_t* b = (const uint16_t*) &raw;
#pragma unroll
        for (int x = 0; x < 8; ++x) v[x] = __half2float(__ushort_as_half(b[x]));
    }
};

/// The indexer's scores, row t: out[t][i] = sum_h relu(q[t][h] . key(p)) w[t][h] for i < n (the widest query's), p = i,
/// or with candidates p = cand[t][i / blk] * blk + i % blk for i < lim.k[t] * blk; -infinity where p >= lim.n[t] (or
/// past the query's candidates).  q rows heads * HD apart (heads <= 32), w rows w_stride, cand rows cand_stride, out
/// rows out_stride.  Launch it with ceil(n / 256) x queries blocks of 256 threads (a thread a position) and
/// heads * (HD + 1) floats of shared memory.
template <int HD, class Keys>
__global__ void __launch_bounds__(256) index_score_kernel(const float* __restrict__ q, const float* __restrict__ w,
                                                          int w_stride, const KvRows keys, int heads, int n,
                                                          const int* __restrict__ cand, int cand_stride, int blk,
                                                          QuerySizes lim, float* __restrict__ out,
                                                          long long out_stride) {
    extern __shared__ float qs[];   // heads * HD, then heads weights
    const int t = blockIdx.y;
    for (int i = threadIdx.x; i < heads * HD; i += blockDim.x) qs[i] = q[(size_t) t * heads * HD + i];
    for (int i = threadIdx.x; i < heads; i += blockDim.x) qs[heads * HD + i] = w[(size_t) t * w_stride + i];
    __syncthreads();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float* o = out + (long long) t * out_stride;
    int ln, lk;
    rows_at(lim, t, ln, lk);
    int p = i;
    if (cand != nullptr) {
        if (i >= lk * blk) {
            o[i] = -INFINITY;
            return;
        }
        p = cand[(size_t) t * cand_stride + i / blk] * blk + i % blk;
    }
    if (p >= ln) {
        o[i] = -INFINITY;
        return;
    }
    const uint8_t* kr = keys.row(p);
    float acc[32];
#pragma unroll
    for (int h = 0; h < 32; ++h) acc[h] = 0.0f;
#pragma unroll 2
    for (int c = 0; c < HD; c += 8) {
        float kv[8];
        Keys::read(kr, c, kv);
#pragma unroll
        for (int h = 0; h < 32; ++h) {
            if (h >= heads) break;
            const float* qh = qs + h * HD + c;
#pragma unroll
            for (int x = 0; x < 8; ++x) acc[h] += qh[x] * kv[x];
        }
    }
    float s = 0.0f;
#pragma unroll
    for (int h = 0; h < 32; ++h) {
        if (h >= heads) break;
        s += fmaxf(acc[h], 0.0f) * qs[heads * HD + h];
    }
    o[i] = s;
}

/// Gets an integer that orders as `f` does.
__device__ __forceinline__ uint32_t ord_key(float f) {
    const uint32_t b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

/// The top r.k[t] of vals[t][0, r.n[t]) (row t at vals + t * stride): their positions (with candidates
/// cand[t][i / blk] * blk + i % blk) into out[t][0, k), ascending, but those of the k-th largest value last.
/// r.k[t] >= r.n[t] takes them all.  Launch it with a block of 1024 threads a row: the k-th largest key by four 8-bit
/// radix passes, then everything above it and enough of its ties.
static __global__ void __launch_bounds__(1024) topk_kernel(const float* __restrict__ vals, long long stride,
                                                           QuerySizes r, const int* __restrict__ cand, int cand_stride,
                                                           int blk, int* __restrict__ out, int out_stride) {
    __shared__ unsigned hist[256];
    __shared__ uint32_t prefix_s, mask_s;
    __shared__ int remaining_s;
    __shared__ int cnt_gt, cnt_eq;
    const int t = blockIdx.x;
    int n, k;
    rows_at(r, t, n, k);
    vals += (long long) t * stride;
    out += (size_t) t * out_stride;
    const int* cd = cand != nullptr ? cand + (size_t) t * cand_stride : nullptr;
    if (n <= 0) return;
    if (k >= n) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = cd != nullptr ? cd[i / blk] * blk + i % blk : i;
        return;
    }
    if (threadIdx.x == 0) {
        prefix_s = 0u;
        mask_s = 0u;
        remaining_s = k;
        cnt_gt = 0;
        cnt_eq = 0;
    }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0u;
        __syncthreads();
        const uint32_t prefix = prefix_s, mask = mask_s;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const uint32_t u = ord_key(vals[i]);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 0xffu], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            const int rem = remaining_s;
            int cum = 0;
            for (int d = 255; d >= 0; --d) {
                const int h = (int) hist[d];
                if (cum + h >= rem) {
                    prefix_s = prefix | ((uint32_t) d << shift);
                    mask_s = mask | (0xffu << shift);
                    remaining_s = rem - cum;
                    break;
                }
                cum += h;
            }
        }
        __syncthreads();
    }
    const uint32_t thr = prefix_s;
    const int remaining = remaining_s;
    const int n_gt = k - remaining;
    // the picks in index order (a scan a pass of 1024 values), so the attention sums them in the same order every run
    // and the ties kept are the lowest positions
    __shared__ int wgt[32], weq[32];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const unsigned below = (1u << lane) - 1u;
    for (int i0 = 0; i0 < n; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        const uint32_t u = i < n ? ord_key(vals[i]) : 0u;
        const bool gt = i < n && u > thr, eq = i < n && u == thr;
        const unsigned bg = __ballot_sync(0xffffffffu, gt), be = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) {
            wgt[wid] = __popc(bg);
            weq[wid] = __popc(be);
        }
        __syncthreads();
        if (wid == 0) {
            const int g0 = lane < nw ? wgt[lane] : 0, e0 = lane < nw ? weq[lane] : 0;
            int gs = g0, es = e0;
            for (int o = 1; o < 32; o <<= 1) {
                const int a = __shfl_up_sync(0xffffffffu, gs, o), b = __shfl_up_sync(0xffffffffu, es, o);
                if (lane >= o) {
                    gs += a;
                    es += b;
                }
            }
            if (lane < nw) {
                wgt[lane] = cnt_gt + gs - g0;
                weq[lane] = cnt_eq + es - e0;
            }
            __syncwarp();
            if (lane == 31) {
                cnt_gt += gs;
                cnt_eq += es;
            }
        }
        __syncthreads();
        int slot = -1;
        if (gt) slot = wgt[wid] + __popc(bg & below);
        else if (eq) {
            const int e = weq[wid] + __popc(be & below);
            if (e < remaining) slot = n_gt + e;
        }
        if (slot >= 0) out[slot] = cd != nullptr ? cd[i / blk] * blk + i % blk : i;
        __syncthreads();
    }
}

}  // namespace strata::models
