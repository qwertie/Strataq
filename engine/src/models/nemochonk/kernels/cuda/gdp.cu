// src/models/nemochonk/kernels/cuda/gdp.cu - see include/strata/models/nemochonk/kernels/gdp.hpp.
#include "strata/models/nemochonk/kernels/gdp.hpp"
#include "strata/models/common/kernels/gdn_out_gate.cuh"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace strata::nemochonk {
namespace {

constexpr int H = 24, K = 128, V = 64, U = (int) kGdpUpdates;
constexpr int kKeys = H * K, kValues = kKeys + U * H * K, kChannels = kValues + U * H * V;   // offsets in a qkv row
constexpr int kRowGroups = 4, kRows = K / kRowGroups;   // a column's 128 key rows, over four threads

static_assert(Geometry{}.gdp_heads == H && Geometry{}.gdp_key_dim == K && Geometry{}.gdp_value_dim == V);

/// Sums a value over the four threads of each column.  `red` alternates between two buffers: the barrier that
/// makes one complete also ends the reads of the other.
struct ColumnSum {
    float (*red)[kRowGroups][V];
    int col, group, turn = 0;

    __device__ __forceinline__ float add_up(float part) {
        float (&r)[kRowGroups][V] = red[turn];
        turn ^= 1;
        r[group][col] = part;
        __syncthreads();
        return r[0][col] + r[1][col] + r[2][col] + r[3][col];
    }
};

/// One block runs one head; a thread keeps 32 key rows of one value column in registers for all the tokens.
template <bool OUT>
__global__ void __launch_bounds__(V * kRowGroups)
gdp_scan_kernel(float* __restrict__ state, GdpRows rows, const float* __restrict__ gamma, float eps,
                float* __restrict__ y, int n_tok, const int32_t* __restrict__ n_keep, bool write_state) {
    __shared__ float vectors[U + 1][K];   // the token's keys, then its query
    __shared__ float red[2][kRowGroups][V];
    __shared__ float squares[V / 32];
    const int head = blockIdx.x, tid = threadIdx.x;
    const int col = tid % V, group = tid / V;
    const int n = n_keep ? min(*n_keep, n_tok) : n_tok;
    ColumnSum columns{red, col, group};

    float* mine = state + ((size_t) head * V + col) * K + group * kRows;
    float s[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r)
        s[r] = mine[r];

    for (int t = 0; t < n; ++t) {
        const float* qkv = rows.qkv + (size_t) t * kChannels;
        __syncthreads();   // the last token's reads of `vectors` are done
#pragma unroll
        for (int i = tid; i < (U + 1) * K; i += V * kRowGroups) {
            const int u = i / K;
            vectors[u][i % K] = qkv[(u < U ? kKeys + u * H * K : 0) + head * K + i % K];
        }
        __syncthreads();

        const float g = __expf(rows.decay[(size_t) t * H + head]);
#pragma unroll
        for (int r = 0; r < kRows; ++r)
            s[r] *= g;
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const float* k = vectors[u] + group * kRows;
            float part = 0.0f;
#pragma unroll
            for (int r = 0; r < kRows; ++r)
                part = fmaf(s[r], k[r], part);
            const float v = qkv[kValues + (u * H + head) * V + col];
            const float delta = (v - columns.add_up(part)) * rows.beta[((size_t) t * U + u) * H + head];
#pragma unroll
            for (int r = 0; r < kRows; ++r)
                s[r] = fmaf(delta, k[r], s[r]);
        }
        if constexpr (OUT) {
            const float* q = vectors[U] + group * kRows;
            float part = 0.0f;
#pragma unroll
            for (int r = 0; r < kRows; ++r)
                part = fmaf(s[r], q[r], part);
            const size_t at = (size_t) head * V + col;
            const float o = columns.add_up(part) * rsqrtf((float) K);
            const float gated =
                o * kernels::get_gdn_out_gate<core::GdnOutGate::Silu, true>(rows.z[(size_t) t * H * V + at]);
            // each group's two warps add up the same 64 squares; the first group's are used
            float sq = gated * gated;
#pragma unroll
            for (int lanes = 16; lanes > 0; lanes >>= 1)
                sq += __shfl_xor_sync(0xffffffffu, sq, lanes);
            if (tid < V && tid % 32 == 0)
                squares[tid / 32] = sq;
            __syncthreads();
            if (group == 0)
                y[(size_t) t * H * V + at] = gated * rsqrtf((squares[0] + squares[1]) / (float) V + eps) * gamma[at];
        }
    }
    if (write_state)
#pragma unroll
        for (int r = 0; r < kRows; ++r)
            mine[r] = s[r];
}

}  // namespace

void gdp_scan(float* state, const GdpRows& rows, const float* gamma, float eps, float* y, int n_tok,
              const int32_t* n_keep, bool write_state, void* stream) {
    const bool has_output_inputs = y == nullptr || (rows.z && gamma);
    if (!state || !rows.qkv || !rows.decay || !rows.beta || !has_output_inputs || n_tok <= 0) {
        std::fprintf(stderr, "error: gdp_scan: invalid arguments\n");
        std::exit(1);
    }
    const auto kernel = y ? gdp_scan_kernel<true> : gdp_scan_kernel<false>;
    kernel<<<H, V * kRowGroups, 0, (cudaStream_t) stream>>>(state, rows, gamma, eps, y, n_tok, n_keep, write_state);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "error: gdp_scan: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace strata::nemochonk
