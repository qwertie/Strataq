// src/models/nemochonk/kernels/cuda/gdp.cu - see include/strata/models/nemochonk/kernels/gdp.hpp.
#include "strata/models/nemochonk/kernels/gdp.hpp"

#include "strata/common/kernels/launch_check.hpp"
#include "strata/common/kernels/mma_card.hpp"
#include "strata/models/common/kernels/gdn_out_gate.cuh"

#include <cuda_runtime.h>

namespace strata::nemochonk {
namespace {

using kernels::check_arguments, kernels::check_launch;
constexpr int H = 24, K = 128, V = 64, U = (int) kGdpUpdates;
constexpr int kKeys = H * K, kValues = kKeys + U * H * K, kChannels = kValues + U * H * V;   // offsets in a qkv row
constexpr int kStepTokens = 16;   // up to so many get the same bits however they are cut into calls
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
                float* __restrict__ y, int n_tok, bool write_state) {
    __shared__ float vectors[U + 1][K];   // the token's keys, then its query
    __shared__ float red[2][kRowGroups][V];
    __shared__ float squares[V / 32];
    const int head = blockIdx.x, tid = threadIdx.x;
    const int col = tid % V, group = tid / V;
    ColumnSum columns{red, col, group};

    float* mine = state + ((size_t) head * V + col) * K + group * kRows;
    float s[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r)
        s[r] = mine[r];

    for (int t = 0; t < n_tok; ++t) {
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

#if !defined(__HIPCC__)
// ---- many tokens (CUDA from sm_80 on, whose copies to shared memory run beside the arithmetic) ----------------------
//
// A token's updates follow one another, so what counts is how long one takes.  Here a head's value columns, which do
// not depend on each other, are spread over kParts blocks, and a column's rows over 16 lanes of one warp, which add up
// without a barrier.  The gate and the norm, which need a head's whole output, follow in a kernel of their own.

constexpr int kParts = 4, kColumns = V / kParts, kLaneRows = K / 16;
constexpr int kStageTokens = 8;   // whose inputs are fetched together
static_assert(kLaneRows == 8);

/// The inputs of a stage's tokens for one head and a block's columns.
struct ScanStage {
    float4 vectors[kStageTokens][U + 1][K / 4];   ///< each token's keys, then its query
    float4 values[kStageTokens][U][kColumns / 4];
    float decay[kStageTokens], beta[kStageTokens][U];
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <int BYTES> __device__ __forceinline__ void fetch(void* to, const void* from) {
    const unsigned at = (unsigned) __cvta_generic_to_shared(to);
    if constexpr (BYTES == 16)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(at), "l"(from) : "memory");
    else
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(at), "l"(from) : "memory");
}

/// Starts to fetch the inputs of tokens `first` .. into `stage`.
__device__ __forceinline__ void fetch_stage(ScanStage& stage, const GdpRows& rows, int first, int n_tok, int head,
                                            int part) {
    const int tid = threadIdx.x, tokens = min(kStageTokens, n_tok - first);
    const float* const qkv = rows.qkv + (size_t) first * kChannels;
    constexpr int kPieces = (U + 1) * K / 4, kValuePieces = U * kColumns / 4;
#pragma unroll
    for (int i = tid; i < kStageTokens * kPieces; i += V * kRowGroups) {
        const int t = i / kPieces, u = i % kPieces / (K / 4), piece = i % (K / 4);
        if (t < tokens)
            fetch<16>(&stage.vectors[t][u][piece],
                      qkv + (size_t) t * kChannels + (u < U ? kKeys + u * H * K : 0) + head * K + piece * 4);
    }
    if (const int t = tid / kValuePieces; t < tokens) {
        const int u = tid % kValuePieces / (kColumns / 4), piece = tid % (kColumns / 4);
        fetch<16>(&stage.values[t][u][piece],
                  qkv + (size_t) t * kChannels + kValues + (u * H + head) * V + part * kColumns + piece * 4);
    }
    if (tid < tokens)
        fetch<4>(&stage.decay[tid], rows.decay + (size_t) (first + tid) * H + head);
    if (tid < tokens * U)
        fetch<4>(&stage.beta[tid / U][tid % U], rows.beta + ((size_t) first * U + tid) * H + head);
    asm volatile("cp.async.commit_group;" ::: "memory");
}

/// Adds up a value over the 16 lanes of a column.
__device__ __forceinline__ float add_up_column(float part) {
#pragma unroll
    for (int lanes = 8; lanes > 0; lanes >>= 1)
        part += __shfl_xor_sync(0xffffffffu, part, lanes);
    return part;
}
#endif

/// Block (part, head) runs kColumns columns of one head; `y` gets state^T q.
__global__ void __launch_bounds__(V * kRowGroups)
gdp_scan_long_kernel(float* __restrict__ state, GdpRows rows, float* __restrict__ y, int n_tok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ ScanStage stages[2];
    const int part = blockIdx.x, head = blockIdx.y, tid = threadIdx.x;
    const int group = tid % 16, col = tid / 16;
    const size_t at = (size_t) head * V + part * kColumns + col;
    float4* const mine = reinterpret_cast<float4*>(state + at * K) + group * 2;
    float4 s[2] = {mine[0], mine[1]};
    const auto dot = [&](const float4* v) {
        float sum = s[0].x * v[0].x;
        sum = fmaf(s[0].y, v[0].y, sum), sum = fmaf(s[0].z, v[0].z, sum), sum = fmaf(s[0].w, v[0].w, sum);
        sum = fmaf(s[1].x, v[1].x, sum), sum = fmaf(s[1].y, v[1].y, sum), sum = fmaf(s[1].z, v[1].z, sum);
        return fmaf(s[1].w, v[1].w, sum);
    };
    fetch_stage(stages[0], rows, 0, n_tok, head, part);
    for (int t = 0; t < n_tok; ++t) {
        const ScanStage& in = stages[t / kStageTokens % 2];
        const int i = t % kStageTokens;
        if (i == 0) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();   // the stage has landed, and no thread reads the one before it any more
            if (t + kStageTokens < n_tok)
                fetch_stage(stages[(t / kStageTokens + 1) % 2], rows, t + kStageTokens, n_tok, head, part);
        }
        const float g = __expf(in.decay[i]);
#pragma unroll
        for (int r = 0; r < 2; ++r)
            s[r] = make_float4(s[r].x * g, s[r].y * g, s[r].z * g, s[r].w * g);
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const float4 k[2] = {in.vectors[i][u][group * 2], in.vectors[i][u][group * 2 + 1]};
            const float v = group == 0 ? reinterpret_cast<const float*>(in.values[i][u])[col] : 0.0f;
            const float delta = add_up_column(v - dot(k)) * in.beta[i][u];
#pragma unroll
            for (int r = 0; r < 2; ++r)
                s[r] = make_float4(fmaf(delta, k[r].x, s[r].x), fmaf(delta, k[r].y, s[r].y),
                                   fmaf(delta, k[r].z, s[r].z), fmaf(delta, k[r].w, s[r].w));
        }
        const float o = add_up_column(dot(&in.vectors[i][U][group * 2]));
        if (group == 0)
            y[(size_t) t * H * V + at] = o;
    }
    mine[0] = s[0];
    mine[1] = s[1];
#endif
}

/// Gates and normalizes gdp_scan_long_kernel's outputs; a warp a token and head.
__global__ void gdp_finish_kernel(const float* __restrict__ z, const float* __restrict__ gamma, float eps,
                                  float* __restrict__ y, int n_rows) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= n_rows)
        return;
    float gated[V / 32], sq = 0.0f;
#pragma unroll
    for (int i = 0; i < V / 32; ++i) {
        const size_t at = (size_t) row * V + i * 32 + lane;
        gated[i] = y[at] * rsqrtf((float) K) * kernels::get_gdn_out_gate<core::GdnOutGate::Silu, true>(z[at]);
        sq = fmaf(gated[i], gated[i], sq);
    }
#pragma unroll
    for (int lanes = 16; lanes > 0; lanes >>= 1)
        sq += __shfl_xor_sync(0xffffffffu, sq, lanes);
    const float scale = rsqrtf(sq / (float) V + eps);
#pragma unroll
    for (int i = 0; i < V / 32; ++i)
        y[(size_t) row * V + i * 32 + lane] = gated[i] * scale * gamma[row % H * V + i * 32 + lane];
}
#endif

}  // namespace

void gdp_scan(float* state, const GdpRows& rows, const float* gamma, float eps, float* y, int n_tok, bool write_state,
              void* stream) {
    check_arguments(state && rows.qkv && rows.decay && rows.beta && (!y || (rows.z && gamma)) && n_tok > 0, "gdp_scan");
#if !defined(__HIPCC__)
    if (n_tok > kStepTokens && y && write_state && kernels::get_mma_card().cc >= 80) {
        gdp_scan_long_kernel<<<dim3(kParts, H), V * kRowGroups, 0, (cudaStream_t) stream>>>(state, rows, y, n_tok);
        gdp_finish_kernel<<<(n_tok * H + 7) / 8, 256, 0, (cudaStream_t) stream>>>(rows.z, gamma, eps, y, n_tok * H);
        check_launch("gdp_scan");
        return;
    }
#endif
    const auto kernel = y ? gdp_scan_kernel<true> : gdp_scan_kernel<false>;
    kernel<<<H, V * kRowGroups, 0, (cudaStream_t) stream>>>(state, rows, gamma, eps, y, n_tok, write_state);
    check_launch("gdp_scan");
}

}  // namespace strata::nemochonk
