// src/models/nemochonk/kernels/cuda/residual.cu - see include/strata/models/nemochonk/kernels/residual.hpp.
#include "strata/models/nemochonk/kernels/residual.hpp"
#include "launch_check.hpp"

#include "strata/models/nemochonk/geometry.hpp"

#include <cuda_runtime.h>

namespace strata::nemochonk {
namespace {

constexpr int S = 3, N = 3072;
constexpr int kThreads = 256, kEach = N / 4 / kThreads;   // each thread takes kEach groups of four values
static_assert(Geometry{}.streams == S && Geometry{}.n_embd == N);

__device__ __forceinline__ float4 add_scaled(float4 sum, float w, float4 x) {
    return make_float4(fmaf(w, x.x, sum.x), fmaf(w, x.y, sum.y), fmaf(w, x.z, sum.z), fmaf(w, x.w, sum.w));
}

/// Makes one read of one token: a block's threads each hold `streams`' values at `at[i]`.
__device__ __forceinline__ void read_streams(const float4 (&streams)[kEach][S], const int (&at)[kEach],
                                             const ResidualRead& read, int token, float eps,
                                             float (&squares)[kThreads / 32]) {
    float4 x[kEach];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < kEach; ++i) {
        x[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int s = 0; s < S; ++s)
            x[i] = add_scaled(x[i], read.weights[s], streams[i][s]);
        sq = fmaf(x[i].x, x[i].x, fmaf(x[i].y, x[i].y, fmaf(x[i].z, x[i].z, fmaf(x[i].w, x[i].w, sq))));
    }
#pragma unroll
    for (int lanes = 16; lanes > 0; lanes >>= 1)
        sq += __shfl_xor_sync(0xffffffffu, sq, lanes);
    if (threadIdx.x % 32 == 0)
        squares[threadIdx.x / 32] = sq;
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < kThreads / 32; ++w)
        sum += squares[w];
    const float scale = rsqrtf(sum / (float) N + eps);
    const float4* norm = reinterpret_cast<const float4*>(read.norm);
    float4* out = reinterpret_cast<float4*>(read.out + (size_t) token * N);
#pragma unroll
    for (int i = 0; i < kEach; ++i) {
        const float4 n = norm[at[i]];
        out[at[i]] = make_float4(x[i].x * scale * n.x, x[i].y * scale * n.y, x[i].z * scale * n.z,
                                 x[i].w * scale * n.w);
    }
}

/// One block per token.
__global__ void __launch_bounds__(kThreads)
residual_step_kernel(float* __restrict__ all_streams, ResidualWrite write, ResidualRead read, ResidualRead read2,
                     float eps) {
    __shared__ float squares[2][kThreads / 32];
    const int token = blockIdx.x;
    float4* streams = reinterpret_cast<float4*>(all_streams + (size_t) token * S * N);
    int at[kEach];
    float4 x[kEach][S];
#pragma unroll
    for (int i = 0; i < kEach; ++i) {
        at[i] = threadIdx.x + i * kThreads;
#pragma unroll
        for (int s = 0; s < S; ++s)
            x[i][s] = streams[s * (N / 4) + at[i]];
    }
    if (write.update) {
        const float4* update = reinterpret_cast<const float4*>(write.update + (size_t) token * N);
#pragma unroll
        for (int i = 0; i < kEach; ++i) {
            const float4 u = update[at[i]], old[S] = {x[i][0], x[i][1], x[i][2]};
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const float w = write.weights[s];
                float4 sum = make_float4(w * u.x, w * u.y, w * u.z, w * u.w);
#pragma unroll
                for (int from = 0; from < S; ++from)
                    sum = add_scaled(sum, write.mix[s * S + from], old[from]);
                x[i][s] = sum;
                streams[s * (N / 4) + at[i]] = sum;
            }
        }
    }
    if (read.out)
        read_streams(x, at, read, token, eps, squares[0]);
    if (read2.out)
        read_streams(x, at, read2, token, eps, squares[1]);
}

__global__ void residual_init_kernel(float* __restrict__ streams, const float* __restrict__ embeddings) {
    const size_t token = blockIdx.x;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const float x = embeddings[token * N + i];
#pragma unroll
        for (int s = 0; s < S; ++s)
            streams[(token * S + s) * N + i] = x;
    }
}

}  // namespace

void residual_init(float* streams, const float* embeddings, int n_tok, void* stream) {
    check_arguments(streams && embeddings && n_tok > 0, "residual_init");
    residual_init_kernel<<<n_tok, kThreads, 0, (cudaStream_t) stream>>>(streams, embeddings);
    check_launch("residual_init");
}

void residual_step(float* streams, const ResidualWrite& write, const ResidualRead& read, const ResidualRead& read2,
                   float eps, int n_tok, void* stream) {
    const auto is_whole = [](const ResidualRead& r) { return !r.out || (r.weights && r.norm); };
    check_arguments(streams && n_tok > 0 && (write.update || read.out || read2.out) &&
                        (!write.update || (write.mix && write.weights)) && is_whole(read) && is_whole(read2),
                    "residual_step");
    residual_step_kernel<<<n_tok, kThreads, 0, (cudaStream_t) stream>>>(streams, write, read, read2, eps);
    check_launch("residual_step");
}

}  // namespace strata::nemochonk
