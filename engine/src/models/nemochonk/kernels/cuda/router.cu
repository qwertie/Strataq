// src/models/nemochonk/kernels/cuda/router.cu - see include/strata/models/nemochonk/kernels/router.hpp.
#include "strata/models/nemochonk/kernels/router.hpp"

#include "strata/common/kernels/launch_check.hpp"
#include "strata/models/common/kernels/top_expert.cuh"
#include "strata/models/nemochonk/geometry.hpp"

#include <cuda_runtime.h>

#include <cfloat>

namespace strata::nemochonk {
namespace {

using kernels::check_arguments, kernels::check_launch;
constexpr int kExperts = 512, kPicks = 10, kTokensPerBlock = 8;
constexpr float kLeastSum = 6.103515625e-5f;   // llama.cpp's guard against a division by zero
static_assert(Geometry{}.n_expert == kExperts && Geometry{}.n_expert_used == kPicks);

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

/// One warp per token.
__global__ void route_experts_kernel(const float* __restrict__ all_logits, const float* __restrict__ bias, float scale,
                                     int32_t* __restrict__ ids, float* __restrict__ weights, int n_tok) {
    const int token = blockIdx.x * kTokensPerBlock + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (token >= n_tok)
        return;
    const float* logits = all_logits + (size_t) token * kExperts;
    float scores[kExperts / 32];
#pragma unroll
    for (int i = 0; i < kExperts / 32; ++i) {
        const float score = sigmoid(logits[lane + i * 32]) + bias[lane + i * 32];
        scores[i] = isnan(score) ? -FLT_MAX : score;
    }
    float weight = 0.0f;   // lane r's: the r-th pick's
    for (int rank = 0; rank < kPicks; ++rank) {
        const int expert = kernels::take_top_expert(scores, lane).id;
        if (lane == rank) {
            weight = sigmoid(logits[expert]);
            ids[(size_t) token * kPicks + rank] = expert;
        }
    }
    float sum = weight;
#pragma unroll
    for (int lanes = 16; lanes > 0; lanes >>= 1)
        sum += __shfl_xor_sync(0xffffffffu, sum, lanes);
    if (lane < kPicks)
        weights[(size_t) token * kPicks + lane] = weight / fmaxf(sum, kLeastSum) * scale;
}

}  // namespace

void route_experts(const float* logits, const float* bias, float scale, int32_t* ids, float* weights, int n_tok,
                   void* stream) {
    check_arguments(logits && bias && ids && weights && n_tok > 0, "route_experts");
    const int blocks = (n_tok + kTokensPerBlock - 1) / kTokensPerBlock;
    route_experts_kernel<<<blocks, 32 * kTokensPerBlock, 0, (cudaStream_t) stream>>>(logits, bias, scale, ids, weights,
                                                                                   n_tok);
    check_launch("route_experts");
}

}  // namespace strata::nemochonk
