// src/models/qwen38/kernels/cuda/route_prior.cu - STRATA_ROUTE_PRIOR=lambda: cache-conditioned routing (opt-in, changes
// the output).
//
// "Mixture of Cache-Conditional Experts" (arXiv 2412.00099), without training: when a token's 10 experts are picked,
// an expert already in VRAM gets a `lambda` bonus on its logit.  The SELECTION uses the biased logits; the WEIGHTS stay
// the router's (softmax over the 512 unbiased logits), renormalised over the 10 picked like the native router.  Fewer
// missed experts to copy over PCIe or compute on the CPU.  Unlike STRATA_ROUTE_RESIDENT (a missed tail expert swapped
// for the best resident one within a logit margin), every rank can move, by an amount the logits decide.
#include "strata/models/qwen38/kernels/route_prior.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m, 32));
    return v;
}
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m, 32);
    return v;
}

template <int kPerLane, int kTop>
__device__ __forceinline__ void pick_top(float (&s)[kPerLane], const float (&p)[kPerLane], int lane, int32_t* id,
                                         float& sel_p, float& sel_sum);

// one warp per token; kPerLane experts per lane (512 experts = 16, as the native router), kTop picks
// (`lambda_at`: the bonus is read there instead of `lambda`; `routed`: null, or the picks without it)
template <int kPerLane, int kTop>
__global__ void route_prior_k(const float* __restrict__ logits, const int32_t* __restrict__ res, float lambda,
                              const float* lambda_at, int32_t* __restrict__ ids, float* __restrict__ weights,
                              int32_t* __restrict__ routed) {
    if (lambda_at != nullptr) lambda = *lambda_at;
    const float* lg = logits + (size_t) blockIdx.x * 32 * kPerLane;
    float* w = weights + (size_t) blockIdx.x * kTop;
    const int lane = threadIdx.x;
    float p[kPerLane], s[kPerLane], raw[kPerLane];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) { raw[i] = lg[lane + 32 * i]; mx = fmaxf(mx, raw[i]); }
    mx = wmax(mx);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        const int e = lane + 32 * i;
        s[i] = raw[i] + (res[e] >= 0 ? lambda : 0.0f);    // the selection score
        p[i] = expf(raw[i] - mx);                          // the router's probability (unnormalised)
        sum += p[i];
    }
    (void) wsum(sum);
    float sel_p = 0.0f, sel_sum = 0.0f;
    pick_top<kPerLane, kTop>(s, p, lane, ids + (size_t) blockIdx.x * kTop, sel_p, sel_sum);
    if (lane < kTop) w[lane] = sel_p / fmaxf(sel_sum, 1e-30f);
    if (routed != nullptr)
        pick_top<kPerLane, kTop>(raw, p, lane, routed + (size_t) blockIdx.x * kTop, sel_p, sel_sum);
}

// The kTop highest of a warp's `s` (expert lane + 32 i in s[i]; the picked ones are cleared), best first: the r-th
// pick's expert into id[r]; lane r gets its `p` in sel_p, and every lane the picks' p summed in sel_sum.
template <int kPerLane, int kTop>
__device__ __forceinline__ void pick_top(float (&s)[kPerLane], const float (&p)[kPerLane], int lane, int32_t* id,
                                         float& sel_p, float& sel_sum) {
    sel_p = 0.0f;
    sel_sum = 0.0f;
    for (int rank = 0; rank < kTop; ++rank) {
        float best = -FLT_MAX, bp = 0.0f;
        int be = 1 << 30;
#pragma unroll
        for (int i = 0; i < kPerLane; ++i)
            if (s[i] > best) { best = s[i]; be = lane + 32 * i; bp = p[i]; }
#pragma unroll
        for (int m = 16; m; m >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, m, 32);
            const int oe = __shfl_xor_sync(0xffffffffu, be, m, 32);
            const float op = __shfl_xor_sync(0xffffffffu, bp, m, 32);
            if (ob > best || (ob == best && oe < be)) { best = ob; be = oe; bp = op; }
        }
        if ((be & 31) == lane) s[be >> 5] = -FLT_MAX;
        if (lane == rank) { id[rank] = be; sel_p = bp; }
        sel_sum += bp;                                      // the same on every lane
    }
}

/// Launches route_prior_k for `n_expert` experts and `k` picks: Qwen3.8-Flash-Next's 512 and 10, or
/// Qwen4-35B-A3B's 256 and 8.  Throws std::invalid_argument for other counts.
void launch_route_prior(const float* logits, const int32_t* res, float lambda, const float* lambda_at, int32_t* ids,
                        float* weights, int n_tok, int n_expert, int k, cudaStream_t stream, int32_t* routed) {
    if (n_tok <= 0) return;
    if (n_expert == 512 && k == 10)
        route_prior_k<16, 10><<<n_tok, 32, 0, stream>>>(logits, res, lambda, lambda_at, ids, weights, routed);
    else if (n_expert == 256 && k == 8)
        route_prior_k<8, 8><<<n_tok, 32, 0, stream>>>(logits, res, lambda, lambda_at, ids, weights, routed);
    else
        throw std::invalid_argument("the route prior has no kernel for " + std::to_string(n_expert) +
                                    " experts and " + std::to_string(k) + " picks");
}

}  // namespace

void route_prior_top_k(const float* logits, const int32_t* res_layer, float lambda, int32_t* ids, float* weights,
                       int n_tok, int n_expert, int k, void* stream, int32_t* routed) {
    launch_route_prior(logits, res_layer, lambda, nullptr, ids, weights, n_tok, n_expert, k, (cudaStream_t) stream,
                       routed);
}

void route_prior_top_k(const float* logits, const int32_t* res_layer, const float* lambda, int32_t* ids,
                       float* weights, int n_tok, int n_expert, int k, void* stream, int32_t* routed) {
    launch_route_prior(logits, res_layer, 0.0f, lambda, ids, weights, n_tok, n_expert, k, (cudaStream_t) stream,
                       routed);
}

}  // namespace strata::kernels
