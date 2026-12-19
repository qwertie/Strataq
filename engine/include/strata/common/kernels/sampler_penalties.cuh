// include/strata/common/kernels/sampler_penalties.cuh - device-side penalties, penalty-window bitmap, and Philox RNG
// shared by the plain draw (src/common/kernels/cuda/sampler.cu) and DeepSeek's speculative sampler
// (src/models/deepseekv41/vendor/sampler.cu).
#pragma once

#include "strata/common/kernels/sampler.hpp"

#include <cstdint>

namespace strata::kernels {

/// Philox 4x32-10 round. Counter-based so each (seed, counter) stream is independent of draw order.
__device__ __forceinline__ uint32_t philox4x32_round(uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3,
                                                     uint32_t k0, uint32_t k1) {
    const uint32_t hi0 = __umulhi(0x9E3779B9u, c0);
    const uint32_t hi1 = __umulhi(0xBB67AE85u, c2);
    const uint32_t lo0 = 0x9E3779B9u * c0;
    const uint32_t lo1 = 0xBB67AE85u * c2;
    const uint32_t n0 = hi1 ^ c1 ^ k0;
    const uint32_t n1 = lo1;
    const uint32_t n2 = hi0 ^ c3 ^ k1;
    const uint32_t n3 = lo0;
    c0 = n0;
    c1 = n1;
    c2 = n2;
    c3 = n3;
    return 0;
}

/// Uniform float in [0, 1) with 24 mantissa bits from Philox 4x32-10(seed, counter).
__device__ __forceinline__ float philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t) counter;
    uint32_t c1 = (uint32_t) (counter >> 32);
    uint32_t c2 = (uint32_t) seed;
    uint32_t c3 = (uint32_t) (seed >> 32);
    for (int i = 0; i < 10; ++i)
        philox4x32_round(c0, c1, c2, c3, (uint32_t) i, 0u);
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);
}

/// Counts how often token `v` occurs in the penalty window `h[0..n)`.
__device__ __forceinline__ int history_count(const int* __restrict__ h, int n, int v) {
    int c = 0;
    for (int i = 0; i < n; ++i)
        if (h[i] == v)
            ++c;
    return c;
}

/// Shared-memory membership bitmap for a token row's tail penalty window. Call `init` collaboratively across the CTA
/// before calling `count(v)`.
struct PenaltyBitmap {
    const int* hrow = nullptr;
    int hlen = 0;
    unsigned int* bits = nullptr;
    bool active = false;

    __device__ __forceinline__ void init(const int* __restrict__ history, int history_len, int t, int plen,
                                         int n_vocab, unsigned int* shared_bits) {
        hrow = history ? history + (size_t) t * history_len : nullptr;
        hlen = 0;
        if (hrow) {
            hlen = plen < history_len ? plen : history_len;
            if (hlen < 0)
                hlen = 0;
            hrow += history_len - hlen;   // the window is the TAIL
        }
        bits = shared_bits;
        const int bits_words = (int) ((n_vocab + 31) / 32);
        active = hrow != nullptr && hlen > 0 && bits_words > 0;
        if (active) {
            for (int w = threadIdx.x; w < bits_words; w += blockDim.x)
                bits[w] = 0u;
            __syncthreads();
            for (int i = threadIdx.x; i < hlen; i += blockDim.x)
                if (hrow[i] >= 0 && hrow[i] < n_vocab)
                    atomicOr(&bits[hrow[i] >> 5], 1u << (hrow[i] & 31));
            __syncthreads();
        }
    }

    __device__ __forceinline__ int count(int v) const {
        if (!active || !(bits[v >> 5] & (1u << (v & 31))))
            return 0;
        return history_count(hrow, hlen, v);
    }
};

/// Applies the repeat, frequency and presence penalties to a logit whose token occurs `count` times in the window,
/// transcribed from `llama_sampler_penalties_apply`.  The repeat penalty MULTIPLIES for non-positive logits and
/// DIVIDES for positive ones - dividing unconditionally is the natural reading of the source paper and it INVERTS the
/// penalty on half the vocabulary.  The presence penalty is `float(count > 0)`, a boolean, not the count.
__device__ __forceinline__ float apply_penalties(float logit, int count, const SamplerParams& p) {
    if (count <= 0)
        return logit;
    if (logit <= 0.0f)
        logit *= p.penalty_repeat;
    else
        logit /= p.penalty_repeat;
    logit -= (float) count * p.penalty_freq + (count > 0 ? 1.0f : 0.0f) * p.penalty_present;
    return logit;
}

}  // namespace strata::kernels
