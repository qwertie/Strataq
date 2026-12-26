// include/strata/models/common/kernels/top_expert.cuh - picking a token's experts, best first, with one warp.
// Adapted from llama.cpp's topk-moe.cu (MIT; the notice is in src/models/common/kernels/cuda/native_router.cu).
#pragma once

#include <cuda_runtime.h>

namespace strata::kernels {

struct TopExpert {
    float score;
    int id;
};

/// Finds the best of the 32 * N experts whose scores the warp's lanes hold (scores[i] of lane l is expert
/// l + 32 * i's), and sets its score to -infinity so that the next call finds the next best.  Of equal scores the
/// lower expert wins.  No score may be NaN.  Every lane gets the result.
template <int N> __device__ __forceinline__ TopExpert take_top_expert(float (&scores)[N], int lane) {
    TopExpert top{scores[0], lane};
#pragma unroll
    for (int i = 1; i < N; ++i)
        if (scores[i] > top.score)
            top = {scores[i], lane + i * 32};
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) {
        const TopExpert other{__shfl_xor_sync(0xffffffffu, top.score, mask, 32),
                              __shfl_xor_sync(0xffffffffu, top.id, mask, 32)};
        if (other.score > top.score || (other.score == top.score && other.id < top.id))
            top = other;
    }
    if ((top.id & 31) == lane)
        scores[top.id / 32] = -INFINITY;
    return top;
}

}  // namespace strata::kernels
