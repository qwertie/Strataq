// src/models/nemochonk/kernels/cuda/block_sum.cuh - a sum over all threads of a block.
#pragma once

#include "strata/common/kernels/s26_tsum.cuh"

#include <cuda_runtime.h>

namespace strata::nemochonk {

/// Gets the sum of `v` over the block's 32 * WARPS threads; every thread gets it.  `parts` is shared memory that no
/// other sum uses at the same time.
template <int WARPS> __device__ __forceinline__ float add_up_block(float v, float (&parts)[WARPS]) {
    v = kernels::s26ts::tplain<16>(v);
    if (threadIdx.x % 32 == 0)
        parts[threadIdx.x / 32] = v;
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w)
        sum += parts[w];
    return sum;
}

}  // namespace strata::nemochonk
