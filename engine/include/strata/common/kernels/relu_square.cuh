// include/strata/common/kernels/relu_square.cuh - the activation of feed-forward layers and experts that have no gate
// matrix (Mistral 5 NemoChonk's).
#pragma once

#include <cuda_runtime.h>

namespace strata::kernels {

/// Gets relu(limit * tanh(x / limit))^2: a squared ReLU whose input levels off towards `limit`.
__device__ __forceinline__ float get_relu_square(float x, float limit) {
    const float v = x > 0.0f ? limit * tanhf(x / limit) : 0.0f;
    return v * v;
}

}  // namespace strata::kernels
