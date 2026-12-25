// src/models/nemochonk/kernels/cuda/feed_forward.cu - see include/strata/models/nemochonk/kernels/feed_forward.hpp.
#include "strata/models/nemochonk/kernels/feed_forward.hpp"

#include "strata/common/kernels/launch_check.hpp"
#include "strata/common/kernels/relu_square.cuh"
#include "strata/models/common/kernels/gemv_f32.cuh"
#include "strata/models/nemochonk/geometry.hpp"

#include <cuda_runtime.h>

namespace strata::nemochonk {
namespace {

using kernels::check_arguments, kernels::check_launch;
constexpr int kThreads = 256;

__global__ void apply_activation_kernel(float* x, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * kThreads + threadIdx.x;
    if (i < n)
        x[i] = kernels::get_relu_square(x[i], kReluLimit);
}

}  // namespace

void apply_activation(float* x, int64_t n, void* stream) {
    check_arguments(x && n > 0, "apply_activation");
    apply_activation_kernel<<<(unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0, (cudaStream_t) stream>>>(x, n);
    check_launch("apply_activation");
}

void multiply_f32(const float* weight, const float* x, int n_in, int n_out, float* logits, int n_tok, void* stream) {
    check_arguments(weight && x && logits && n_in > 0 && n_in % 128 == 0 && n_out > 0 && n_tok > 0, "multiply_f32");
    models::gemv_f32_kernel<<<dim3((unsigned) ((n_out + 7) / 8), (unsigned) n_tok), 256, 0, (cudaStream_t) stream>>>(
        weight, x, n_out, n_in, logits, n_out);
    check_launch("multiply_f32");
}

}  // namespace strata::nemochonk
