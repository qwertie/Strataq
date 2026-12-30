// src/models/nemochonk/kernels/cuda/request.cu - see include/strata/models/nemochonk/kernels/request.hpp.
#include "strata/models/nemochonk/kernels/request.hpp"

#include "strata/common/kernels/launch_check.hpp"

#include <cuda_runtime.h>

namespace strata::nemochonk {
namespace {

constexpr int kThreads = 256;

__global__ void copy_request_kernel(ExpertRequest from, ExpertRequest to, int n_x, int n_entries) {
    const int first = blockIdx.x * kThreads + threadIdx.x, step = gridDim.x * kThreads;
    for (int i = first; i < n_x / 4; i += step)
        reinterpret_cast<float4*>(to.x)[i] = reinterpret_cast<const float4*>(from.x)[i];
    for (int i = first; i < n_entries; i += step) {
        to.weights[i] = from.weights[i];
        to.ids[i] = from.ids[i];
    }
}

}  // namespace

void copy_request(const ExpertRequest& from, const ExpertRequest& to, int n_x, int n_entries, void* stream) {
    kernels::check_arguments(from.x && from.weights && from.ids && to.x && to.weights && to.ids && n_x > 0 &&
                                 n_x % 4 == 0 && n_entries > 0, "copy_request");
    const int blocks = (n_x / 4 + kThreads - 1) / kThreads;
    copy_request_kernel<<<blocks < 64 ? blocks : 64, kThreads, 0, (cudaStream_t) stream>>>(from, to, n_x, n_entries);
    kernels::check_launch("copy_request");
}

}  // namespace strata::nemochonk
