// src/models/nemochonk/kernels/cuda/feed_forward.cu - see include/strata/models/nemochonk/kernels/feed_forward.hpp.
#include "strata/models/nemochonk/kernels/feed_forward.hpp"
#include "launch_check.hpp"

#include "strata/common/kernels/relu_square.cuh"
#include "strata/models/common/kernels/gemv_f32.cuh"
#include "strata/models/nemochonk/geometry.hpp"

#include <cuda_runtime.h>

namespace strata::nemochonk {
namespace {

constexpr int kThreads = 256, kMaxExperts = 1024;

__global__ void apply_activation_kernel(float* x, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * kThreads + threadIdx.x;
    if (i < n)
        x[i] = kernels::get_relu_square(x[i], kReluLimit);
}

/// Block b places entries 256 b .. 256 b + 255, a thread one.  An entry comes after those of lower experts, which the
/// block counts, and after the earlier ones of its own.
__global__ void __launch_bounds__(kThreads)
group_experts_kernel(const int32_t* __restrict__ ids, int n, int k, const unsigned long long* __restrict__ addresses,
                     int n_expert, ExpertGroups out) {
    __shared__ int count[kMaxExperts];   // of each expert's entries
    const int thread = threadIdx.x, e = (int) blockIdx.x * kThreads + thread;
    for (int x = thread; x < n_expert; x += kThreads)
        count[x] = 0;
    __syncthreads();
    for (int i = thread; i < n; i += kThreads)
        if (addresses[ids[i]])
            atomicAdd(&count[ids[i]], 1);
    __syncthreads();
    const bool counts_all = e == 0, is_placed = e < n && addresses[ids[e]];
    const int expert = is_placed ? ids[e] : n_expert;
    if (!is_placed && !counts_all)
        return;
    int lower = 0, group = 0, earlier = 0, entries = 0, groups = 0;
    for (int x = 0; x < (counts_all ? n_expert : expert); ++x) {
        const int here = count[x];
        lower += x < expert ? here : 0;
        group += x < expert && here > 0;
        entries += here;
        groups += here > 0;
    }
    if (counts_all) {
        out.start[groups] = entries;
        *out.count = groups;
    }
    if (!is_placed)
        return;
    for (int i = 0; i < e; ++i)
        earlier += ids[i] == expert;
    out.entry[lower + earlier] = e;
    out.token[lower + earlier] = e / k;
    if (earlier == 0) {
        out.expert[group] = addresses[expert];
        out.start[group] = lower;
    }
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

void group_experts(const int32_t* ids, int n, int k, const unsigned long long* addresses, int n_expert,
                   const ExpertGroups& groups, void* stream) {
    check_arguments(ids && addresses && n > 0 && k > 0 && n_expert > 0 && n_expert <= kMaxExperts && groups.expert &&
                        groups.start && groups.entry && groups.token && groups.count, "group_experts");
    group_experts_kernel<<<(unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0, (cudaStream_t) stream>>>(
        ids, n, k, addresses, n_expert, groups);
    check_launch("group_experts");
}

}  // namespace strata::nemochonk
