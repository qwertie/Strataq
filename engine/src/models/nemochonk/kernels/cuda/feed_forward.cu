// src/models/nemochonk/kernels/cuda/feed_forward.cu - see include/strata/models/nemochonk/kernels/feed_forward.hpp.
#include "strata/models/nemochonk/kernels/feed_forward.hpp"
#include "launch_check.hpp"

#include "strata/common/kernels/relu_square.cuh"
#include "strata/models/common/kernels/gemv_f32.cuh"
#include "strata/models/nemochonk/geometry.hpp"

#include <cuda_runtime.h>

namespace strata::nemochonk {
namespace {

constexpr int kThreads = 256;

__global__ void apply_activation_kernel(float* x, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * kThreads + threadIdx.x;
    if (i < n)
        x[i] = kernels::get_relu_square(x[i], kReluLimit);
}

/// One block.  Each thread places its entries by counting: an entry comes after those of lower experts and the earlier
/// ones of its own.
__global__ void __launch_bounds__(kThreads)
group_experts_kernel(const int32_t* __restrict__ ids, int n, int k, const unsigned long long* __restrict__ addresses,
                     ExpertGroups out) {
    constexpr uint16_t kNone = 0xffff;
    __shared__ uint16_t expert[kMaxGroupedEntries];   // kNone: left out
    __shared__ bool is_first[kMaxGroupedEntries];     // of its expert's entries
    __shared__ int groups, entries;
    const int thread = threadIdx.x;
    for (int e = thread; e < n; e += kThreads)
        expert[e] = addresses[ids[e]] ? (uint16_t) ids[e] : kNone;
    if (thread == 0)
        groups = entries = 0;
    __syncthreads();
    for (int e = thread; e < n; e += kThreads) {
        bool first = expert[e] != kNone;
        if (first)
            atomicAdd(&entries, 1);
        for (int i = 0; i < e && first; ++i)
            first = expert[i] != expert[e];
        is_first[e] = first;
        if (first)
            atomicAdd(&groups, 1);
    }
    __syncthreads();
    for (int e = thread; e < n; e += kThreads) {
        if (expert[e] == kNone)
            continue;
        int lower = 0, earlier = 0, group = 0;
        for (int i = 0; i < n; ++i) {
            const bool is_lower = expert[i] < expert[e];
            lower += is_lower;
            group += is_lower && is_first[i];
            earlier += i < e && expert[i] == expert[e];
        }
        out.entry[lower + earlier] = e;
        out.token[lower + earlier] = e / k;
        if (is_first[e]) {
            out.expert[group] = addresses[expert[e]];
            out.start[group] = lower;
        }
    }
    if (thread == 0) {
        out.start[groups] = entries;
        *out.count = groups;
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

void group_experts(const int32_t* ids, int n, int k, const unsigned long long* addresses, const ExpertGroups& groups,
                   void* stream) {
    check_arguments(ids && addresses && n > 0 && n <= kMaxGroupedEntries && k > 0 && groups.expert && groups.start &&
                        groups.entry && groups.token && groups.count, "group_experts");
    group_experts_kernel<<<1, kThreads, 0, (cudaStream_t) stream>>>(ids, n, k, addresses, groups);
    check_launch("group_experts");
}

}  // namespace strata::nemochonk
