// src/common/kernels/cuda/expert_groups.cu - see include/strata/common/kernels/expert_groups.hpp.
#include "strata/common/kernels/expert_groups.hpp"

#include "strata/common/kernels/launch_check.hpp"

#include <cuda_runtime.h>

namespace strata::kernels {
namespace {

constexpr int kThreads = 256, kMaxExperts = 1024;

/// What the entries of an expert come after: those of lower experts.
struct Before {
    int entries = 0, groups = 0, tiles = 0;
    __device__ void add(int expert_entries) {
        entries += expert_entries;
        groups += expert_entries > 0;
        tiles += (expert_entries + ExpertTile::kEntries - 1) / ExpertTile::kEntries;
    }
};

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
    if (e < n && addresses[ids[e]]) {
        const int expert = ids[e];
        Before before;
        for (int x = 0; x < expert; ++x)
            before.add(count[x]);
        int earlier = 0;
        for (int i = 0; i < e; ++i)
            earlier += ids[i] == expert;
        const int place = before.entries + earlier;
        out.entry[place] = e;
        out.token[place] = e / k;
        if (earlier % ExpertTile::kEntries == 0)
            out.tile[before.tiles + earlier / ExpertTile::kEntries] = {before.groups, place};
        if (earlier == 0) {
            out.expert[before.groups] = addresses[expert];
            out.start[before.groups] = place;
        }
    }
    if (e == 0) {
        Before all;
        for (int x = 0; x < n_expert; ++x)
            all.add(count[x]);
        out.start[all.groups] = all.entries;
        *out.count = all.groups;
        *out.tile_count = all.tiles;
    }
}

}  // namespace

void group_experts(const int32_t* ids, int n, int k, const unsigned long long* addresses, int n_expert,
                   const ExpertGroups& groups, void* stream) {
    check_arguments(ids && addresses && n > 0 && k > 0 && n_expert > 0 && n_expert <= kMaxExperts && groups.expert &&
                        groups.start && groups.entry && groups.token && groups.count && groups.tile &&
                        groups.tile_count, "group_experts");
    group_experts_kernel<<<(unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0, (cudaStream_t) stream>>>(
        ids, n, k, addresses, n_expert, groups);
    check_launch("group_experts");
}

}  // namespace strata::kernels
