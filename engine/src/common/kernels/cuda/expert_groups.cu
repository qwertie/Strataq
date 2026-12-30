// src/common/kernels/cuda/expert_groups.cu - see include/strata/common/kernels/expert_groups.hpp.
#include "strata/common/kernels/expert_groups.hpp"

#include "strata/common/kernels/launch_check.hpp"

#include <cuda_runtime.h>

namespace strata::kernels {
namespace {

constexpr int kThreads = 256, kMaxExperts = 1024, kBlockExperts = 32;

/// What the entries of an expert come after: those of lower experts.
struct Before {
    int entries, groups, tiles;
    __device__ void add(int expert_entries) {
        entries += expert_entries;
        groups += expert_entries > 0;
        tiles += (expert_entries + ExpertTile::kEntries - 1) / ExpertTile::kEntries;
    }
    __device__ void add(const Before& b) {
        entries += b.entries;
        groups += b.groups;
        tiles += b.tiles;
    }
};

/// One block counts each expert's entries, gives the expert its places and puts the entries there.
__global__ void __launch_bounds__(kThreads)
group_experts_kernel(const int32_t* __restrict__ ids, int n, int k, const unsigned long long* __restrict__ addresses,
                     int n_expert, ExpertGroups out) {
    __shared__ int count[kMaxExperts], next[kMaxExperts];   // each expert's entries, and its next free place
    __shared__ Before blocks[kMaxExperts / kBlockExperts];   // the sums of each kBlockExperts experts
    const int thread = threadIdx.x;
    for (int x = thread; x < n_expert; x += kThreads)
        count[x] = 0;
    __syncthreads();
    for (int e = thread; e < n; e += kThreads)
        if (addresses[ids[e]])
            atomicAdd(&count[ids[e]], 1);
    __syncthreads();
    if (const int first = thread * kBlockExperts; first < n_expert) {
        Before sum{};
        for (int x = first; x < min(first + kBlockExperts, n_expert); ++x)
            sum.add(count[x]);
        blocks[thread] = sum;
    }
    __syncthreads();
    for (int x = thread; x < n_expert; x += kThreads) {
        Before before{};
        for (int block = 0; block < x / kBlockExperts; ++block)
            before.add(blocks[block]);
        for (int lower = x / kBlockExperts * kBlockExperts; lower < x; ++lower)
            before.add(count[lower]);
        next[x] = before.entries;
        if (count[x] > 0) {
            out.expert[before.groups] = addresses[x];
            out.start[before.groups] = before.entries;
        }
        for (int at = 0; at < count[x]; at += ExpertTile::kEntries)
            out.tile[before.tiles + at / ExpertTile::kEntries] = {before.groups, before.entries + at};
        if (x == n_expert - 1) {
            before.add(count[x]);
            out.start[before.groups] = before.entries;
            *out.count = before.groups;
            *out.tile_count = before.tiles;
        }
    }
    __syncthreads();
    for (int e = thread; e < n; e += kThreads)
        if (addresses[ids[e]]) {
            const int place = atomicAdd(&next[ids[e]], 1);
            out.entry[place] = e;
            out.token[place] = e / k;
        }
}

}  // namespace

void group_experts(const int32_t* ids, int n, int k, const unsigned long long* addresses, int n_expert,
                   const ExpertGroups& groups, void* stream) {
    check_arguments(ids && addresses && n > 0 && k > 0 && n_expert > 0 && n_expert <= kMaxExperts && groups.expert &&
                        groups.start && groups.entry && groups.token && groups.count && groups.tile &&
                        groups.tile_count, "group_experts");
    group_experts_kernel<<<1, kThreads, 0, (cudaStream_t) stream>>>(ids, n, k, addresses, n_expert, groups);
    check_launch("group_experts");
}

}  // namespace strata::kernels
