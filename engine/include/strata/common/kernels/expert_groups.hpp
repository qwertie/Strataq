// include/strata/common/kernels/expert_groups.hpp - which tokens each routed expert of a layer computes.
#pragma once

#include <cstdint>

namespace strata::kernels {

/// Up to kEntries of one expert's entries, which a prompt's kernels compute together.
struct ExpertTile {
    static constexpr int kEntries = 64;
    int32_t group;   ///< the expert's
    int32_t first;   ///< the place of the first of them
};

/// The entries of a routed layer - entry t * k + j is token t's j-th expert - sorted by expert, as
/// native_expert_grouped takes them.  Device memory for `n` entries (`start`: n + 1).
struct ExpertGroups {
    unsigned long long* expert = nullptr;   ///< per group: the address of its expert's weights
    int32_t* start = nullptr;               ///< per group: its first place in `entry`; then the end of the last
    int32_t* entry = nullptr;               ///< the entries, group by group
    int32_t* token = nullptr;               ///< the token of each of them
    int32_t* count = nullptr;               ///< [1]: the groups
    ExpertTile* tile = nullptr;             ///< [count_most_tiles]: the groups cut into tiles
    int32_t* tile_count = nullptr;          ///< [1]
};
/// Gets how many tiles `n` entries of `n_expert` experts can need.
constexpr int64_t count_most_tiles(int64_t n, int64_t n_expert) {
    return n / ExpertTile::kEntries + (n < n_expert ? n : n_expert);
}

/// Groups the `n` entries whose experts are `ids`, `k` a token.  `addresses`: where each of the layer's `n_expert`
/// experts (at most 1024) is; an entry whose expert has none (0) is left out.  The groups are in the order of the
/// experts' numbers, the entries of a group in any order.
void group_experts(const int32_t* ids, int n, int k, const unsigned long long* addresses, int n_expert,
                   const ExpertGroups& groups, void* stream);

}  // namespace strata::kernels
