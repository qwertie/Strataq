// include/strata/models/nemochonk/kernels/feed_forward.hpp - the steps between the matrix products of a feed-forward
// half: the activation of the dense layers and the shared expert, the router's scores, and which tokens each routed
// expert computes.
#pragma once

#include <cstdint>

namespace strata::nemochonk {

/// x[i] = relu(kReluLimit * tanh(x[i] / kReluLimit))^2, in place.
void apply_activation(float* x, int64_t n, void* stream);

/// logits[t][r] = sum_i weight[r][i] x[t][i] with F32 weights of `n_out` rows of `n_in` (a multiple of 128): the
/// router's and the indexer's head weights.  The bits do not depend on `n_tok`.
void multiply_f32(const float* weight, const float* x, int n_in, int n_out, float* logits, int n_tok, void* stream);

/// The entries of a routed layer - entry t * k + j is token t's j-th expert - sorted by expert, as
/// kernels::native_expert_grouped takes them.  Device memory for `n` entries (`start`: n + 1).
struct ExpertGroups {
    unsigned long long* expert = nullptr;   ///< per group: the address of its expert's weights
    int32_t* start = nullptr;               ///< per group: its first place in `entry`; then the end of the last
    int32_t* entry = nullptr;               ///< the entries, group by group
    int32_t* token = nullptr;               ///< the token of each of them
    int32_t* count = nullptr;               ///< [1]: the groups
};
inline constexpr int kMaxGroupedEntries = 1280;

/// Groups the `n` entries (at most kMaxGroupedEntries) whose experts are `ids`, `k` a token.  `addresses`: where each
/// expert of the layer is; an entry whose expert has none (0) is left out.
void group_experts(const int32_t* ids, int n, int k, const unsigned long long* addresses, const ExpertGroups& groups,
                   void* stream);

}  // namespace strata::nemochonk
