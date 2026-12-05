// include/strata/common/experts/expert_skips.hpp - the expert skips (--expert-skip-hack, --expert-drop-pct-hack,
// --disk-skip-hack; CHANGE THE ANSWERS): which of a window's routed experts that are missing from the GPU are left out,
// neither copied nor computed, their weight lost. Shared by Qwen3.8's verify windows (src/core/expert_source.cpp and,
// in the GPU's own plan, resident_plan in verify_kernels.cu) and DeepSeek V4.1's decode (ds4_model.cu).
#pragma once

#include <algorithm>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_SKIPS_HD __host__ __device__
#else
#define STRATA_SKIPS_HD
#endif

namespace strata::core {

/// The settings that leave out routed experts the GPU does not hold (each 0: off). A token may go without such a pick
/// when any setting allows it (disk_skip only for an expert that would come from the SSD); an expert is left out only
/// when every token of the window that routes to it may go without it, so one token that needs it gives it to all.
struct ExpertSkips {
    /// How many of each token's lowest-ranked picks it may go without (--expert-skip-hack, get_expert_skip_count;
    /// --route-tail-skip R is k - R of them, k being the picks per token).
    int skip = 0;
    /// The share, in percent, of its token's route weight under which the token may go without a pick
    /// (--expert-drop-pct-hack).
    int drop_pct = 0;
    /// As `skip`, for the experts that would be read from the SSD (--disk-skip-hack).
    int disk_skip = 0;

    STRATA_SKIPS_HD bool is_on() const { return skip > 0 || drop_pct > 0 || disk_skip > 0; }
};

/// What ExpertSkips lets one token go without: one of its picks (mark_expert_skips's rule for a single pick).
struct PickSkip {
    bool anywhere = false;   ///< the expert, wherever it would come from
    bool from_ssd = false;   ///< the expert, if it would come from the SSD
};

/// Gets the sum of the route weights of the `k` picks of a token at ids[row], weights[row] whose expert ids are in
/// [0, n_expert): what ExpertSkips::drop_pct is a share of.
STRATA_SKIPS_HD inline float get_route_weight_sum(const int32_t* ids, const float* weights, int row, int k,
                                                  int32_t n_expert) {
    float sum = 0.0f;
    for (int i = 0; i < k; ++i)
        sum += ids[row + i] >= 0 && ids[row + i] < n_expert ? weights[row + i] : 0.0f;
    return sum;
}

/// Gets what `s` lets a token go without for its pick of 0-based rank `rank` among its `k`, whose route weight is
/// *weight (null: unknown, so drop_pct allows nothing) of the token's `sum` (get_route_weight_sum).
STRATA_SKIPS_HD inline PickSkip get_pick_skip(const ExpertSkips& s, int rank, int k, const float* weight, float sum) {
    const bool light = s.drop_pct > 0 && weight != nullptr && *weight * 100.0f < sum * s.drop_pct;
    return {(s.skip > 0 && rank >= k - s.skip) || light, s.disk_skip > 0 && rank >= k - s.disk_skip};
}

/// Gets ExpertSkips::skip for --expert-skip-hack `given` and `k` picks per token: `given` itself, or for -R the picks
/// after each token's top R (none when R >= k).
inline int get_expert_skip_count(int64_t given, int k) {
    return (int) (given >= 0 ? given : std::max<int64_t>(0, k + given));
}

/// The most entries (tokens times routed experts per token) a window passed to mark_expert_skips may have.
constexpr int kMaxExpertSkipEntries = 256;

inline int get_pick_rank(const float* weights, int row, int k, int i);

/// The `claim` of a mark_expert_skips caller that has no room to claim: keeps nothing.
struct NeverClaim {
    bool operator()(int32_t) const { return false; }
};

/// Marks the routed experts of a window that `s` leaves out. Token t's `k` expert ids are at ids[t * stride], best
/// first, and their route weights at weights[t * stride] (null: none, so drop_pct marks nothing); `rank_by_weight`
/// ranks a token's picks by weight instead of by their order. `is_missing(e)` says whether the GPU lacks expert e and
/// `is_read_from_ssd(e)` whether it would come from the SSD; each is asked only when a setting needs it. `claim(e)`
/// is asked once for each distinct expert about to be marked: true keeps it (ExpertRoom::try_claim, as the GPU has
/// room to take it in). Sets skip[t * stride + i] for each entry of a marked expert, clears it for every other entry,
/// and returns how many distinct experts were marked. Ids outside [0, n_expert) are never marked.
template <class IsMissing, class IsReadFromSsd, class Claim = NeverClaim>
int mark_expert_skips(const int32_t* ids, const float* weights, bool rank_by_weight, int n_tok, int k, int stride,
                      int32_t n_expert, const ExpertSkips& s, IsMissing&& is_missing,
                      IsReadFromSsd&& is_read_from_ssd, bool* skip, Claim&& claim = Claim{}) {
    if (!s.is_on()) {
        for (int t = 0; t < n_tok; ++t)
            std::fill(skip + t * stride, skip + t * stride + k, false);
        return 0;
    }
    int32_t kept[kMaxExpertSkipEntries], marked[kMaxExpertSkipEntries];   // (kept: experts some token needs)
    int n_kept = 0, n_marked = 0;
    const auto has = [](const int32_t* list, int n, int32_t e) { return std::find(list, list + n, e) != list + n; };
    for (int t = 0; t < n_tok; ++t) {
        const int row = t * stride;
        const float sum = s.drop_pct > 0 && weights != nullptr ? get_route_weight_sum(ids, weights, row, k, n_expert)
                                                               : 0.0f;
        for (int i = 0; i < k; ++i) {
            const int32_t e = ids[row + i];
            const int rank = get_pick_rank(rank_by_weight ? weights : nullptr, row, k, i);
            const PickSkip minor = get_pick_skip(s, rank, k, weights != nullptr ? weights + row + i : nullptr, sum);
            // (for now: whether this token may go without e)
            skip[row + i] = e >= 0 && e < n_expert && (minor.anywhere || minor.from_ssd) && is_missing(e) &&
                            (minor.anywhere || is_read_from_ssd(e));
            if (!skip[row + i])
                kept[n_kept++] = e;
        }
    }
    for (int t = 0; t < n_tok; ++t)
        for (int i = 0; i < k; ++i) {
            const int at = t * stride + i;
            const int32_t e = ids[at];
            if (!skip[at])
                continue;

            skip[at] = !has(kept, n_kept, e);
            if (!skip[at] || has(marked, n_marked, e))
                continue;

            if (claim(e)) {
                kept[n_kept++] = e;
                skip[at] = false;
            } else {
                marked[n_marked++] = e;
            }
        }
    return n_marked;
}

/// Gets the 0-based rank of entry i among the k entries of a token that start at `row`: its position when `weights` is
/// null, else how many of them weigh more (ties go to the earlier one). Used by mark_expert_skips.
inline int get_pick_rank(const float* weights, int row, int k, int i) {
    if (weights == nullptr)
        return i;
    int rank = 0;
    for (int j = 0; j < k; ++j)
        rank += weights[row + j] > weights[row + i] || (weights[row + j] == weights[row + i] && j < i);
    return rank;
}

}  // namespace strata::core

#undef STRATA_SKIPS_HD
