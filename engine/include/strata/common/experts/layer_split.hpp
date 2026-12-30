// include/strata/common/experts/layer_split.hpp - the layer split's planner: where to cut a model's layers between
// cards, so that the cards' expert pools hold most of the expert profile and a decode window takes least time
// (docs/MEMORY_MANAGER_PLAN.md, "Several GPUs", step M8).  No GPU: the model gives its per-layer sizes and the cards
// their speeds and room, so the old engine (`--layer-split auto`), strata-qwen4 and the unit tests share it.
//
// A placement's predicted decode window is the layers' time on their cards plus the cost of the routed experts no
// card holds (each card fills its pool from its layers' share of the profile, hottest first).  Two to four cards are
// searched exhaustively; beyond, the layers are shared in proportion to speed.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

/// What the planner knows of one card of a split, in the order the cards run the layers.
struct SplitCard {
    double layer_ms = 0;       ///< the predicted time one layer of a decode window takes on it
    double miss_scale = 1.0;   ///< the factor on the cost of its layers' missed experts (its link, split_rules)
    double link_gbps = 0;      ///< its host link's probed speed (GB/s; <= 0: unprobed), which prices a prompt's copies
};

/// What a model measured of its prompt path, which prices a prompt chunk on a card (split_rules::get_prompt_chunk_ms).
/// Zero for a model that has not measured it: the planner's share retry then shares the layers by room for experts.
struct PromptPrice {
    /// The share of a layer's experts a chunk of split_rules::kPromptChunkTokens routes to (nearby tokens pick alike)
    double expert_share = 0;
    /// One prompt token's compute time through a layer over the card's decode-layer time (split_rules::get_layer_ms)
    double token_layer_ratio = 0;
    /// Tells whether the model gave both numbers.
    bool is_known() const { return expert_share > 0 && token_layer_ratio > 0; }
};

/// One card's part of a placement: its layers and what its pool holds of the profile.
struct SplitFill {
    int64_t lb = 0, le = 0;   ///< it runs layers [lb, le)
    int64_t used = 0;         ///< the bytes of the profiled experts it holds
    int64_t held = 0;         ///< how many profiled experts it holds
    int64_t room = 0;         ///< the bytes it has for experts beside its layers' other memory
};

/// The question the planner answers.
struct SplitProblem {
    int64_t n_layers = 0;
    std::vector<SplitCard> cards;
    /// The layer of each expert of the profile, hottest first
    std::vector<int32_t> ranked_layers;
    /// Gets the bytes one expert of a layer takes in a card's pool
    std::function<int64_t(int64_t layer)> expert_bytes;
    /// Gets the bytes card `card` has for experts when it runs layers [lb, le): its memory less what those layers
    /// need besides experts (their conversation state, and their dense weights where the card loads only its own)
    std::function<int64_t(int card, int64_t lb, int64_t le)> room;
    /// Gets the bytes the prompt path's buffers take on card `card`, whose first layer is `lb`, for a chunk of
    /// `tokens` tokens; its pool lends them, so they leave fewer experts for the prompt.  Null: none
    std::function<int64_t(int card, int64_t lb, int64_t tokens)> prompt_bytes;
    PromptPrice prompt_price;   ///< the model's prompt measurements (zero: unknown)
    /// Tells whether the engine can start on a placement (the old engine: its prompt path's buffers); null: always
    std::function<bool(const std::vector<SplitFill>&)> can_start;
    /// Tells whether a card can run layers [lb, le) at all (the paged engine: a GDN and a QSA layer each); a hard
    /// rule, kept even when no placement can start and the search falls back to decode time alone; null: always
    std::function<bool(int64_t lb, int64_t le)> can_run;
    /// When no placement can start: true chooses one by decode time alone (SplitPlan::start_unchecked), false gives
    /// no placement (the old engine first tries a smaller K/V window, split_walk.hpp)
    bool choose_unchecked = true;
    /// Gives each card but the last as many layers as it can hold every profiled expert of, instead of searching for
    /// the least predicted time (LayerSizes::fills_cards_in_order)
    bool fills_cards_in_order = false;
    double miss_ms = 190.0;        ///< the predicted cost of a window whose routed experts no card holds
    /// Weights the profile by the coverage curve 1 - (1 - f)^cover_b of the held share f, not by (rank + 1)^-1.2
    bool coverage_curve = false;
    double cover_b = 3.0;
    /// A placement within this many percent of the chosen one's time and at least 3 layers from it is named as a
    /// near tie when the cards differ (2 and 3 cards)
    double near_tie_pct = 4.0;
};

/// The planner's answer.
struct SplitPlan {
    std::vector<int64_t> cuts;     ///< the first layer of each later card; empty when there is no placement
    double ms = 0;                 ///< its predicted decode window
    double mass = 0;               ///< the share of the profile's routed mass the pools hold
    int64_t held = 0;              ///< the profiled experts the pools hold
    int64_t tried = 0;             ///< the placements scored
    std::vector<SplitFill> fills;  ///< each card's part of `cuts`
    /// No placement could start (SplitProblem::can_start), so `cuts` was chosen by decode time alone
    bool start_unchecked = false;
    std::vector<int64_t> near_tie;   ///< a different placement almost as fast (empty: none)
    double near_tie_ms = 0;          ///< the near tie's predicted decode window
};

/// Gets the placement with the least predicted decode window that can start.  Ties go to the placement whose slowest
/// card has the least work; a pick that leaves a card fewer than split_rules::kMinStageLayers layers is searched again
/// (on two cards first with the stages that read a prompt chunk fastest, split_rules::get_prompt_chunk_ms, or by the
/// cards' room when a link is unprobed).  Says the retries on stderr after `log_prefix` (for example "strata generate:
/// layer split auto: ").
SplitPlan plan_layer_split(const SplitProblem& p, const char* log_prefix);

/// Says `plan` on stderr after `log_prefix`: its cuts, time and held share, and its near tie.  `n_ranked`: the
/// profile's experts.
void print_layer_split(const SplitPlan& plan, size_t n_ranked, const char* log_prefix);

/// Gets the cuts as text: "24,36,42".
std::string format_cuts(const std::vector<int64_t>& cuts);

/// The sizes the planner prices for each layer of a model whose cards each hold their layers' dense weights,
/// conversation state and experts (strata-qwen4).  Given by the model.
struct LayerSizes {
    std::vector<uint64_t> dense;          ///< per layer: the dense weights' bytes on the card that runs it
    std::vector<uint64_t> expert;         ///< per layer: one expert's bytes in a card's pool
    std::vector<uint64_t> fixed_state;    ///< per layer: a conversation's fixed state (recurrent state) bytes
    std::vector<uint64_t> token_bytes;    ///< per layer: a conversation's bytes per token (K/V)
    PromptPrice prompt;                   ///< what the model measured of its prompt path (zero: unknown)
    /// SplitProblem::fills_cards_in_order: for a model that was measured to run faster that way (Mistral 5 Nano)
    bool fills_cards_in_order = false;

    /// Gets what layers [lb, le) take on a card besides experts: their dense weights, and the state of
    /// `conversations` conversations of `tokens` tokens each.
    uint64_t get_range_bytes(int64_t lb, int64_t le, int64_t conversations, int64_t tokens) const;
};

/// Builds a split problem reserving `conversations` states of `tokens` tokens on their layers' cards. Pool sizes,
/// layer times (ms) and host-link speeds (GB/s, 0 unknown) must have one entry per card. Slower links increase the
/// cost of missing experts (split_rules::link_miss_scale). The caller supplies the expert ranking.
SplitProblem make_paged_split_problem(const LayerSizes& sizes, const std::vector<uint64_t>& pool_bytes,
                                      const std::vector<double>& layer_ms, const std::vector<double>& link_gbps,
                                      int64_t conversations, int64_t tokens);

}  // namespace strata::core
