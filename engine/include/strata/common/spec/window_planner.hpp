// include/strata/common/spec/window_planner.hpp - what one verify window holds after its first row: the drafter's
// guesses, a lookup's (an earlier repeat of the text or its repeating layout), or the drafter's with a lookup chain
// after them; and what the draft policy learns from the window's verdict. Used by the shared paged step.
#pragma once

#include "strata/common/spec/draft_policy.hpp"
#include "strata/common/spec/draft_source.hpp"
#include "strata/common/spec/series_drafter.hpp"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <vector>

namespace strata::spec {

/// The full verify width and the cap reserved for model proposals, in rows including the current token.
struct WindowRows {
    int total, model;
};

/// Reserves lookup capacity while retaining the original model cap; zero model_rows selects it from rows.
WindowRows get_window_rows(int rows, int model_rows, int suffix_draft, int64_t lookup_chain, int max_rows = 8);

/// The make-up of one verify window, chosen by WindowPlanner.
struct Window {
    int T = 1;              ///< rows before the chained lookup tokens: the fed-back token, then the guesses
    bool first = false;     ///< the request's first window, or one without room for guesses: nothing is learned from it
    GuessSource source = GuessSource::Drafter;   ///< of rows 1 .. T - 1
    int match = 0;          ///< the context match behind a Repeat (tokens)
    int chain = 0;          ///< chained lookup tokens after the T rows (WindowPlanner::chain_drafts)
    int chain_match = 0;
    int rows() const { return T + chain; }
    bool is_lookup() const { return source != GuessSource::Drafter; }
};

/// Counts the drafts of one source that verify windows offered and accepted.
struct DraftTally {
    int64_t windows = 0, drafts = 0, ok = 0;
    void add(int64_t offered, int64_t accepted) { ++windows; drafts += offered; ok += accepted; }
};

/// Gets how many of `n` drafts a verify window accepted: draft i holds when it is `picks[i]`, the token the target
/// picked after the row before it, and every draft after the first that does not hold is dropped.
inline int accepted_prefix(const int32_t* drafts, const int32_t* picks, int n) {
    int a = 0;
    while (a < n && drafts[a] == picks[a]) ++a;
    return a;
}

/// What a step measured of a window: 0 when other conversations shared the step.
struct WindowTime {
    double step_ms = 0;    ///< without draft_ms
    double draft_ms = 0;
    int drafted = 0;       ///< the guesses the drafter computed
};

/// Chooses the rows of each verify window of a decode loop, and keeps what the choice learns from: the draft sources
/// (the request's text) and the draft policy (window costs and acceptance rates, over every request it sees).
///
/// A lookup is chosen before the drafter runs.  So its guesses do not depend on what a drafter drew, and a sampled
/// request's tokens keep their distribution (RowSampler judges them as fixed guesses); the drafter's time is saved too.
class WindowPlanner {
public:
    struct Options {
        int suffix_draft = 0;                         ///< --suffix-draft; 0: no lookups but the chain's
        int lookup_chain = 0, lookup_chain_min = 3;   ///< the options of those names
        int64_t max_context = 0;
        /// Whether the policy also sizes the drafter's windows by their measured costs (--spec-cost).
        bool cost_aware = false;
        const NumberTokens* numbers = nullptr;        ///< for series that count; null: none of these
    };
    explicit WindowPlanner(const Options& o);

    const bool cost_aware;
    DraftPolicy policy;
    SuffixDrafter sfx;
    DraftTally lookup, chained;   ///< this request's lookup windows and lookup-chain tokens

    /// Starts a request whose context so far is `tokens`: the tallies restart, the draft sources see the context.
    void start(const std::vector<int64_t>& tokens);
    /// Shows the draft sources a token the context gained (a prompt token or a committed one).
    void append(int32_t token);
    bool looks_up() const { return o_.suffix_draft > 0; }

    /// Begins a round at context position `pos`: a lookup window of up to `room` guesses (lookup_drafts) where one
    /// pays, else a window for the drafter's.
    Window begin(int64_t pos, bool first, int room);
    /// The drafter's chain rule with cost_aware: says whether the next guess, whose probability is `p`, joins the
    /// window (count_kept).
    bool keep_draft(float p) { return policy.keep_guess(chain_, p); }
    int count_kept() const { return chain_.guesses; }
    /// Appends lookup-chain tokens that pay after the drafter's `w.T - 1` drafts, which came with `probs`, for up to
    /// `room` guesses in all.
    void pick_chain(Window& w, const int32_t* drafts, const float* probs, int room);

    /// After the verdict: counts how many drafts of `window` (its rows) the target's `picks` accepted; gets it.
    int accept(const Window& w, const int32_t* window, const int32_t* picks);
    /// Teaches the policy the round at `pos`, whose drafter's guesses came with `probs`; from the round on that no
    /// longer draws for a position of this one.
    void observe(int64_t pos, const Window& w, int accepted, const float* probs, const WindowTime& time);

    const int32_t* lookup_drafts() const { return guesses_.data(); }
    const int32_t* chain_drafts() const { return chain_guesses_.data(); }

private:
    const Options o_;
    DraftPolicy::Chain chain_;   ///< the drafter's guesses of this round
    PromptLookupSource lookup_src_;
    std::vector<int32_t> guesses_, chain_guesses_, chain_context_;
    struct HeldOutcome {
        int64_t end;   ///< the last position that the window drew for
        WindowOutcome outcome;
    };
    std::deque<HeldOutcome> held_;
};

}  // namespace strata::spec
