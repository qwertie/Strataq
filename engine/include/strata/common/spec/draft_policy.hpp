// include/strata/common/spec/draft_policy.hpp - how many guesses a decode step should check, and whose.
//
// A step checks a window of rows: a conversation's next token and guesses of the ones after it.  Every row costs time
// and only pays when its guess is kept, so the policy measures both sides and compares them in one currency, the time
// a token takes: `ms per token` = the time of the steps with the model's own drafter (or without guesses) over the
// tokens they wrote, lately.
//
//   drafter   guess j joins the window when the chance that it and those before it are all kept is worth its row:
//             a(p_0) .. a(p_j) * ms per token >= the time of one more row and guess
//             a(p) = the measured share of kept guesses that came with about the drafter's probability p
//   lookup    (guesses from the text itself: an earlier repeat, or a series) the window of k guesses that writes the
//             most tokens per ms, 1 + q + .. + q^k over its time, when that beats the drafter's steps
//             q = the measured share of kept guesses of that kind of lookup
//
// Example: steps write a token every 6 ms and one more row takes 3 ms.  Then a guess pays with a chance above 1/2.
//
// The costs are measured, so the policy adapts to the machine, the model and the length of the conversation.  It only
// chooses which guesses are checked, never which are kept.  It must not see what was drawn for tokens that are still to
// be drawn again, which would favor some answers: WindowPlanner holds each step's outcome back until then.
#pragma once

#include <array>
#include <vector>

namespace strata::spec {

/// How long something takes by its size.  Every measurement moves a scale that all sizes share, so that a size's cost
/// follows when all get slower, as with a longer text; each size has its own cost in that scale, which is on a straight
/// line through the others' unless it was measured lately.  (Basalt-Ampere's policy has such a scale too.)
class CostLine {
public:
    static constexpr int kMost = 16;   ///< sizes from 1 to this
    /// `slope`: what one more costs, as a share of the first one's cost, until two sizes were measured.
    explicit CostLine(double slope) : first_slope_(slope) {}
    /// Notes that `n` took `ms`; gets the time it counted, as one slow step (another program's work) must not price a
    /// size out.  Starts over when a step takes less than half the time expected.
    double observe(int n, double ms);
    /// Gets the time of `n`; before any measurement in units of the first one's cost.
    double get_ms(int n) const;
    /// Gets what one more costs beyond `n`.
    double get_next_ms(int n) const { return get_ms(n + 1) - get_ms(n); }
    bool is_measured() const;
    /// Tells whether `n` is above the sizes that were measured, so that get_ms only extends the line.
    bool is_beyond(int n) const;

private:
    /// Gets the cost of `n` in units of scale_, and the line's.
    double get_cost(int n) const;
    double get_line(int n) const;

    double first_slope_, scale_ = 1;
    std::array<double, kMost + 1> own_{}, weight_{};   ///< by size: the measured cost, and how much it counts now
    std::array<int, kMost + 1> count_{};               ///< by size: the measurements
};

/// Where a window's guesses come from.
enum class GuessSource : unsigned char {
    Drafter,   ///< the model's own, or none
    Repeat,    ///< what followed an earlier repeat of the last tokens (SuffixDrafter)
    Series,    ///< the text's repeating layout (propose_series)
};

/// What a finished step tells about its window.
struct WindowOutcome {
    GuessSource source = GuessSource::Drafter;
    int match = 0;                 ///< the length of a Repeat
    int rows = 1;
    int accepted = 0;              ///< the guesses that were kept
    int chained = 0, chain_match = 0;   ///< the lookup guesses after the drafter's, at the window's end
    int drafted = 0;               ///< the guesses the drafter computed, also those the window left out
    std::vector<float> confidence; ///< of the drafter's guesses in the window
    double step_ms = 0;            ///< without draft_ms; 0: unknown, as other conversations shared the step
    double draft_ms = 0;
};

class DraftPolicy {
public:
    static constexpr int kMaxT = CostLine::kMost;   ///< the most rows of a window

    /// The drafter's guesses so far that a window keeps.
    struct Chain {
        double chance = 1.0;   ///< that all of them are kept
        int guesses = 0;
        bool ended = false;
    };
    /// Adds the drafter's next guess, whose probability is `p`, to `chain` if it pays; else ends the chain.  It decides
    /// by what is known before the guess is drawn, as leaving out unlikely draws would change the answers.
    bool keep_guess(Chain& chain, float p) const;
    /// Gets how many of `n` lookup guesses to check instead of asking the drafter; 0: ask it.
    int choose_lookup(int n, GuessSource source, int match = 0) const;
    /// Gets how many of `n` lookup guesses to check after `guesses` of the drafter, all kept with probability `chance`.
    int choose_chain(int guesses, double chance, int n, int match) const;

    void observe(const WindowOutcome& o);
    /// Readies what was learned for another text: the costs stay, but the shares of kept guesses count for less, so that
    /// lookups that failed are tried again.
    void change_text();

    double get_ms_per_token() const;
    double get_step_ms(int rows) const { return steps_.get_ms(rows); }
    double get_guess_rate(double p) const;                          ///< a(p)
    double get_lookup_rate(GuessSource source, int match) const;    ///< q

private:
    /// How many guesses were kept and how many were not, the older ones counting less; `first` (counted
    /// `first_weight` times) is the share expected before.
    struct Share {
        double kept = 0, lost = 0;
        void add(int more_kept, bool is_lost, double fade);
        double get(double first, double first_weight) const {
            return (kept + first * first_weight) / (kept + lost + first_weight);
        }
    };
    static constexpr size_t kMatches = 4;     ///< repeats by their length
    static constexpr size_t kChances = 9;     ///< the drafter's guesses by their probability
    static size_t get_match_class(int match);
    static size_t get_chance_class(double p);

    CostLine steps_{0.15}, drafts_{0.5};
    /// The tokens and ms of steps, the older ones counting less.
    struct Rate {
        double tokens = 0, ms = 0;
        int steps = 0;
        void add(int more_tokens, double more_ms);
        double get_ms_per_token() const { return ms / tokens; }
    };
    Rate rate_;            ///< of the steps without a lookup
    std::array<Share, kChances> guesses_{};
    std::array<Share, kMatches + 1> lookups_{};   ///< the last: series
    std::array<Share, kMatches> chains_{};
};

}  // namespace strata::spec
