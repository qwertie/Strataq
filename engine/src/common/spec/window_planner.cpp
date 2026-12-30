// src/common/spec/window_planner.cpp - see include/strata/common/spec/window_planner.hpp.
#include "strata/common/spec/window_planner.hpp"

#include "strata/base/settings.hpp"

namespace strata::spec {

WindowRows get_window_rows(int rows, int model_rows, int suffix_draft, int64_t lookup_chain, int max_rows) {
    if (suffix_draft > 0 && rows >= 2 && model_rows == 0) {
        model_rows = rows;
        rows = (int) std::min<int64_t>((int64_t) rows + 2, max_rows);
    }
    if (lookup_chain > 0 && rows >= 2) {
        if (model_rows == 0)
            model_rows = rows;
        rows = std::max(rows, (int) std::min<int64_t>((int64_t) std::max(rows, model_rows) +
                                                    std::min<int64_t>(lookup_chain, max_rows), max_rows));
    }
    return {rows, model_rows};
}

WindowPlanner::WindowPlanner(const Options& o)
    : cost_aware(o.cost_aware), sfx(std::max(1, o.suffix_draft), 64, (size_t) o.max_context + 4096), o_(o),
      lookup_src_(sfx), guesses_((size_t) DraftPolicy::kMaxT), chain_guesses_((size_t) DraftPolicy::kMaxT) {}

void WindowPlanner::start(const std::vector<int64_t>& tokens) {
    lookup = chained = {};
    if (looks_up() || o_.lookup_chain > 0)
        sfx.reset();
    if (o_.lookup_chain > 0)
        for (auto& src : extra_draft_sources())
            src->reset();
    for (int64_t t : tokens)
        append((int32_t) t);
}

void WindowPlanner::append(int32_t token) {
    if (looks_up() || o_.lookup_chain > 0)
        sfx.append(token);
    if (o_.lookup_chain > 0)
        for (auto& src : extra_draft_sources())
            src->append(&token, 1);
}

Window WindowPlanner::begin(int64_t pos, bool first, int room) {
    while (!held_.empty() && held_.front().end < pos) {
        policy.observe(held_.front().outcome);
        held_.pop_front();
    }
    chain_ = {};
    Window w;
    w.first = first;
    room = std::min(room, DraftPolicy::kMaxT - 1);
    if (!looks_up() || first || room <= 0)
        return w;
    static const NumberTokens no_numbers;
    int n = propose_series(sfx.history(), o_.numbers ? *o_.numbers : no_numbers, room, guesses_.data());
    int k = policy.choose_lookup(n, GuessSource::Series);
    if (k > 0) {
        w.source = GuessSource::Series;
    } else {
        n = sfx.propose(room, guesses_.data());
        k = policy.choose_lookup(n, GuessSource::Repeat, sfx.last_match());
        if (k == 0)
            return w;
        w.source = GuessSource::Repeat;
        w.match = sfx.last_match();
    }
    w.T = k + 1;
    return w;
}

void WindowPlanner::pick_chain(Window& w, const int32_t* drafts, const float* probs, int room) {
    static const bool fixed = strata::settings().is_on("lookup-chain-fixed", false);   // no policy gate
    const int pending = w.T - 1, most = std::min({o_.lookup_chain, room - pending, DraftPolicy::kMaxT - w.T});
    if (most <= 0 || w.first || w.is_lookup())
        return;
    // the draft sources' context: its last tokens (at most 64), the drafter's pending drafts last
    const std::vector<int32_t>& h = sfx.history();
    chain_context_.assign(h.end() - std::max(0, std::min((int) h.size(), 64 - pending)), h.end());
    chain_context_.insert(chain_context_.end(), drafts, drafts + pending);
    int source = -1;
    w.chain = propose_from_sources(lookup_src_, chain_context_.data(), (int) chain_context_.size(), pending, most,
                                   o_.lookup_chain_min, chain_guesses_.data(), &w.chain_match, &source);
    if (w.chain <= 0 || fixed)
        return;
    double chance = 1.0;
    for (int i = 0; i < pending; ++i)
        chance *= policy.get_guess_rate(probs[i]);
    w.chain = policy.choose_chain(pending, chance, w.chain, w.chain_match);
}

int WindowPlanner::accept(const Window& w, const int32_t* window, const int32_t* picks) {
    const int a = accepted_prefix(window + 1, picks, w.rows() - 1);
    if (w.is_lookup())
        lookup.add(w.T - 1, a);
    if (w.chain > 0)
        chained.add(w.chain, std::max(0, a - (w.T - 1)));
    return a;
}

void WindowPlanner::observe(int64_t pos, const Window& w, int accepted, const float* probs, const WindowTime& time) {
    if (w.first)
        return;
    WindowOutcome o{w.source, w.match, w.rows(), accepted, w.chain, w.chain_match, time.drafted, {}, time.step_ms,
                    time.draft_ms};
    if (!w.is_lookup())
        o.confidence.assign(probs, probs + w.T - 1);
    // (the guesses that the window left out were drawn for positions after its rows')
    held_.push_back({pos + std::max(w.rows(), time.drafted) - 1, std::move(o)});
}

}  // namespace strata::spec
