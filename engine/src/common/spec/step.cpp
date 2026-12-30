// src/common/spec/step.cpp - the decode step for several conversations at once (step.hpp).
#include "strata/common/spec/step.hpp"

#include <algorithm>
#include <chrono>

namespace strata::spec {

std::vector<int> share_guess_rows(const StepSettings& s, int active, int ties, int turn) {
    if (active <= 0)
        return {};
    ties = std::clamp(ties, 1, active);
    const int left = std::max(s.rows - active, 0);
    std::vector<int> share((size_t) active);
    for (int i = 0; i < active; ++i) {
        const int rank = i < ties ? ((i - turn) % ties + ties) % ties : i;   // in the order the extra rows go
        share[(size_t) i] = std::min(left / active + (rank < left % active ? 1 : 0), s.lookahead);
    }
    return share;
}

bool run_stage_groups(StageModel model, std::vector<StepGroup>& groups, std::string& err) {
    if (model.stages < 1) {
        err = "pipeline needs at least one stage";
        return false;
    }
    for (size_t g = 0; g < groups.size(); ++g)
        if (!model.prepare((int) g, groups[g], err))
            return false;
    std::vector<int> owner((size_t) model.stages, -1), next(groups.size(), 0);
    int left = (int) groups.size();
    for (size_t g = 0; g < groups.size(); ++g)
        if (groups[g].rows.empty()) {
            next[g] = model.stages;
            --left;
        }
    bool ok = true;
    while (left > 0 || std::any_of(owner.begin(), owner.end(), [](int g) { return g >= 0; })) {
        for (int stage = model.stages; stage-- > 0;) {
            int& g = owner[(size_t) stage];
            if (g < 0)
                continue;
            std::string problem;
            const int done = model.poll(stage, g, groups[(size_t) g], problem);
            if (done == 0)
                continue;
            if (done < 0) {
                if (ok)
                    err = problem;
                ok = false;
            }
            next[(size_t) g] = stage + 1;
            if (stage + 1 == model.stages)
                --left;
            g = -1;
        }
        if (!ok) {
            left = 0;
            continue;
        }
        for (int stage = model.stages; stage-- > 0;) {
            if (owner[(size_t) stage] >= 0)
                continue;
            for (size_t g = 0; g < groups.size(); ++g) {
                if (next[g] != stage || std::find(owner.begin(), owner.end(), (int) g) != owner.end())
                    continue;
                if (!model.launch(stage, (int) g, err)) {
                    ok = false;
                    break;
                }
                owner[(size_t) stage] = (int) g;
                break;
            }
            if (!ok)
                break;
        }
        if (model.peak_in_flight)
            *model.peak_in_flight = std::max(*model.peak_in_flight,
                (int) std::count_if(owner.begin(), owner.end(), [](int g) { return g >= 0; }));
    }
    if (ok && model.finish)
        for (size_t group = 0; group < groups.size(); ++group)
            if (!groups[group].rows.empty() && !model.finish((int) group, groups[group], err))
                return false;
    return ok;
}

bool Step::run(const std::vector<Decoding*>& active, std::string& err) {
    const int count = model_.run_groups ? std::min(settings.groups, (int) active.size()) : 1;
    const Decoding* const last_alone = std::exchange(last_alone_, nullptr);
    if (count <= 1) {
        Work work;
        const auto now = Clock::now();
        const bool follows = active.size() == 1 && active[0] == last_alone && now - last_end_ < last_time_;
        const auto start = follows ? last_end_ : now;
        prepare(active, work);
        auto& g = work.group;
        if (g.rows.empty())
            return true;
        if (!model_.run(g.rows, g.picks, err) || !complete(work, -1, start, err))
            return false;
        if (active.size() == 1 && active[0]->finish == nullptr) {
            last_alone_ = active[0];
            last_end_ = Clock::now();
            last_time_ = last_end_ - now;
        }
        return true;
    }
    std::vector<Work> work((size_t) count);
    group_turns_.resize((size_t) count);
    std::vector<StepGroup> groups;
    // Picture/suffix answers can differ across live group changes; see docs/ENGINE_NOTES_PAGE_POOL.md,
    // "Batch groups".
    for (int i = 0; i < count; ++i) {
        const size_t first = active.size() * (size_t) i / count;
        const size_t end = active.size() * (size_t) (i + 1) / count;
        prepare({active.begin() + first, active.begin() + end}, work[(size_t) i], i);
        groups.push_back(std::move(work[(size_t) i].group));
    }
    const auto start = Clock::now();
    if (!model_.run_groups(groups, err))
        return false;
    for (int i = 0; i < count; ++i) {
        work[(size_t) i].group = std::move(groups[(size_t) i]);
        if (!work[(size_t) i].group.rows.empty() && !complete(work[(size_t) i], i, start, err))
            return false;
    }
    return true;
}

void Step::prepare(const std::vector<Decoding*>& active, Work& work, int group) {
    std::vector<Decoding*> going;
    for (Decoding* d : active) {
        d->emitted.clear();
        d->fed.clear();
        d->finish = d->stop ? "cancel" : nullptr;
        if (!d->stop)
            going.push_back(d);
        else
            end_drafting(*d);
    }
    if (going.empty())
        return;
    if (model_.begin)
        model_.begin((int) going.size());
    const int ties = get_ties(going);
    int& rotation = group < 0 ? turn_ : group_turns_[(size_t) group];
    const int turn = rotation % ties;
    rotation = turn + 1;
    const std::vector<int> share = share_guess_rows(settings, (int) going.size(), ties, turn);
    auto& rows = work.group.rows;
    auto& windows = work.windows;
    auto& stepping = work.stepping;
    auto& start = work.start;
    std::vector<int32_t> guesses((size_t) std::max(settings.rows, DraftPolicy::kMaxT));
    const auto get_want = [&](size_t i) {
        const Decoding& d = *going[i];
        return !d.draft_enabled ? 0 :
            (int) std::max<int64_t>(std::min<int64_t>(share[i], d.max_new - d.produced - 1), 0);
    };
    // before the drafter runs, whose guesses a lookup replaces
    std::vector<Window> planned(going.size());
    for (size_t i = 0; i < going.size(); ++i) {
        const Decoding& d = *going[i];
        const int room = get_lookup_room(d, share[i], going.size() == 1 && group < 0);
        if (d.planner && !is_forced(d))
            planned[i] = d.planner->begin(d.pos, d.produced == 0 || (get_want(i) == 0 && room == 0), room);
    }
    const auto draft_start = Clock::now();
    std::vector<DraftRequest> proposals;
    if (model_.propose_batch) {
        proposals.resize(going.size());
        for (size_t i = 0; i < going.size(); ++i) {
            const Decoding& d = *going[i];
            auto& p = proposals[i];
            p.session = d.session;
            p.token = d.next;
            p.pos = d.pos;
            const int want = get_want(i);
            p.limit = is_forced(d) || planned[i].is_lookup() || (want > 0 && d.draft_cooling) ? 0 :
                settings.model_lookahead < 0 ? want : std::min(want, settings.model_lookahead);
            p.tokens.resize((size_t) std::max(settings.rows, 1));
            p.confidence.resize((size_t) DraftPolicy::kMaxT);
            p.context = {d.planner.get(), p.confidence.data(), d.draft_limits};
        }
        model_.propose_batch(proposals);
    }
    for (size_t i = 0; i < going.size(); ++i) {
        Decoding& d = *going[i];
        // no guess past what it may still emit, which also keeps its rows inside the context
        const int want = get_want(i);
        std::vector<float> probs((size_t) DraftPolicy::kMaxT);
        DraftContext context{d.planner.get(), probs.data(), d.draft_limits};
        const bool asks = !planned[i].is_lookup();
        const bool cooling = asks && (model_.propose || model_.propose_batch) && want > 0 && d.draft_cooling;
        if (cooling)
            d.draft_cooling = false;
        const int model_want = cooling || !asks ? 0 : settings.model_lookahead < 0 ? want :
            std::min(want, settings.model_lookahead);
        const bool forced = is_forced(d);
        int n = 0;
        if (forced) {
            StepSettings forced_settings = settings;
            forced_settings.lookahead = d.forced_rows - 1;
            const int room = share_guess_rows(forced_settings, (int) going.size(), ties, turn)[i];
            n = (int) std::min<int64_t>({room,
                                         (int64_t) d.forced.size() - d.produced - 1, d.max_new - d.produced - 1});
            n = std::max(n, 0);
            std::copy_n(d.forced.begin() + d.produced, n, guesses.begin());
            if (model_.propose && !model_.propose_batch)
                (void) model_.propose(d.session, d.next, d.pos, 0, guesses.data(), &context);
        } else if (model_.propose_batch) {
            auto& p = proposals[i];
            n = p.count;
            std::copy_n(p.tokens.begin(), n, guesses.begin());
            probs = p.confidence;
            context = p.context;
            context.probs = probs.data();
        } else if (model_.propose)
            n = model_.propose(d.session, d.next, d.pos, model_want, guesses.data(), &context);
        const int drafted = std::max(n, context.drafted);
        if (!forced) {
            const int offered = n;
            n = count_confident_drafts(probs.data(), n, d.draft_limits.confidence, d.draft_limits.cumulative);
            if (offered > 0 && n == 0 && d.draft_limits.cool_after_rejection)
                d.draft_cooling = true;
        }
        Window window{n + 1, true};   // (nothing is learned from forced tokens)
        if (d.planner && !forced) {
            auto& planner = *d.planner;
            window = planned[i];
            if (window.is_lookup()) {
                std::copy_n(planner.lookup_drafts(), window.T - 1, guesses.data());
            } else {
                if (planner.cost_aware && !context.cost_planned)
                    for (int j = 0; j < n && context.keep_draft(j, probs[(size_t) j]);)
                        ++j;
                window.T = 1 + (planner.cost_aware ? std::min(n, planner.count_kept()) : n);
                planner.pick_chain(window, guesses.data(), probs.data(), want);
            }
            if (window.chain > 0)
                std::copy_n(planner.chain_drafts(), window.chain, guesses.data() + window.T - 1);
            n = window.rows() - 1;
        }
        if (!model_.make_room(d.session, d.pos + 1 + n)) {
            // Optional guesses must not prevent the conversation's own next token from fitting.
            if (n == 0 || !model_.make_room(d.session, d.pos + 1)) {
                d.finish = "length";
                continue;
            }
            n = 0;
            window = Window{1};
        }
        d.guess_room += std::max(want, n);
        work.time.drafted = drafted;
        work.confidence.push_back(std::move(probs));
        windows.push_back(window);
        stepping.push_back(&d);
        start.push_back(rows.size());
        rows.push_back({d.session, d.next, d.pos, -1});
        for (int j = 0; j < n; ++j)
            rows.push_back({d.session, guesses[(size_t) j], d.pos + 1 + j, (int) rows.size() - 1});
    }
    work.time.draft_ms = std::chrono::duration<double, std::milli>(Clock::now() - draft_start).count();
    work.group.picks.resize(rows.size());
}

int Step::get_lookup_room(const Decoding& d, int share, bool alone) const {
    if (!d.draft_enabled || !d.planner || !d.planner->looks_up() || settings.lookahead <= 0)
        return 0;
    const int most = alone ? settings.lookup_rows - 1 : std::min(settings.lookup_rows - 1, share);
    return (int) std::clamp<int64_t>(d.max_new - d.produced - 1, 0, most);
}

bool Step::complete(Work& work, int group, Clock::time_point begun, std::string& err) {
    auto& rows = work.group.rows;
    auto& picks = work.group.picks;
    auto& stepping = work.stepping;
    auto& windows = work.windows;
    auto& start = work.start;
    std::vector<int> kept;
    for (size_t c = 0; c < stepping.size(); ++c) {
        const size_t end = c + 1 < stepping.size() ? start[c + 1] : rows.size();
        Decoding& d = *stepping[c];
        kept.push_back(accept(d, rows.data() + start[c], picks.data() + start[c], (int) (end - start[c])));
    }
    if (!(group < 0 ? model_.keep(rows, kept, err) : model_.keep_group(group, rows, kept, err)))
        return false;
    // Joint passes do not measure the cost of one conversation's window width.
    WindowTime& time = work.time;
    if (stepping.size() != 1 || group >= 0)
        time = {};
    else {
        if (time.drafted == 0)
            time.draft_ms = 0;
        time.step_ms = std::chrono::duration<double, std::milli>(Clock::now() - begun).count() - time.draft_ms;
    }
    for (size_t c = 0; c < stepping.size(); ++c) {
        Decoding& d = *stepping[c];
        const size_t end = c + 1 < stepping.size() ? start[c + 1] : rows.size();
        if (!d.planner)
            continue;
        std::vector<int32_t> tokens;
        for (size_t r = start[c]; r < end; ++r)
            tokens.push_back(rows[r].token);
        const int accepted = d.planner->accept(windows[c], tokens.data(), picks.data() + start[c]);
        if (d.finish == nullptr)
            d.planner->observe(rows[start[c]].pos, windows[c], accepted, work.confidence[c].data(), work.time);
        for (int32_t token : d.emitted)
            d.planner->append(token);
        d.suffix_offered = d.planner->lookup.drafts + d.planner->chained.drafts;
        d.suffix_kept = d.planner->lookup.ok + d.planner->chained.ok;
    }
    for (const Decoding* d : stepping)
        if (d->finish != nullptr)
            end_drafting(*d);
    return true;
}

int Step::accept(Decoding& d, const StepRow* rows, const int32_t* picks, int n) const {
    int k = 1;   // the rows whose tokens are the conversation's: its token, then the guesses the model picked too
    while (k < n && picks[k - 1] == rows[k].token)
        ++k;
    if (std::any_of(picks, picks + k, [](int32_t p) { return p < 0; })) {
        d.finish = "nonfinite";
        return 1;
    }
    // A model need not pick after a rejected guess, including in a forced window.
    int e = 0;
    while (e < k && d.finish == nullptr) {
        const int32_t token = is_forced(d) ? d.forced[(size_t) d.produced] : picks[e];
        d.emitted.push_back(token);
        d.fed.push_back(rows[e].token);
        ++d.produced;
        if (is_end(token))
            d.finish = "stop";
        else if (d.produced >= d.max_new)
            d.finish = "length";
        ++e;
    }
    d.pos += e;
    d.next = d.emitted.back();
    d.guessed += n - 1;
    d.guessed_right += e - 1;
    return e;
}

void Step::end_drafting(const Decoding& d) const {
    if (model_.propose)
        (void) model_.propose(d.session, d.next, d.pos, 0, nullptr, nullptr);
}

std::vector<int> Step::get_repeat_rows(const std::vector<Decoding*>& active) const {
    if (active.empty() || std::any_of(active.begin(), active.end(), [&](const Decoding* d) {
            // the most tokens past its first that this step may keep: forced ones or guesses (prepare)
            const int64_t extra = is_forced(*d) ?
                std::min<int64_t>(d->forced_rows - 1, (int64_t) d->forced.size() - d->produced - 1) :
                d->draft_enabled && (model_.propose || model_.propose_batch || d->planner) ? settings.lookahead : 0;
            const bool alone = active.size() == 1;
            return d->stop || d->produced + 1 + std::max(extra, (int64_t) get_lookup_room(*d, 0, alone)) >= d->max_new;
        }))
        return {};
    const int n = (int) active.size(), ties = get_ties(active), turn = (turn_ % ties + 1) % ties;   // (prepare's next)
    const std::vector<int> share = share_guess_rows(settings, n, ties, turn);
    std::vector<int> rows((size_t) n);
    for (int i = 0; i < n; ++i) {
        const Decoding& d = *active[(size_t) i];
        // a conversation still forced next step takes forced tokens there and no guesses (prepare): this step keeps
        // at most forced_rows of them
        const bool stays_forced = d.produced + d.forced_rows < (int64_t) d.forced.size();
        int most = !stays_forced && d.draft_enabled && (model_.propose || model_.propose_batch || d.planner) ?
            share[(size_t) i] : 0;
        if (!stays_forced)
            most = std::max(most, get_lookup_room(d, share[(size_t) i], n == 1));
        if (d.produced + 1 < (int64_t) d.forced.size()) {   // forced tokens may take the guesses' place (prepare)
            StepSettings forced = settings;
            forced.lookahead = d.forced_rows - 1;
            most = std::max(most, share_guess_rows(forced, n, ties, turn)[(size_t) i]);
        }
        rows[(size_t) i] = 1 + most;
    }
    return rows;
}

int Step::get_ties(const std::vector<Decoding*>& going) {
    return (int) (std::find_if(going.begin(), going.end(),
                               [&](const Decoding* d) { return d->priority != going[0]->priority; }) -
                  going.begin());
}

bool Step::is_forced(const Decoding& d) { return d.produced < (int64_t) d.forced.size(); }

bool Step::is_end(int32_t token) const { return std::find(end_.begin(), end_.end(), (int64_t) token) != end_.end(); }

}  // namespace strata::spec
