// src/common/spec/draft_policy_test.cpp - DraftPolicy and WindowPlanner: how many guesses are checked, and whose?
//
// Simulated steps with known costs and chances check that the choice comes close to the best fixed one, that it follows
// costs and texts that change, and that what is learned from a step waits for its draws.
#include "strata/common/spec/window_planner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>

using namespace strata::spec;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-90s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

using Cost = std::function<double(int rows)>;
/// A step of `first` ms with one row and `more` ms for each further one.
Cost line(double first, double more) {
    return [=](int rows) { return first + more * (rows - 1); };
}

/// Gets the tokens per ms of `steps` steps whose drafter guesses up to `most` tokens: most are sure ones, one in three
/// is a toss-up that the drafter names as such.  `keep(chain, p)` chooses the window; the drafter takes 0.6 ms a guess.
double draft_often(DraftPolicy& policy, const Cost& cost, int steps, int most,
                   const std::function<bool(DraftPolicy::Chain&, float)>& keep) {
    std::mt19937 random(5);
    std::uniform_real_distribution<double> uniform(0, 1);
    double tokens = 0, ms = 0;
    for (int i = 0; i < steps; ++i) {
        DraftPolicy::Chain chain;
        WindowOutcome o;
        bool all_kept = true;
        for (bool go_on = true; go_on && o.drafted < most;) {
            const float p = uniform(random) < 0.33 ? 0.45f : 0.97f;
            const bool right = uniform(random) < p;
            ++o.drafted;
            if (!(go_on = keep(chain, p)))
                break;
            o.confidence.push_back(p);
            o.accepted += all_kept = all_kept && right;
        }
        o.rows = 1 + (int) o.confidence.size();
        o.step_ms = cost(o.rows) * (0.9 + 0.2 * uniform(random));
        o.draft_ms = 0.5 + 0.6 * o.drafted;
        policy.observe(o);
        tokens += o.accepted + 1;
        ms += o.step_ms + o.draft_ms;
    }
    return tokens / ms;
}

/// Gets the best rate of all fixed limits (guesses, least probability).
double find_best_fixed(const Cost& cost) {
    double best = 0;
    for (int most = 0; most <= 7; ++most)
        for (const float least : {0.0f, 0.75f}) {
            DraftPolicy unused;
            best = std::max(best, draft_often(unused, cost, 4000, most,
                                              [&](DraftPolicy::Chain&, float p) { return p >= least; }));
        }
    return best;
}

void test_costs() {
    CostLine costs(0.15);
    check(costs.get_ms(1) == 1 && std::abs(costs.get_ms(3) - 1.3) < 1e-9, "before any measurement: the first slope");
    for (int i = 0; i < 20; ++i)
        for (const int rows : {1, 3})
            costs.observe(rows, line(10, 3)(rows));
    check(std::abs(costs.get_ms(8) - 31) < 0.5 && costs.is_beyond(8),
          "a size that was not measured is on the others' line");
    for (int i = 0; i < 20; ++i)
        costs.observe(8, 50);
    check(costs.get_ms(8) > 44 && costs.get_ms(2) < 16, "a size that is dearer than the line gets its own cost");
    const double before = costs.get_ms(3);
    costs.observe(3, 5000);
    check(costs.get_ms(3) < 1.3 * before, "one slow step changes little");
    CostLine frozen(0.15);   // the first step after a start may take 40 times as long
    for (const double ms : {380.0, 40.0, 10.0, 10.0, 10.0})
        frozen.observe(1, ms);
    check(frozen.get_ms(1) < 11 && frozen.get_ms(2) < 13, "nor do the steps of a cold start stay in the costs");
    CostLine cold(0.15);   // the first steps are slow while the experts are loaded
    for (const double ms : {30.0, 35.0, 70.0, 90.0})
        cold.observe(ms > 50 ? 3 : 1, ms);
    for (int i = 0; i < 200; ++i)
        cold.observe(1 + i % 2, line(10, 3)(1 + i % 2));
    check(cold.get_ms(3) < 17.5, "a size that was dear at the start gets cheaper with the others, without a new trial");
    for (int i = 0; i < 100; ++i)
        costs.observe(1 + i % 3, 2 * line(10, 3)(1 + i % 3));
    check(costs.get_ms(8) > 52, "when the small sizes get dearer, so does one that is not measured any more");
}

void test_guesses() {
    // a GPU that checks rows cheaply, one that computes many experts on the CPU, and one where a row costs a step
    const Cost costs[]{line(11, 2.7), line(24, 6), line(10, 10)};
    for (const Cost& cost : costs) {
        DraftPolicy policy;
        const auto keep = [&](DraftPolicy::Chain& chain, float p) { return policy.keep_guess(chain, p); };
        draft_often(policy, cost, 200, 7, keep);
        const double got = draft_often(policy, cost, 4000, 7, keep), best = find_best_fixed(cost);
        std::printf("  %.1f ms a row: %.4f tokens per ms, the best fixed limits %.4f\n", cost(2) - cost(1), got, best);
        // (where no guess pays, the drafter still makes the first one of each step)
        check(got > (cost(2) < 2 * cost(1) ? 0.98 : 0.93) * best,
              "guesses are checked about as well as by the best fixed limits");
    }
    DraftPolicy policy;
    draft_often(policy, line(11, 2.7), 200, 7, [&](DraftPolicy::Chain& chain, float p) {
        return policy.keep_guess(chain, p);
    });
    DraftPolicy::Chain chain;
    check(policy.keep_guess(chain, 0.97f) && !policy.keep_guess(chain, 0.05f) && !policy.keep_guess(chain, 0.99f) &&
              chain.guesses == 1, "a chain ends for good at a guess that does not pay");
}

void test_lookups() {
    const auto learn = [](DraftPolicy& p, GuessSource source, int match, int rows, int accepted, int times) {
        for (int i = 0; i < times; ++i)
            p.observe({.source = source, .match = match, .rows = rows, .accepted = accepted,
                       .step_ms = line(19, 3)(rows)});
    };
    DraftPolicy p;
    for (int i = 0; i < 50; ++i)
        for (const int rows : {2, 4})
            p.observe({.rows = rows, .accepted = rows / 2, .drafted = rows - 1, .step_ms = line(19, 3)(rows),
                       .draft_ms = 1.0 * rows});
    check(p.choose_lookup(0, GuessSource::Repeat, 40) == 0, "no lookup without guesses");
    check(p.choose_lookup(15, GuessSource::Repeat, 40) >= 12, "a long repeat is tried with many rows");
    learn(p, GuessSource::Repeat, 4, 8, 0, 20);
    check(p.choose_lookup(15, GuessSource::Repeat, 4) == 0, "short repeats that fail are not checked any more");
    check(p.choose_lookup(15, GuessSource::Repeat, 40) >= 12 && p.choose_lookup(15, GuessSource::Series) >= 12,
          "which says nothing about long ones or series");
    learn(p, GuessSource::Series, 0, 16, 15, 30);
    check(p.choose_lookup(15, GuessSource::Series) == 15 && p.choose_lookup(9, GuessSource::Series) == 9,
          "series that hold are checked as far as they go");
    DraftPolicy dear = p;
    for (int i = 0; i < 30; ++i)
        dear.observe({.source = GuessSource::Series, .rows = 16, .accepted = 15, .step_ms = 400});
    check(dear.choose_lookup(15, GuessSource::Series) < 15, "but not in windows that turn out dear");
    for (const int failures : {3, 40}) {
        DraftPolicy failed;
        failed.observe({.accepted = 1, .step_ms = 19});   // (a drafter that is hard to beat)
        learn(failed, GuessSource::Series, 0, 8, 0, failures);
        check(failed.choose_lookup(15, GuessSource::Series) == 0, "lookups that failed are not checked any more");
        DraftPolicy later = failed;
        for (int i = 0; i < 700; ++i)
            later.observe({.accepted = 1, .step_ms = 19});
        failed.change_text();
        check(failed.choose_lookup(15, GuessSource::Series) > 0 && later.choose_lookup(15, GuessSource::Series) > 0,
              "but tried again in another text, or after a while");
    }
}

void test_chains() {
    DraftPolicy p;
    for (int rows = 1; rows <= 8; ++rows)
        for (int i = 0; i < 5; ++i)
            p.observe({.rows = rows, .accepted = 1, .step_ms = line(40, 2)(rows)});
    check(p.choose_chain(3, 0.9, 3, 12) == 3, "chain: cheap rows after sure guesses");
    for (int i = 0; i < 30; ++i)
        p.observe({.rows = 7, .accepted = 3, .chained = 3, .chain_match = 12, .drafted = 3,
                   .confidence = {0.9f, 0.9f, 0.9f}, .step_ms = 52, .draft_ms = 1});
    check(p.choose_chain(3, 0.9, 3, 12) == 0, "chain: none once they were never kept");
    check(p.choose_chain(3, 0.9, 0, 40) == 0 && p.choose_chain(15, 1.0, 3, 40) == 0, "chain: nothing found, no room");
}

/// A step may teach the policy only after the tokens it drew for are written: until then the next steps draw for the
/// same positions with the same random numbers, and a choice that knew their effect would favor some tokens.
void test_held_outcomes() {
    WindowPlanner planner({.suffix_draft = 3, .max_context = 64, .cost_aware = true});
    const auto get_cost = [&] { return planner.policy.get_step_ms(4); };
    const double unknown = get_cost();
    Window w = planner.begin(100, false, 0);
    w.T = 4;
    const float probs[]{0.9f, 0.9f, 0.9f};
    planner.observe(100, w, 0, probs, {.step_ms = 30, .draft_ms = 2, .drafted = 3});   // it drew for 100 to 103
    for (const int64_t pos : {101, 102, 103}) {
        planner.begin(pos, false, 0);
        check(get_cost() == unknown, "a step's outcome is held while its positions are drawn again");
    }
    planner.begin(104, false, 0);
    check(get_cost() > unknown, "and learned from after them");
}

}  // namespace

int main() {
    std::printf("draft_policy_test\n");
    test_costs();
    test_guesses();
    test_lookups();
    test_chains();
    test_held_outcomes();
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
