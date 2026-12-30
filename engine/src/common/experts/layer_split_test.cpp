// The layer split's planner (layer_split.cpp) on synthetic cards: no GPU, no model.  The cards are the NVIDIA test PC's
// (an RTX 3060 12 GB on a PCIe 3.0 x4 link and an RTX 3080 20 GB on x16) and a model shaped like Qwen3.8 IQ3_S (48
// layers of 512 experts of 1.5 to 2.7 MB).
#include "strata/common/experts/layer_split.hpp"

#include "strata/common/experts/split_rules.hpp"

#include <cstdio>
#include <numeric>

using namespace strata::core;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

namespace {

constexpr int64_t kLayers = 48, kExperts = 512;
constexpr uint64_t kGiB = 1ull << 30;

/// Gets one decode layer's predicted ms on a card of `sms` multiprocessors at `ghz` (the old engine's rule).
double get_layer_ms(int sms, double ghz) { return strata::program::split_rules::get_layer_ms(sms * ghz); }

/// Gets per-layer sizes shaped like Qwen3.8 IQ3_S: experts of 1,510,400 to 2,662,400 bytes, 56 MB of dense weights,
/// a GDN layer's 3 MiB of state on three of four layers and K/V on the fourth, and Qwen3.8's prompt price
/// (qwen38::kPromptPrice).
LayerSizes get_sizes() {
    LayerSizes s;
    s.prompt = {0.66, 0.015};
    for (int64_t l = 0; l < kLayers; ++l) {
        s.expert.push_back(1510400 + (uint64_t) (l % 7) * 192000);
        s.dense.push_back(56ull << 20);
        s.fixed_state.push_back(l % 4 == 3 ? 0 : 3ull << 20);
        s.token_bytes.push_back(l % 4 == 3 ? 1184 : 0);
    }
    return s;
}

/// Gets the profile: every expert, the low numbers of each layer first (a stand-in for routing counts).
std::vector<int32_t> get_ranked_layers() {
    std::vector<int32_t> ranked;
    for (int64_t e = 0; e < kExperts; ++e)
        for (int64_t l = 0; l < kLayers; ++l)
            ranked.push_back((int32_t) l);
    return ranked;
}

/// Gets the problem of a 3060 (12 GB, x4 link) then a 3080 (20 GB, x16) whose engine takes `mem_3060` and `mem_3080`.
/// `links`: the links' probed GB/s (0: unprobed).
SplitProblem get_3060_3080(uint64_t mem_3060, uint64_t mem_3080, const std::vector<double>& links = {3.2, 24.0}) {
    SplitProblem p = make_paged_split_problem(get_sizes(), {mem_3060, mem_3080},
                                              {get_layer_ms(28, 1.78), get_layer_ms(68, 1.71)}, links, 1, 8192);
    p.ranked_layers = get_ranked_layers();
    return p;
}

/// Checks that each card of `plan` holds no more than its room and runs the layers of its cut.
void check_fills(const SplitPlan& plan, int64_t n_layers) {
    CHECK(!plan.fills.empty());
    int64_t lb = 0, held = 0;
    for (size_t i = 0; i < plan.fills.size(); ++i) {
        const SplitFill& f = plan.fills[i];
        CHECK(f.lb == lb);
        CHECK(f.le == (i < plan.cuts.size() ? plan.cuts[i] : n_layers));
        CHECK(f.used <= f.room);
        lb = f.le;
        held += f.held;
    }
    CHECK(held == plan.held);
}

}  // namespace

int main() {
    const char* log = "layer_split_test: ";
    {   // two equal cards with room for everything: every cut holds the whole profile, so the balanced one wins
        SplitProblem p = make_paged_split_problem(get_sizes(), {80 * kGiB, 80 * kGiB}, {1.0, 1.0}, {0, 0}, 1, 8192);
        p.ranked_layers = get_ranked_layers();
        const SplitPlan plan = plan_layer_split(p, log);
        CHECK(plan.cuts == std::vector<int64_t>{24});
        CHECK(plan.held == kLayers * kExperts);
        CHECK(!plan.start_unchecked);
        check_fills(plan, kLayers);
    }
    {   // the 3060 + 3080 with everything they have: the faster, larger 3080 runs most layers, and the 3060 the layers
        // whose experts it holds through a short prompt (measured fastest there: 8 to 12 layers on the 3060)
        const SplitPlan plan = plan_layer_split(get_3060_3080(11 * kGiB, 19 * kGiB), log);
        CHECK(plan.cuts.size() == 1);
        CHECK(plan.cuts[0] >= 8 && plan.cuts[0] <= 12);
        check_fills(plan, kLayers);
        std::printf("3060 x4 (11 GiB) + 3080 x16 (19 GiB): K=%lld, %lld of %lld experts on the cards, %.1f ms\n",
                    (long long) plan.cuts[0], (long long) plan.held, (long long) (kLayers * kExperts), plan.ms);
        // the 3080's memory setting goes down (`set`, step M9): the cut moves so that the 3080 runs
        // fewer layers, or stays
        const SplitPlan less = plan_layer_split(get_3060_3080(11 * kGiB, 9 * kGiB), log);
        CHECK(less.cuts.size() == 1 && less.cuts[0] >= plan.cuts[0]);
        check_fills(less, kLayers);
        std::printf("... with the 3080 at 9 GiB: K=%lld, %lld experts on the cards\n", (long long) less.cuts[0],
                    (long long) less.held);
        // and the 3060's down instead: it runs fewer layers
        const SplitPlan small = plan_layer_split(get_3060_3080(3 * kGiB, 19 * kGiB), log);
        CHECK(small.cuts.size() == 1 && small.cuts[0] <= plan.cuts[0]);
        check_fills(small, kLayers);
        // a cut the 3060 cannot run: the prompt's next best, not the three-layer rule's K=3
        SplitProblem p = get_3060_3080(11 * kGiB, 19 * kGiB);
        p.can_run = [k = plan.cuts[0]](int64_t lb, int64_t le) { return lb > 0 || le != k; };
        const SplitPlan next = plan_layer_split(p, log);
        CHECK(next.cuts.size() == 1 && next.cuts[0] != plan.cuts[0] && next.cuts[0] >= 8 && next.cuts[0] <= 13);
        check_fills(next, kLayers);
    }
    {   // A partial probe must use room shares for both cards, regardless of which link is unknown.
        for (const std::vector<double>& links : {std::vector<double>{0, 24}, {3.2, 0}, {0, 0}}) {
            const SplitPlan fallback = plan_layer_split(get_3060_3080(11 * kGiB, 19 * kGiB, links), log);
            CHECK(fallback.cuts == std::vector<int64_t>{16});
            check_fills(fallback, kLayers);
        }
        // and so must a model that measured no prompt price (DeepSeek V4.1)
        SplitProblem unpriced = get_3060_3080(11 * kGiB, 19 * kGiB);
        unpriced.prompt_price = {};
        CHECK(plan_layer_split(unpriced, log).cuts == std::vector<int64_t>{16});
    }
    {   // a placement the engine cannot start is not chosen; with none startable, the fastest is (without the
        // three-layer retry, which looks only among startable placements), and it says so
        SplitProblem p = get_3060_3080(11 * kGiB, 19 * kGiB);
        const SplitPlan free_pick = plan_layer_split(p, log);
        p.can_start = [&](const std::vector<SplitFill>& f) { return f[1].lb != free_pick.cuts[0]; };
        const SplitPlan gated = plan_layer_split(p, log);
        CHECK(!gated.cuts.empty() && gated.cuts != free_pick.cuts && !gated.start_unchecked);
        // (the prompt's one cut cannot start: the shares by room decide, as with an unprobed link, not the three-layer
        // rule's K=3)
        CHECK(gated.cuts == std::vector<int64_t>{16});
        p.can_start = [](const std::vector<SplitFill>&) { return false; };
        const SplitPlan none = plan_layer_split(p, log);
        CHECK(none.start_unchecked && none.cuts == std::vector<int64_t>{2});
    }
    {   // a pick with a tiny card is searched again with at least three layers per card (#1616): a card so fast that
        // one layer on the other is best
        SplitProblem p = make_paged_split_problem(get_sizes(), {80 * kGiB, 80 * kGiB}, {5.0, 1.0}, {0, 0}, 1, 8192);
        p.ranked_layers = get_ranked_layers();
        const SplitPlan plan = plan_layer_split(p, log);
        CHECK(plan.cuts.size() == 1 && plan.cuts[0] >= strata::program::split_rules::kMinStageLayers);
    }
    {   // A QSA minimum of four layers must not hide the tiny time-only pick from the share retry.
        SplitProblem p = get_3060_3080(11 * kGiB, 15 * kGiB);
        p.can_run = [](int64_t lb, int64_t le) {
            const int64_t qsa = le / 4 - lb / 4;
            return qsa != 0 && qsa != le - lb;
        };
        const SplitPlan plan = plan_layer_split(p, log);
        CHECK(plan.cuts.size() == 1 && plan.cuts[0] >= 8);
        check_fills(plan, kLayers);
        std::printf("... with a QSA layer per card and the 3080 at 15 GiB: K=%lld\n", (long long) plan.cuts[0]);
    }
    {   // No three-layer placement can run: the fallback must price runnable candidates again.
        SplitProblem p = make_paged_split_problem(get_sizes(), {80 * kGiB, 80 * kGiB}, {5.0, 1.0}, {0, 0}, 1, 8192);
        p.can_run = [](int64_t lb, int64_t le) { return le - lb == 1 || le - lb == 47; };
        const SplitPlan plan = plan_layer_split(p, log);
        CHECK(plan.cuts == std::vector<int64_t>{47});
        CHECK(plan.tried == 47);
        CHECK(plan.near_tie.empty());
        check_fills(plan, kLayers);
        p.can_run = [](int64_t, int64_t) { return false; };
        CHECK(plan_layer_split(p, log).cuts.empty());
    }
    {   // A non-tiny first pick and its near tie must both obey the execution limit.
        SplitProblem p = make_paged_split_problem(get_sizes(), {80 * kGiB, 80 * kGiB}, {1.0, 1.2}, {0, 0}, 1, 8192);
        p.can_start = [](const std::vector<SplitFill>& f) { return f[0].le >= 10 && f[0].le <= 38; };
        p.can_run = [](int64_t lb, int64_t le) { return (le - lb) % 4 == 0; };
        p.near_tie_pct = 100;
        const SplitPlan plan = plan_layer_split(p, log);
        CHECK(plan.cuts == std::vector<int64_t>{36});
        CHECK(plan.near_tie == std::vector<int64_t>{32});
        CHECK(plan.tried == 57);
        check_fills(plan, kLayers);
        p.can_start = [](const std::vector<SplitFill>&) { return false; };
        const SplitPlan unchecked = plan_layer_split(p, log);
        CHECK(unchecked.start_unchecked && unchecked.cuts == std::vector<int64_t>{44});
        CHECK(unchecked.near_tie == std::vector<int64_t>{40});
    }
    {   // The memoised search must apply execution limits after the tiny-stage retry too.
        SplitProblem p = make_paged_split_problem(get_sizes(), std::vector<uint64_t>(4, 80 * kGiB),
                                                  {5.0, 1.0, 1.0, 1.0}, std::vector<double>(4, 0), 1, 8192);
        p.can_run = [](int64_t lb, int64_t le) { return (le - lb) % 4 == 0; };
        const SplitPlan plan = plan_layer_split(p, log);
        CHECK(plan.cuts.size() == 3);
        for (const SplitFill& f : plan.fills)
            CHECK(p.can_run(f.lb, f.le));
        check_fills(plan, kLayers);
        p.can_run = [](int64_t lb, int64_t le) { return le - lb == 1 || le - lb == 45; };
        const SplitPlan fallback = plan_layer_split(p, log);
        CHECK((fallback.cuts == std::vector<int64_t>{45, 46, 47}));
        check_fills(fallback, kLayers);
        p.can_run = [](int64_t, int64_t) { return false; };
        CHECK(plan_layer_split(p, log).cuts.empty());
    }
    {   // four equal cards (the memoised search): the balanced placement
        SplitProblem p = make_paged_split_problem(get_sizes(), std::vector<uint64_t>(4, 40 * kGiB),
                                                  std::vector<double>(4, 1.0), std::vector<double>(4, 0), 1, 8192);
        p.ranked_layers = get_ranked_layers();
        p.coverage_curve = true;
        const SplitPlan plan = plan_layer_split(p, log);
        CHECK((plan.cuts == std::vector<int64_t>{12, 24, 36}));
        check_fills(plan, kLayers);
    }
    {   // Cards filled in order: the first one gets every layer that it can hold all experts of, and no more.
        SplitProblem p = get_3060_3080(11 * kGiB, 19 * kGiB);
        p.fills_cards_in_order = true;
        const SplitPlan plan = plan_layer_split(p, log);
        check_fills(plan, kLayers);
        const auto holds_all = [&](int64_t lb, int64_t le) {
            int64_t bytes = 0;
            for (int64_t l = lb; l < le; ++l)
                bytes += kExperts * p.expert_bytes(l);
            return bytes <= p.room(0, lb, le);
        };
        CHECK(plan.cuts.size() == 1 && holds_all(0, plan.cuts[0]) && !holds_all(0, plan.cuts[0] + 1));
        CHECK(plan.fills[0].held == plan.cuts[0] * kExperts);
        p.can_run = [](int64_t lb, int64_t le) { return (le - lb) % 4 == 0; };
        CHECK(plan_layer_split(p, log).cuts == std::vector<int64_t>{plan.cuts[0] / 4 * 4});
        p.can_run = nullptr;
        p.cards.push_back(p.cards[1]);   // more room than the model needs: the last card still gets a layer
        p.room = [](int, int64_t, int64_t) { return (int64_t) (900 * kGiB); };
        CHECK((plan_layer_split(p, log).cuts == std::vector<int64_t>{46, 47}));
        p.room = [](int, int64_t, int64_t) { return (int64_t) 0; };
        CHECK((plan_layer_split(p, log).cuts == std::vector<int64_t>{1, 2}));
        LayerSizes sizes = get_sizes();
        sizes.fills_cards_in_order = true;
        CHECK(make_paged_split_problem(sizes, {kGiB, kGiB}, {1.0, 1.0}, {0, 0}, 1, 0).fills_cards_in_order);
    }
    {   // a sizes table: the dense weights and both kinds of state count
        const LayerSizes s = get_sizes();
        CHECK(s.get_range_bytes(0, 4, 0, 0) == 4 * (56ull << 20));
        CHECK(s.get_range_bytes(0, 4, 2, 10) == 4 * (56ull << 20) + 2 * (3 * (3ull << 20) + 10 * 1184));
    }
    {   // Preserve stage order when one host link is slower and another could not be measured.
        const SplitProblem p = make_paged_split_problem(get_sizes(), {kGiB, 2 * kGiB, 3 * kGiB},
                                                        {3.0, 1.0, 2.0}, {1.6, 24.0, 0}, 1, 8192);
        CHECK(p.cards.size() == 3);
        CHECK(p.cards[0].layer_ms == 3.0 && p.cards[1].layer_ms == 1.0 && p.cards[2].layer_ms == 2.0);
        CHECK(p.cards[0].link_gbps == 1.6 && p.cards[2].link_gbps == 0);
        CHECK(p.cards[0].miss_scale > p.cards[1].miss_scale);
        CHECK(p.cards[1].miss_scale == 1.0 && p.cards[2].miss_scale == 1.0);
        CHECK(p.room(2, 0, 4) - p.room(0, 0, 4) == 2 * (int64_t) kGiB);
    }
    {   // one card: nothing to plan
        const SplitProblem p = make_paged_split_problem(get_sizes(), {80 * kGiB}, {1.0}, {0}, 1, 8192);
        CHECK(plan_layer_split(p, log).cuts.empty());
    }
    if (failed == 0) std::printf("layer_split_test: all passed\n");
    return failed == 0 ? 0 : 1;
}
