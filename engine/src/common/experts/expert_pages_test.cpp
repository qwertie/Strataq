// src/common/experts/expert_pages_test.cpp - two pools that share a model's experts, as those of a GPU and of one that
// lends it experts do (ExpertPages::Hooks::is_elsewhere): whatever they evict, claim and refill, no expert is in both.
#include "strata/common/experts/expert_pages.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::core;

namespace {
int checks = 0;
void check(bool value, const char* description) {
    ++checks;
    if (!value) {
        std::fprintf(stderr, "FAIL: %s\n", description);
        std::exit(1);
    }
}

constexpr uint64_t kPage = 16384;
constexpr int64_t kExperts = 12;   ///< of one layer, a page each

/// A pool in RAM of `pages` pages that wants the experts [first, last).
struct Pool {
    ExpertPages experts;

    Pool(int first, int last, uint64_t pages) {
        ChunkMemory memory;
        memory.alloc = [](uint64_t n) { return new uint8_t[(size_t) n]; };
        memory.free = [](uint8_t* p) { delete[] p; };
        memory.copy = [](uint8_t* to, const uint8_t* from, uint64_t n) {
            std::memcpy(to, from, (size_t) n);
            return true;
        };
        StateLayout layout;
        layout.add(RegionKind::fixed, 1, 1, 1, "Nothing");
        PagePoolConfig config;
        config.page_bytes = kPage;
        config.chunk_bytes = pages * kPage;
        config.hysteresis = 0;
        std::vector<ExpertKey> ranking;
        for (int e = first; e < last; ++e)
            ranking.push_back({0, e});
        std::string err;
        check(experts.open(std::move(memory), pages * kPage, layout, config, {kPage}, kExperts, kExperts, ranking, {}, err),
              "the pool opens");
        experts.set_ranking(ranking, kExperts);   // (a pool without a cache wants experts from here on)
    }
    bool holds(int expert) const { return experts.pool().find_expert({0, expert}) != no_page; }
    void refill() {
        std::string err;
        for (uint64_t wait_ms = 0; experts.refill(1, wait_ms, err) > 0;) {
        }
        check(err.empty(), "a refill works");
    }
    int count() const {
        int n = 0;
        for (int e = 0; e < kExperts; ++e)
            n += holds(e);
        return n;
    }
};

/// Gives each pool's hooks, by which it knows what the other holds.
void connect(Pool& a, Pool& b) {
    for (auto [pool, other] : {std::pair{&a, &b}, std::pair{&b, &a}}) {
        ExpertPages::Hooks hooks;
        hooks.load = [](const ExpertKey*, const int32_t*, size_t, std::string&) { return true; };
        hooks.queue = hooks.load;
        hooks.moved = [](ExpertKey, int32_t) {};
        hooks.is_elsewhere = [other](ExpertKey key) { return other->holds(key.expert); };
        pool->experts.set_hooks(std::move(hooks));
    }
}

void check_disjoint(const Pool& a, const Pool& b, const char* when) {
    for (int e = 0; e < kExperts; ++e)
        check(!a.holds(e) || !b.holds(e), when);
}
}  // namespace

int main() {
    Pool main(0, 5, 6), lender(6, 10, 4);
    connect(main, lender);
    std::vector<ExpertPages::Claim> claims;
    std::string err;

    // at the start-up fill, the GPU takes in an expert that the lender has not loaded yet
    main.refill();
    check(main.count() == 5 && main.experts.claim({-1, -1}, {0, 6}, claims), "a free page takes an expert");
    check(main.experts.land(claims, err) == 1, "it lands");
    lender.refill();
    check(lender.count() == 3 && !lender.holds(6), "the lender's fill leaves out the expert that the GPU holds");
    check_disjoint(main, lender, "after the start-up fill");
    check(!lender.experts.is_refill_wanted(), "the fill ends without it");

    // a prompt's buffers evict experts, the lender takes one in, and the refill brings back the others
    PoolLend lend;
    check(main.experts.lend(2 * kPage, lend) != nullptr && lend.experts_evicted == 2, "a prompt borrows two pages");
    int gone = -1;
    for (int e = 0; e < 5; ++e)
        if (!main.holds(e))
            gone = e;
    check(gone >= 0, "a ranked expert left");
    claims.clear();
    check(lender.experts.claim({-1, -1}, {0, gone}, claims), "the lender claims it");
    check(lender.experts.land(claims, err, true) == 1 && lender.experts.is_landing(), "its copy is under way");
    main.experts.give_back();
    main.refill();
    check(!main.holds(gone), "the refill leaves out an expert whose copy to the lender is under way");
    lender.experts.finish_landing();
    check_disjoint(main, lender, "after the refill");

    // and neither claims what the other has
    claims.clear();
    check(!main.experts.claim({-1, -1}, {0, gone}, claims) && !main.experts.claim({0, 1}, {0, 7}, claims) &&
              claims.empty() && main.experts.admit(0, 8) == kNotResident,
          "an expert that is elsewhere cannot be claimed or admitted");
    check(main.experts.replace({-1, -1}, {0, 10}, err) == 1 && main.holds(10), "another one can");
    std::printf("expert_pages_test: %d checks passed\n", checks);
    return 0;
}
