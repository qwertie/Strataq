// The expert skips' rule (mark_expert_skips): no GPU, no model.
#include <cstdio>

#include "strata/common/experts/expert_skips.hpp"

using strata::core::ExpertSkips;

static int failed = 0;
#define CHECK(x) \
    do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

namespace {
// experts 0-9 on the GPU, 10 and up missing from it, 12 and up only on the SSD
bool is_missing(int32_t e) { return e >= 10; }
bool is_read_from_ssd(int32_t e) { return e >= 12; }

/// Runs mark_expert_skips over `n_tok` tokens of `k` picks laid out `stride` apart, from experts 0-63.
int mark(const int32_t* ids, const float* w, bool by_weight, int n_tok, int k, int stride, ExpertSkips s, bool* skip) {
    return strata::core::mark_expert_skips(ids, w, by_weight, n_tok, k, stride, 64, s, is_missing, is_read_from_ssd,
                                           skip);
}
}  // namespace

int main() {
    bool skip[16];
    {   // one token ranked by order: skip 2 makes the last 2 minor, so missing 11 and 12 go, 13 (the best) stays
        const int32_t ids[4] = {13, 1, 11, 12};
        CHECK(mark(ids, nullptr, false, 1, 4, 4, {.skip = 2}, skip) == 2);
        CHECK(!skip[0] && !skip[1] && skip[2] && skip[3]);
        CHECK(mark(ids, nullptr, false, 1, 4, 4, {}, skip) == 0);   // off
        CHECK(!skip[0] && !skip[1] && !skip[2] && !skip[3]);
        CHECK(mark(ids, nullptr, false, 1, 4, 4, {.skip = 4}, skip) == 3);   // every missing one
    }
    {   // a window: 11 ranks low for token 0 but high for token 1, so it stays for both; 12 is low for both
        const int32_t ids[6] = {1, 2, 11, 11, 12, 2};
        CHECK(mark(ids, nullptr, false, 2, 3, 3, {.skip = 2}, skip) == 1);
        CHECK(!skip[2] && !skip[3] && skip[4]);
    }
    {   // ranked by weight, rows 4 apart with 3 entries each: 11 ranks 2 for token 0 but 1 for token 1 (a tie with 13
        // that the earlier entry wins), so only 13 goes
        const int32_t ids[8] = {11, 12, 1, -1, 11, 13, 14, -1};
        const float w[8] = {0.1f, 0.5f, 0.4f, 0.0f, 0.2f, 0.2f, 0.6f, 0.0f};
        CHECK(mark(ids, w, true, 2, 3, 4, {.skip = 1}, skip) == 1);
        CHECK(!skip[0] && !skip[1] && !skip[2] && !skip[4] && skip[5] && !skip[6]);
    }
    {   // an id outside the model's experts is never marked
        const int32_t ids[2] = {1, 70};
        CHECK(mark(ids, nullptr, false, 1, 2, 2, {.skip = 1}, skip) == 0);
    }
    {   // by weight share: 12 has 4% of its token's weight, 11 has 6%
        const int32_t ids[4] = {13, 1, 11, 12};
        const float w[4] = {0.6f, 0.3f, 0.06f, 0.04f};
        CHECK(mark(ids, w, true, 1, 4, 4, {.drop_pct = 5}, skip) == 1);
        CHECK(!skip[2] && skip[3]);
        CHECK(mark(ids, nullptr, false, 1, 4, 4, {.drop_pct = 50}, skip) == 0);   // no weights: nothing is light
        // either rule makes a pick minor: 11 is light at 7%, 12 is the last pick
        CHECK(mark(ids, w, true, 1, 4, 4, {.skip = 1, .drop_pct = 7}, skip) == 2);
        CHECK(!skip[0] && skip[2] && skip[3]);
    }
    {   // 11 is light for token 0 but heavy for token 1, so it stays for both
        const int32_t ids[6] = {1, 11, 12, 11, 2, 12};
        const float w[6] = {0.9f, 0.05f, 0.05f, 0.5f, 0.45f, 0.05f};
        CHECK(mark(ids, w, true, 2, 3, 3, {.drop_pct = 10}, skip) == 1);
        CHECK(!skip[1] && skip[2] && !skip[3] && skip[5]);
    }
    {   // from the SSD only: disk_skip 2 makes the last 2 minor, but 11 is in RAM, so only 12 goes
        const int32_t ids[4] = {13, 1, 11, 12};
        CHECK(mark(ids, nullptr, false, 1, 4, 4, {.disk_skip = 2}, skip) == 1);
        CHECK(!skip[2] && skip[3]);
        // a token that ranks 12 high keeps it for the window
        const int32_t two[8] = {13, 1, 11, 12, 12, 1, 2, 3};
        CHECK(mark(two, nullptr, false, 2, 4, 4, {.disk_skip = 2}, skip) == 0);
        // an expert the GPU holds stays, even where the RAM does not hold it
        const int32_t held[4] = {13, 11, 1, 12};
        CHECK(strata::core::mark_expert_skips(held, nullptr, false, 1, 4, 4, 64, {.disk_skip = 2}, is_missing,
                                              [](int32_t) { return true; }, skip) == 1);
        CHECK(!skip[2] && skip[3]);
    }
    {   // the rules combine per token: token 0 may go without 12 by weight, token 1 by the SSD rule, so it goes
        const int32_t ids[8] = {12, 1, 2, 3, 1, 2, 12, 3};
        const float w[8] = {0.01f, 0.5f, 0.3f, 0.19f, 0.4f, 0.3f, 0.2f, 0.1f};
        CHECK(mark(ids, w, false, 2, 4, 4, {.drop_pct = 5, .disk_skip = 2}, skip) == 1);
        CHECK(skip[0] && skip[6] && !skip[7]);
    }
    {   // a claim keeps an expert for every token, asked once per expert: 12 is claimed, 11 is not
        const int32_t ids[8] = {13, 1, 11, 12, 1, 2, 12, 11};
        int asked = 0;
        const auto claim_12 = [&](int32_t e) {
            ++asked;
            return e == 12;
        };
        CHECK(strata::core::mark_expert_skips(ids, nullptr, false, 2, 4, 4, 64, {.skip = 2}, is_missing,
                                              is_read_from_ssd, skip, claim_12) == 1);
        CHECK(asked == 2 && skip[2] && !skip[3] && !skip[6] && skip[7]);
        asked = 0;   // off: nothing is about to be marked, so nothing is asked
        CHECK(strata::core::mark_expert_skips(ids, nullptr, false, 2, 4, 4, 64, {}, is_missing, is_read_from_ssd,
                                              skip, claim_12) == 0);
        CHECK(asked == 0);
    }
    {   // --expert-skip-hack's count: N as given, -R the picks after each token's top R (as --route-tail-skip R)
        using strata::core::get_expert_skip_count;
        CHECK(get_expert_skip_count(3, 10) == 3 && get_expert_skip_count(0, 10) == 0);
        CHECK(get_expert_skip_count(-9, 10) == 1 && get_expert_skip_count(-7, 10) == 3);
        CHECK(get_expert_skip_count(-10, 10) == 0 && get_expert_skip_count(-12, 6) == 0);
    }
    if (failed == 0)
        std::printf("expert_skips_test: ok\n");
    return failed == 0 ? 0 : 1;
}
