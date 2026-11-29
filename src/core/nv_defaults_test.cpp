// src/core/nv_defaults_test.cpp - the NVIDIA per-architecture default tables (no GPU needed): the sm_121 (GB10, DGX Spark) table, its
// two off switches, and that no other card's table changed.
#include "strata/base/settings.hpp"
#include "strata/core/nv_chunk.hpp"
#include "strata/core/nv_defaults.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

/// Sets or removes setting `name` where the engine reads it.
static void set_env(const char* name, const char* value) { strata::settings().set(name, value); }
static void unset_env(const char* name) { strata::settings().unset(name); }

static const std::string* find(const std::vector<std::pair<std::string, std::string>>& t, const char* k) {
    for (const auto& kv : t)
        if (kv.first == k) return &kv.second;
    return nullptr;
}

int main() {
    using namespace strata::core;
    unset_env("sm121-perf");
    unset_env("sm86-perf");
    unset_env("sm60-perf");
    unset_env("emulate-cc");
    // GB10 (12.1): the five measured switches, and nothing else
    {
        const auto t = nv_default_env(12, 1, false);
        CHECK(t.size() == 5);
        CHECK(find(t, "pf-fused") && *find(t, "pf-fused") == "1");
        CHECK(find(t, "prefill-nvfp4") && *find(t, "prefill-nvfp4") == "w4a4");
        CHECK(find(t, "hc-upmix") && *find(t, "hc-upmix") == "1");
        CHECK(find(t, "side-mixer") && *find(t, "side-mixer") == "2");
        CHECK(find(t, "spec-cost") && *find(t, "spec-cost") == "1");
    }
    // STRATA_DEFAULTS=026 (the 0.2.7 master switch; the sm_121 table is newer than 0.2.6) empties it
    CHECK(nv_default_env(12, 1, true).empty());
    // STRATA_SM121_PERF=0 empties it; any other value keeps it
    set_env("sm121-perf", "0");
    CHECK(nv_default_env(12, 1, false).empty());
    set_env("sm121-perf", "1");
    CHECK(nv_default_env(12, 1, false).size() == 5);
    unset_env("sm121-perf");
    // the other cards: sm_120 (RTX 50) and sm_100 get nothing from this file; the sm_86 / sm_60 tables are unchanged by the flag
    CHECK(nv_default_env(12, 0, false).empty());
    CHECK(nv_default_env(10, 0, false).empty());
    CHECK(nv_default_env(8, 9, false).empty());
    CHECK(nv_default_env(7, 5, false).empty());
    {
        const auto a = nv_default_env(8, 6, false), b = nv_default_env(8, 6, true);
        CHECK(!a.empty() && a == b);               // STRATA_DEFAULTS=026 does not touch the 2026-10 sm_86 table
        const auto p = nv_default_env(6, 0, false), q = nv_default_env(6, 0, true);
        CHECK(!p.empty() && p == q);
        CHECK(!find(a, "pf-fused") && !find(p, "pf-fused"));
    }
    // round 0212: STRATA_MMQ_KQ=1 is a default for compute capability 8.0+ (owner yes 11-03), with its own off switches
    unset_env("nv-kq-default");
    CHECK(kNvKqDefaultOn);
    for (int major : {8, 9, 10, 12}) CHECK(nv_kq_default_env(major, 0, false).size() == 1);   // on without any switch
    set_env("nv-kq-default", "1");
    for (int major : {8, 9, 10, 12}) {
        const auto k = nv_kq_default_env(major, 0, false);
        CHECK(k.size() == 1 && find(k, "mmq-kq") && *find(k, "mmq-kq") == "1");
    }
    CHECK(nv_kq_default_env(7, 5, false).empty());     // Turing / Volta / Pascal keep the FP16 prompt path
    CHECK(nv_kq_default_env(6, 0, false).empty());
    CHECK(nv_kq_default_env(12, 0, true).empty());     // STRATA_DEFAULTS=026
    set_env("nv-kq-default", "0");
    CHECK(nv_kq_default_env(12, 0, false).empty());    // its own off switch
    unset_env("nv-kq-default");
    // the other tables are unchanged by it
    CHECK(nv_default_env(12, 0, false).empty());
    // round 0212: the NVIDIA prompt-chunk ceiling of a bare `--prefill auto` (nv_chunk.hpp)
    CHECK(nv_chunk_ceiling(32, false) == 32768);
    CHECK(nv_chunk_ceiling(1, false) == 32768);
    CHECK(nv_chunk_ceiling(16, false) == 16384);
    CHECK(nv_chunk_ceiling(0, false) == 0);          // STRATA_NV_CHUNK=0 keeps 8192
    CHECK(nv_chunk_ceiling(32, true) == 0);          // STRATA_DEFAULTS=026 keeps 8192
    CHECK(nv_chunk_ceiling(16, true) == 0);
    CHECK(!nv_chunk_card_ok(7) && !nv_chunk_card_ok(6) && nv_chunk_card_ok(8) && nv_chunk_card_ok(12));   // Volta / Turing / Pascal keep 8192
    CHECK(nv_chunk_step_down(32768) == 16384 && nv_chunk_step_down(16384) == 8192 && nv_chunk_step_down(8192) == 8192);
    // the one-argument form reads STRATA_DEFAULTS
    set_env("defaults", "026");
    CHECK(nv_default_env(12, 1).empty());
    unset_env("defaults");
    if (fails == 0) std::printf("nv_defaults_test: ok\n");
    return fails == 0 ? 0 : 1;
}
