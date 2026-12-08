// src/core/nv_defaults_test.cpp - the NVIDIA per-architecture defaults (no GPU needed): which cards get a table,
// and the K-quant prompt default with its off switches.
#include "strata/base/settings.hpp"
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
    unset_env("sm86-perf");
    unset_env("sm60-perf");
    unset_env("emulate-cc");
    // only sm_86 and sm_60 have a table
    CHECK(nv_default_env(12, 1).empty());
    CHECK(nv_default_env(12, 0).empty());
    CHECK(nv_default_env(10, 0).empty());
    CHECK(nv_default_env(8, 9).empty());
    CHECK(nv_default_env(7, 5).empty());
    const auto sm86 = nv_default_env(8, 6);
    CHECK(sm86.size() == 7);
    CHECK(find(sm86, "pf-fused") && *find(sm86, "pf-fused") == "1");
    set_env("sm86-perf", "0");
    CHECK(nv_default_env(8, 6).empty());
    unset_env("sm86-perf");
    CHECK(!nv_default_env(6, 0).empty());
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
    CHECK(nv_default_env(12, 0).empty());
    if (fails == 0) std::printf("nv_defaults_test: ok\n");
    return fails == 0 ? 0 : 1;
}
