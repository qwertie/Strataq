// src/core/gfx12_extra_test.cpp - the gfx12 extra defaults (gfx12_extra.hpp) and their off switches (no GPU needed).
#include "strata/base/settings.hpp"
#include "strata/core/arch_defaults.hpp"
#include "strata/core/gfx12_chunk.hpp"
#include "strata/core/gfx12_extra.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)
static void unset(const char* k) { strata::settings().unset(k); }
static void put(const char* k, const char* v) { strata::settings().set(k, v); }
static bool has(const std::vector<std::pair<std::string, std::string>>& t, const char* k, const char* v) {
    for (const auto& kv : t) if (kv.first == k && kv.second == v) return true;
    return false;
}

int main() {
    using namespace strata::core;
    unset("gfx12-defaults");
    unset("defaults");
    unset("head-mix-multi");
    // the exact extra: gfx12 only
    CHECK(has(gfx12_exact_extra_env("gfx1201"), "head-mix-multi", "1"));
    CHECK(has(gfx12_exact_extra_env("gfx1200:xnack-"), "head-mix-multi", "1"));
    for (const char* other : {"gfx1100", "gfx1151", "gfx1030", "gfx906", "gfx1010", "", "gfx12010"}) CHECK(gfx12_exact_extra_env(other).empty());
    CHECK(gfx12_exact_extra_env(nullptr).empty());
    // the off switches
    put("gfx12-defaults", "0");
    CHECK(gfx12_exact_extra_env("gfx1201").empty());
    unset("gfx12-defaults");
    CHECK(gfx12_exact_extra_env("gfx1201", true).empty());     // STRATA_DEFAULTS=026
    CHECK(!gfx12_exact_extra_env("gfx1201", false).empty());
    // apply: sets it, keeps a value the user set, does nothing off gfx12 or with the switch off
    apply_arch_defaults("gfx1201", false);
    CHECK(std::getenv("STRATA_HEAD_MIX_MULTI") != nullptr && std::string(std::getenv("STRATA_HEAD_MIX_MULTI")) == "1");
    unset("head-mix-multi");
    put("head-mix-multi", "0");
    apply_arch_defaults("gfx1201", false);
    CHECK(std::string(std::getenv("STRATA_HEAD_MIX_MULTI")) == "0");
    unset("head-mix-multi");
    apply_arch_defaults("gfx1100", false);
    CHECK(std::getenv("STRATA_HEAD_MIX_MULTI") == nullptr);
    put("gfx12-defaults", "0");
    apply_arch_defaults("gfx1201", false);
    CHECK(std::getenv("STRATA_HEAD_MIX_MULTI") == nullptr);
    // the value-changing default (separate commit): gfx12 only, the same off switches, and the user's own setting wins
    unset("gfx12-defaults"); unset("select-wmma"); unset("select-alt-min-tokens");
    CHECK(has(gfx12_value_changing_env("gfx1201", false), "select-wmma", "1"));
    CHECK(has(gfx12_value_changing_env("gfx1201", false), "select-alt-min-tokens", "28672"));
    CHECK(gfx12_value_changing_env("gfx1201", true).empty());
    for (const char* other : {"gfx1100", "gfx1151", "gfx1030", "gfx906", "", "gfx12010"}) CHECK(gfx12_value_changing_env(other, false).empty());
    apply_arch_defaults("gfx1201", false);
    CHECK(std::getenv("STRATA_SELECT_WMMA") != nullptr && std::string(std::getenv("STRATA_SELECT_WMMA")) == "1");
    CHECK(std::getenv("STRATA_SELECT_ALT_MIN_TOKENS") != nullptr && std::string(std::getenv("STRATA_SELECT_ALT_MIN_TOKENS")) == "28672");
    unset("select-wmma"); unset("select-alt-min-tokens");
    put("select-wmma", "0");   // the off switch
    apply_arch_defaults("gfx1201", false);
    CHECK(std::string(std::getenv("STRATA_SELECT_WMMA")) == "0");
    unset("select-wmma"); unset("select-alt-min-tokens");
    apply_arch_defaults("gfx1100", false);
    CHECK(std::getenv("STRATA_SELECT_WMMA") == nullptr);
    // STRATA_MMQ_KQ (the K-quant experts' prompt products on MMQ): Linux gfx12 only, the same off switches, the user's own value wins
    unset("gfx12-defaults"); unset("defaults"); unset("mmq-kq");
#if defined(_WIN32)
    CHECK(!has(gfx12_value_changing_env("gfx1201", false), "mmq-kq", "1"));
#else
    CHECK(has(gfx12_value_changing_env("gfx1201", false), "mmq-kq", "1"));
    CHECK(has(gfx12_value_changing_env("gfx1200:xnack-", false), "mmq-kq", "1"));
    for (const char* other : {"gfx1100", "gfx1151", "gfx1030", "gfx906", "", "gfx12010"}) CHECK(!has(gfx12_value_changing_env(other, false), "mmq-kq", "1"));
    CHECK(!has(gfx12_value_changing_env("gfx1201", true), "mmq-kq", "1"));     // STRATA_DEFAULTS=026
    apply_arch_defaults("gfx1201", false);
    CHECK(std::getenv("STRATA_MMQ_KQ") != nullptr && std::string(std::getenv("STRATA_MMQ_KQ")) == "1");
    unset("mmq-kq"); unset("select-wmma"); unset("select-alt-min-tokens");
    put("mmq-kq", "0");                                                           // the off switch
    apply_arch_defaults("gfx1201", false);
    CHECK(std::string(std::getenv("STRATA_MMQ_KQ")) == "0");
    unset("mmq-kq"); unset("select-wmma"); unset("select-alt-min-tokens");
    apply_arch_defaults("gfx1100", false);
    CHECK(std::getenv("STRATA_MMQ_KQ") == nullptr);
    put("gfx12-defaults", "0");
    apply_arch_defaults("gfx1201", false);
    CHECK(std::getenv("STRATA_MMQ_KQ") == nullptr);
    unset("gfx12-defaults");
#endif
    unset("select-wmma"); unset("select-alt-min-tokens");
    put("gfx12-defaults", "0");
    apply_arch_defaults("gfx1201", false);
    CHECK(std::getenv("STRATA_SELECT_WMMA") == nullptr && std::getenv("STRATA_SELECT_ALT_MIN_TOKENS") == nullptr);
    // the gfx12 prompt-chunk ceiling of a bare --prefill auto (gfx12_chunk.hpp): 32768 by default, 16384 with STRATA_GFX12_CHUNK=16, none with =0,
    // and the RAM guard steps 32768 -> 16384 -> 8192
    CHECK(gfx12_chunk_ceiling(32) == 32768);
    CHECK(gfx12_chunk_ceiling(1) == 32768);
    CHECK(gfx12_chunk_ceiling(16) == 16384);
    CHECK(gfx12_chunk_ceiling(0) == 0);
    CHECK(gfx12_chunk_step_down(32768) == 16384);
    CHECK(gfx12_chunk_step_down(16384) == 8192);
    CHECK(gfx12_chunk_step_down(12288) == 8192);
    if (fails == 0) std::printf("gfx12_extra_test: OK\n");
    return fails == 0 ? 0 : 1;
}
