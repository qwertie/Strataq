// src/core/arch_defaults_test.cpp - the per-architecture default table (no GPU needed).
#include "strata/base/settings.hpp"
#include "strata/core/arch_defaults.hpp"
#include "strata/base/gpu/gfx12_platform_defaults.hpp"
#include "strata/base/gpu/sm120_series.hpp"
#include "strata/core/pcie_share_rule.hpp"
#include "strata/core/spill_gate.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

/// Sets or removes setting `name` where the engine reads it.
static void set_env(const char* name, const char* value) { strata::settings().set(name, value); }
static void unset_env(const char* name) { strata::settings().unset(name); }
/// Gets what the environment holds for setting `name` (nullptr: nothing).
static const char* env_of(const char* name) { return std::getenv(strata::get_variable_name(name).c_str()); }

int main() {
    using namespace strata::core;
    // 0.2.10 (STRIX-TDR): the helper-thread launch, Windows gfx1151 only
    unset_env("gfx1151-defaults");
    CHECK(launch_default_env("gfx1151", true).size() == 1 && launch_default_env("gfx1151", true)[0].first == "verify-async-launch");
    CHECK(launch_default_env("gfx1151:sramecc-:xnack-", true).size() == 1);
    CHECK(launch_default_env("gfx1151", false).empty());
    CHECK(launch_default_env("gfx1201", true).empty());
    CHECK(launch_default_env("", true).empty());
    set_env("gfx1151-defaults", "0");
    CHECK(launch_default_env("gfx1151", true).empty());
    unset_env("gfx1151-defaults");
    // other architectures (and CUDA, which passes an empty name): nothing
    CHECK(arch_default_env("gfx1100").empty());
    CHECK(arch_default_env("gfx1150").empty());
    CHECK(arch_default_env("gfx1152").empty());
    CHECK(arch_default_env("gfx11510").empty());   // not a prefix match
    CHECK(arch_default_env("").empty());
    CHECK(arch_default_env(nullptr).empty());
    // gfx1151, plain and with its feature suffix: the table, and no bit-changing switch in it
    for (const char* a : {"gfx1151", "gfx1151:sramecc-:xnack-"}) {
        const auto t = arch_default_env(a);
        CHECK(t.size() >= 10);
        for (const auto& kv : t) {
            CHECK(strata::is_setting_name(kv.first));
            for (const char* bits : {"pf-gemm", "pf-fused", "hc-upmix", "pa-fast", "hip-wmma",
                                     "select-wmma", "hc-q8"})
                CHECK(kv.first != bits);
        }
    }
    // 0.2.7: STRATA_SH_STREAM.  Windows gfx1151 leaves the shared-expert fork off (it measured slower there, same ids); Linux gfx1151,
    // the 026 master switch and every other architecture are unchanged.  Pure rule: the platform is an argument.
    {
        auto find = [](const std::vector<std::pair<std::string, std::string>>& t, const char* k) -> const std::string* {
            for (const auto& kv : t) if (kv.first == k) return &kv.second;
            return static_cast<const std::string*>(nullptr);
        };
        for (const char* a : {"gfx1151", "gfx1151:sramecc-:xnack-"}) {
            const auto lin = arch_default_env(a, false);
            const auto win = arch_default_env(a, true);
            const std::string* l = find(lin, "sh-stream");
            CHECK(l != nullptr && *l == "1");                      // Linux gfx1151: unchanged, the fork is on
            CHECK(find(win, "sh-stream") == nullptr);       // Windows gfx1151: not in the table, so the HIP default (off) applies
            CHECK(win.size() == lin.size() + 1);                   // Windows loses SH_STREAM and gains the two round-0215 decode switches
            CHECK(find(win, "small-unr") != nullptr && *find(win, "small-unr") == "3" && find(lin, "small-unr") == nullptr);
            CHECK(find(win, "gr-q8-pfs") != nullptr && *find(win, "gr-q8-pfs") == "1" && find(lin, "gr-q8-pfs") == nullptr);
            for (const auto& kv : win) {
                if (kv.first == "small-unr" || kv.first == "gr-q8-pfs") continue;
                CHECK(find(lin, kv.first.c_str()) != nullptr && *find(lin, kv.first.c_str()) == kv.second);
            }
        }
        // other architectures: the platform changes nothing
        for (const char* a : {"gfx1100", "gfx1030", "gfx1103", "gfx1150", "gfx1152", "gfx1201", "gfx1200", ""}) {
            CHECK(arch_default_env(a, true) == arch_default_env(a, false));
        }
        CHECK(arch_default_env(nullptr, true).empty());
        // the build's own platform answers like the explicit form
#if defined(_WIN32)
        CHECK(arch_default_env("gfx1151") == arch_default_env("gfx1151", true));
        CHECK(find(arch_default_env("gfx1151"), "sh-stream") == nullptr);
#else
        CHECK(arch_default_env("gfx1151") == arch_default_env("gfx1151", false));
        CHECK(find(arch_default_env("gfx1151"), "sh-stream") != nullptr);
#endif
        // applying the table: an explicit STRATA_SH_STREAM=1 stays 1, an explicit 0 stays 0, and the Windows table does not set it
        unset_env("qfuse");
        set_env("sh-stream", "1");
        apply_arch_defaults("gfx1151");
        CHECK(std::getenv("STRATA_SH_STREAM") != nullptr && std::string(std::getenv("STRATA_SH_STREAM")) == "1");
        set_env("sh-stream", "0");
        apply_arch_defaults("gfx1151");
        CHECK(std::string(std::getenv("STRATA_SH_STREAM")) == "0");
        unset_env("sh-stream");
        unset_env("qfuse");
        const auto applied = apply_arch_defaults("gfx1151");
        bool sh_set = false;
        for (const auto& n : applied) sh_set = sh_set || n == "sh-stream";
#if defined(_WIN32)
        CHECK(!sh_set);
        CHECK(std::getenv("STRATA_SH_STREAM") == nullptr || std::string(std::getenv("STRATA_SH_STREAM")).empty());
#else
        CHECK(sh_set);
        CHECK(std::getenv("STRATA_SH_STREAM") != nullptr && std::string(std::getenv("STRATA_SH_STREAM")) == "1");
#endif
        unset_env("sh-stream");
        unset_env("qfuse");
        unset_env("tsum");
    }
    // the CPU prefill share is a default of every AMD card (the caller adds single card / experts missing)
    unset_env("gfx12-defaults");
    for (const char* a : {"gfx1201", "gfx1200", "gfx1201:sramecc-:xnack-", "gfx1151", "gfx1150", "gfx1103", "gfx1100",
                          "gfx1030", "gfx90a", ""}) {
        CHECK(amd_prefill_share_default(a));
    }
    set_env("gfx12-defaults", "0");   // gfx12's own switch, which leaves the others on
    CHECK(!amd_prefill_share_default("gfx1201") && amd_prefill_share_default("gfx1151"));
    unset_env("gfx12-defaults");
    // gfx12: the four prompt switches and seven bit-identical decode switches, no bit-changing one
    unset_env("gfx12-defaults");
    for (const char* a : {"gfx1200", "gfx1201", "gfx1201:sramecc-:xnack-"}) {
        const auto t = arch_default_env(a);
        CHECK(t.size() == 11);
        bool attn_lane = false, attn_merge = false, tsum = false, expdec = false;
        for (const auto& kv : t) {
            if (kv.first == "attn-lanecell") attn_lane = kv.second == "1";
            if (kv.first == "attn-merge-v2") attn_merge = kv.second == "1";
            if (kv.first == "tsum") tsum = kv.second == "1";
            if (kv.first == "expdec") expdec = kv.second == "1";
        }
        CHECK(attn_lane && attn_merge && tsum && expdec);   // the 0.2.7 R9700 decode measurement, bit-identical
        for (const auto& kv : t) CHECK(kv.first != "hcd-exact");
        for (const auto& kv : t) {
            CHECK(kv.first != "q8-packed" && kv.first != "sh-stream" && kv.first != "pf-gemm" &&
                  kv.first != "pf-fused");
        }
    }
    CHECK(arch_default_env("gfx12010").empty());
    set_env("gfx12-defaults", "0");
    CHECK(arch_default_env("gfx1201").empty());
    unset_env("gfx12-defaults");
    // a user's setting wins, whatever it is; the rest are set
    set_env("tsum", "0");
    unset_env("qfuse");
    const auto set = apply_arch_defaults("gfx1151");
    CHECK(std::getenv("STRATA_TSUM") != nullptr && std::string(std::getenv("STRATA_TSUM")) == "0");
    CHECK(std::getenv("STRATA_QFUSE") != nullptr && std::string(std::getenv("STRATA_QFUSE")) == "1");
    for (const auto& n : set) CHECK(n != "tsum");
    // the opt-out
    set_env("gfx1151-defaults", "0");
    CHECK(arch_default_env("gfx1151").empty());
    CHECK(apply_arch_defaults("gfx1151").empty());
    // the two approved gfx12 prompt defaults (WMMA attention, Q2_0 fused experts): on for Linux, off for Windows
    CHECK(gfx12_prompt_defaults_on(false));
    CHECK(!gfx12_prompt_defaults_on(true));
#if defined(_WIN32)
    CHECK(!kGfx12PromptDefaultsOn);
#else
    CHECK(kGfx12PromptDefaultsOn);
#endif
    // 153-igpu: the matrix-core prompt set of the integrated Radeons, chosen by the UMA flag AND the architecture.
    // Mock device properties: {gcnArchName, integrated}.
    struct Mock { const char* name; const char* gcn; bool integrated; bool expect_on; };
    const Mock mocks[] = {
        {"Radeon 780M (Phoenix, UMA)",          "gfx1103",                 true,  true},
        {"Radeon 780M with feature suffix",     "gfx1103:sramecc-:xnack-", true,  true},
        {"Radeon 890M (Strix Point, UMA)",      "gfx1150",                 true,  true},
        {"Radeon 8060S (Strix Halo, UMA)",      "gfx1151",                 true,  true},
        {"RX 7900 XTX (dGPU)",                  "gfx1100",                 false, false},
        {"RX 7800 XT (dGPU)",                   "gfx1101",                 false, false},
        {"R9700 (dGPU)",                        "gfx1201",                 false, false},
        {"RX 9060 (dGPU)",                      "gfx1200",                 false, false},
        {"RX 6800 (dGPU)",                      "gfx1030",                 false, false},
        {"a gfx1103 reported as a discrete card", "gfx1103",               false, false},
        {"a gfx1151 reported as a discrete card", "gfx1151",               false, false},
        {"Radeon 860M (Krackan, no kernels)",   "gfx1152",                 true,  false},
        {"older iGPU (gfx1036, no kernels)",    "gfx1036",                 true,  false},
        {"an integrated gfx1201 would not get it", "gfx1201",              true,  false},
        {"CUDA (no gcn name)",                  "",                        true,  false},
    };
    unset_env("igpu-defaults");
    unset_env("igpu-prompt-set");
    // 021-minipc: with nothing set the prompt set is the default of the Radeon 780M only (gfx1103, integrated, not Windows)
    CHECK(kIgpuPromptSetDefaultOn);
    CHECK(igpu_prompt_set_enabled("gfx1103", false));
    CHECK(igpu_prompt_set_enabled("gfx1103:sramecc-:xnack-", false));
    CHECK(!igpu_prompt_set_enabled("gfx1103", true));        // Windows: not tested
    for (const char* g : {"gfx1150", "gfx1151", "gfx1100", "gfx1201", "gfx1152", "", "gfx11030"}) CHECK(!igpu_prompt_set_enabled(g, false));
    CHECK(!igpu_prompt_set_enabled(nullptr, false));
    for (const Mock& m : mocks) {
        const bool want = m.expect_on && std::string(m.gcn).rfind("gfx1103", 0) == 0;
#if defined(_WIN32)
        // 0.2.8: Strix Halo (gfx1151, integrated) gets the matrix-core prompt set on Windows; the 780M and the 890M are
        // not measured there and stay off
        const bool win_on = m.expect_on && m.integrated && std::string(m.gcn).rfind("gfx1151", 0) == 0;
        CHECK(igpu_default_env(m.gcn, m.integrated).size() == (win_on ? 8u : 0u));
#else
        CHECK(igpu_default_env(m.gcn, m.integrated).size() == (want ? 5u : 0u));
#endif
    }
#if !defined(_WIN32)
    for (const char* k : {"hip-wmma", "pf-gemm", "pa-fast", "select-wmma", "hc-upmix"}) unset_env(k);
    CHECK(apply_arch_defaults("gfx1103", true).size() == 5);       // a 780M gets the set with nothing set
    for (const char* k : {"hip-wmma", "pf-gemm", "pa-fast", "select-wmma", "hc-upmix"}) unset_env(k);
    CHECK(apply_arch_defaults("gfx1150", true).empty());           // 880M / 890M: no hardware, stays as it was
    for (const char* k : {"hip-wmma", "pf-gemm", "pa-fast", "select-wmma", "hc-upmix"}) unset_env(k);
#endif
    // the off switches
    set_env("igpu-prompt-set", "0");
    CHECK(!igpu_prompt_set_enabled("gfx1103", false));
    CHECK(igpu_default_env("gfx1103", true).empty());
    unset_env("igpu-prompt-set");
    set_env("igpu-defaults", "0");
    CHECK(!igpu_prompt_set_enabled("gfx1103", false));
    unset_env("igpu-defaults");
    // opt-in per run for the other arches: STRATA_IGPU_PROMPT_SET=1; the checks below run with it on (every mock arch of the list)
    set_env("igpu-prompt-set", "1");
    CHECK(igpu_prompt_set_enabled("gfx1150", false));
    set_env("igpu-defaults", "0");
    CHECK(!igpu_prompt_set_enabled("gfx1150", false));   // the whole-set off switch wins
    unset_env("igpu-defaults");
    for (const Mock& m : mocks) {
        const auto t = igpu_default_env(m.gcn, m.integrated);
        CHECK(t.empty() == !m.expect_on);
        if (m.expect_on) {
            bool halo_win = false;
#if defined(_WIN32)
            halo_win = std::string(m.gcn).rfind("gfx1151", 0) == 0;
#endif
            CHECK(t.size() == (halo_win ? 8u : 5u));
            std::vector<const char*> want = {"hip-wmma", "pf-gemm", "pa-fast", "hc-upmix"};
            want.push_back("select-wmma");
            if (halo_win) { want.push_back("pf-fused"); want.push_back("pf-f16"); want.push_back("pf-dm16"); }
            for (const char* w : want) {
                bool found = false;
                for (const auto& kv : t) found = found || (kv.first == w && kv.second == "1");
                CHECK(found);
            }
            for (const auto& kv : t) CHECK(kv.first != "hc-q8");
            if (!halo_win) { for (const auto& kv : t) CHECK(kv.first != "pf-fused"); }
        }
        if (!m.expect_on) std::printf("  (not on) %s\n", m.name);
    }
    CHECK(igpu_default_env(nullptr, true).empty());
    CHECK(igpu_prompt_defaults_arch("gfx1103") && igpu_prompt_defaults_arch("gfx1150") && igpu_prompt_defaults_arch("gfx1151"));
    CHECK(!igpu_prompt_defaults_arch("gfx11030") && !igpu_prompt_defaults_arch("gfx1100") && !igpu_prompt_defaults_arch("gfx1201"));
    // the exact tables are untouched: gfx1103 / gfx1150 stay out of arch_default_env, gfx1151 keeps no bit-changing switch
    CHECK(arch_default_env("gfx1103").empty());
    // the opt-out of the whole set
    set_env("igpu-defaults", "0");
    CHECK(igpu_default_env("gfx1103", true).empty());
    unset_env("igpu-defaults");
    set_env("igpu-prompt-set", "0");
    CHECK(igpu_default_env("gfx1103", true).empty());
    set_env("igpu-prompt-set", "1");
    // apply: a discrete card sets nothing, an iGPU sets the five, a switch the user set (even to 0) is kept
    const char* five[] = {"hip-wmma", "pf-gemm", "pa-fast", "select-wmma", "hc-upmix"};
    for (const char* k : five) unset_env(k);
    CHECK(apply_arch_defaults("gfx1100", false).empty());
    // gfx12: a discrete RDNA4 card gets its own eleven switches (four prompt, seven decode); a second call has nothing to do
    const char* g12[] = {"gdn-head", "gdn-pp",  "gdn-convl2",    "gdn-noy",
                         "attn-lanecell", "attn-merge-v2", "tsum", "expdec"};
    for (const char* k : g12) unset_env(k);
    unset_env("small-unr"); unset_env("gr-q32-g"); unset_env("gr-q8-pfs");
    const auto g12set = apply_arch_defaults("gfx1201", false);
    CHECK(g12set.size() == 11);
    for (const char* k : g12) {
        CHECK(env_of(k) != nullptr);
        CHECK(std::string(env_of(k)) == (std::strcmp(k, "gdn-pp") == 0 ? "2" : "1"));
    }
    CHECK(std::string(std::getenv("STRATA_SMALL_UNR")) == "3" && std::string(std::getenv("STRATA_GR_Q32_G")) == "2" &&
          std::string(std::getenv("STRATA_GR_Q8_PFS")) == "1");
    CHECK(apply_arch_defaults("gfx1201", false).empty());
    unset_env("select-wmma"); unset_env("select-alt-min-tokens"); unset_env("head-mix-multi");   // gfx12_extra.hpp's defaults (own test: gfx12_extra_test)
    CHECK(apply_arch_defaults("gfx1103", false).empty());   // integrated == false: a mixed box (iGPU + dGPU) keeps the old defaults
    for (const char* k : five) CHECK(env_of(k) == nullptr);
    set_env("hc-upmix", "0");
    const auto on = apply_arch_defaults("gfx1103", true);
    CHECK(on.size() == 4);
    for (const char* k : {"hip-wmma", "pf-gemm", "pa-fast", "select-wmma"})
        CHECK(env_of(k) != nullptr && std::string(env_of(k)) == "1");
    CHECK(std::getenv("STRATA_HC_UPMIX") != nullptr && std::string(std::getenv("STRATA_HC_UPMIX")) == "0");
    for (const char* k : five) unset_env(k);
    unset_env("igpu-prompt-set");
#if defined(_WIN32)
    // 0.2.8: Strix Halo (gfx1151) on Windows gets the matrix-core prompt set with nothing asked.  Measured on the strix
    // box (Qwen3.8-Flash-Next IQ3_S, engine 0.1.52, 4K / 8K ids prompts): 4K 690 -> 1,090, 8K 785 -> 1,183 (x1.58 /
    // x1.51), KL 0.0088 mean against the HC_Q8 bar of 0.0228.  The set is HIP_WMMA + PF_GEMM + PA_FAST + HC_UPMIX +
    // PF_FUSED (0.2.9 adds SELECT_WMMA and PF_F16 to the Windows gfx1151 set), and the 780M / 890M keep exactly what was measured on them.
    unset_env("igpu-defaults");
    unset_env("gfx1151-defaults");   // the 18-switch gfx1151 table is live in this block (the checks above turned it off)
    CHECK(igpu_prompt_set_enabled("gfx1151", true));
    CHECK(igpu_prompt_set_enabled("gfx1151:sramecc-:xnack-", true));
    CHECK(!igpu_prompt_set_enabled("gfx1151", false));      // Linux gfx1151: still opt-in
    CHECK(!igpu_prompt_set_enabled("gfx1150", true));
    CHECK(!igpu_prompt_set_enabled("gfx1103", true));
    {
        const auto t = igpu_default_env("gfx1151", true);
        CHECK(t.size() == 8);
        auto has = [&t](const char* k) {
            for (const auto& kv : t) if (kv.first == k) return kv.second == "1";
            return false;
        };
        CHECK(has("hip-wmma") && has("pf-gemm") && has("pa-fast") && has("hc-upmix") &&
              has("pf-fused") && has("select-wmma") && has("pf-f16") && has("pf-dm16"));
        CHECK(igpu_default_env("gfx1151", false).empty());   // a gfx1151 reported as a discrete card
        CHECK(igpu_default_env("gfx1150", true).empty());    // 890M: unchanged
        CHECK(igpu_default_env("gfx1103", true).empty());    // 780M on Windows: unchanged
    }
    {
        const char* halo[] = {"hip-wmma", "pf-gemm", "pa-fast", "hc-upmix", "pf-fused",
                              "select-wmma", "pf-f16", "pf-dm16"};
        for (const char* k : halo) unset_env(k);
        const auto set = apply_arch_defaults("gfx1151", true);
        for (const char* k : halo) {
            bool in = false;
            for (const auto& n : set) in = in || n == k;
            CHECK(in);
            CHECK(env_of(k) != nullptr && std::string(env_of(k)) == "1");
        }
        // a switch the user set (even to 0) is kept, and the whole set turns off with either switch
        for (const char* k : halo) unset_env(k);
        set_env("hc-upmix", "0");
        const auto set2 = apply_arch_defaults("gfx1151", true);
        CHECK(std::getenv("STRATA_HC_UPMIX") != nullptr && std::string(std::getenv("STRATA_HC_UPMIX")) == "0");
        for (const auto& n : set2) CHECK(n != "hc-upmix");
        CHECK(std::getenv("STRATA_PF_FUSED") != nullptr);
        unset_env("hc-upmix");
        for (const char* k : halo) unset_env(k);
        set_env("igpu-prompt-set", "0");
        CHECK(igpu_default_env("gfx1151", true).empty());
        unset_env("igpu-prompt-set");
        set_env("igpu-defaults", "0");
        CHECK(igpu_default_env("gfx1151", true).empty());
        unset_env("igpu-defaults");
        set_env("gfx1151-defaults", "0");   // back to the state this block found (the 026 checks below rely on it)
    }
#endif
    // both platforms: no Windows guard on the iGPU set (the owner wants it there too; untested on Windows is only said in the log)
    {
        const double GiB = 1073741824.0;
        using namespace strata;
        // residency-biased routing: off by default on every card; an explicit STRATA_ROUTE_PRIOR=1.5 wins
        CHECK(route_prior_default(false, false, 12.0 * GiB) == 0.0f);
        CHECK(route_prior_resolve("1.5", false, false, 12.0 * GiB) == 1.5f);
        // the wide HC up read: on for a 12.0 card on CUDA, off in HIP, off on sm_86 / sm_121
        CHECK(gr_up_wide_default(false, 12, 0));
        CHECK(!gr_up_wide_default(true, 12, 0));
        CHECK(!gr_up_wide_default(false, 8, 6));
        CHECK(!gr_up_wide_default(false, 12, 1));
        // #3453: the sm_89 MMVQ-IL tables: on by default for compute capability 8.9 only, off in HIP; "1" and "0" win
        CHECK(mmvq_il_89_default(false, 89));
        CHECK(!mmvq_il_89_default(false, 86) && !mmvq_il_89_default(false, 80) && !mmvq_il_89_default(false, 90) &&
              !mmvq_il_89_default(false, 120) && !mmvq_il_89_default(false, 75) && !mmvq_il_89_default(false, 0));
        CHECK(!mmvq_il_89_default(true, 89));
        CHECK(mmvq_il_89_resolve(-1, false, 89));
        CHECK(!mmvq_il_89_resolve(-1, false, 86));
        CHECK(!mmvq_il_89_resolve(0, false, 89));
        CHECK(mmvq_il_89_resolve(1, false, 86));
        // #3779: the sm_80 defaults: on unless explicitly set to 0
        CHECK(sm80_default_on(-1) && sm80_default_on(1) && !sm80_default_on(0));
        // GR_V3 and IMMA
        CHECK(gr_v3_default(false, 12, 0, false, 72.0 * GiB));
        CHECK(prompt_attn_imma_default(false, 86));
        // the gfx12 decode switches: 11 entries total
        {
            const auto t27 = strata::core::arch_default_env("gfx1201");
            auto has = [](const std::vector<std::pair<std::string, std::string>>& t, const char* k) {
                for (const auto& kv : t) if (kv.first == k) return true;
                return false;
            };
            CHECK(t27.size() == 11);
            CHECK(has(t27, "gdn-head") && has(t27, "gdn-noy"));
            CHECK(has(t27, "attn-lanecell") && has(t27, "attn-merge-v2") && has(t27, "tsum") && has(t27, "expdec"));
            CHECK(has(t27, "small-unr") && has(t27, "gr-q32-g") && has(t27, "gr-q8-pfs"));
            CHECK(strata::core::arch_default_env("gfx1100").empty());
        }
        // the decode miss split start value: 0.15 on gfx12 native packs, 0.55 under STRATA_PCIE_FRAC_DEFAULT=old
        CHECK(pcie_start_frac(false, true, true, false) == 0.15);
        CHECK(pcie_start_frac(false, true, true, true) == 0.55);
        CHECK(pcie_start_frac(false, true, false, false) == 0.55);
        CHECK(pcie_start_frac(true, true, true, false) == 0.25);
        CHECK(pcie_start_frac(false, false, true, false) == 0.2);
    }
    std::printf(fails ? "arch_defaults_test: %d FAILED\n" : "arch_defaults_test: OK\n", fails);
    // ---- CUDA defaults (sm120_series.hpp): which cards get which, and which never do
    {
        const double GiB = 1073741824.0;
        using namespace strata;
        const double cards[] = {0.0, 4.0 * GiB, 8.0 * GiB, 11.9 * GiB, 12.0 * GiB, 13.0 * GiB, 13.5 * GiB, 15.7 * GiB, 24.0 * GiB, 31.4 * GiB, 48.0 * GiB, 72.0 * GiB};
        for (const double bytes : cards)
            for (const bool hip : {false, true})
                for (const bool integrated : {false, true}) {
                    CHECK(route_prior_default(hip, integrated, bytes) == 0.0f);
                    CHECK(route_prior_resolve(nullptr, hip, integrated, bytes) == 0.0f);
                    CHECK(route_prior_resolve(nullptr, hip, integrated, bytes) == route_prior_resolve("0", hip, integrated, bytes));
                }
        CHECK(route_prior_default(false, false, 11.9 * GiB) == 0.0f);
        CHECK(route_prior_default(false, false, 13.0 * GiB) == 0.0f);
        // the explicit opt-in still works: any set value wins on every card (the Expert-settings row writes 1.5)
        CHECK(strata::kRoutePriorSmallCard == 1.5f);
        CHECK(route_prior_resolve("1.5", false, false, 12.0 * GiB) == 1.5f);
        CHECK(route_prior_resolve("1.5", false, false, 12.0 * GiB) == strata::kRoutePriorSmallCard);
        CHECK(route_prior_resolve("1.5", false, false, 72.0 * GiB) == 1.5f);
        CHECK(route_prior_resolve("1.5", true, false, 12.0 * GiB) == 1.5f);
        CHECK(route_prior_resolve("2.0", false, false, 12.0 * GiB) == 2.0f);
        CHECK(route_prior_resolve("0.5", false, false, 12.0 * GiB) == 0.5f);
        CHECK(route_prior_resolve("0", false, false, 12.0 * GiB) == 0.0f);
        CHECK(route_prior_resolve("", false, false, 12.0 * GiB) == 0.0f);
        CHECK(route_prior_resolve("off", false, false, 12.0 * GiB) == 0.0f);
        // the stream-split hyper-connection read: a discrete 12.0 card above 13 GiB (RTX PRO 5000 72 GB, RTX 5090 32 GB), nothing else
        CHECK(gr_v3_default(false, 12, 0, false, 72.0 * GiB));
        CHECK(gr_v3_default(false, 12, 0, false, 31.4 * GiB));
        CHECK(!gr_v3_default(false, 12, 0, false, 11.9 * GiB));
        CHECK(gr_v3_default(false, 12, 0, false, 15.6 * GiB));
        CHECK(!gr_v3_default(false, 8, 6, false, 15.7 * GiB));
        CHECK(!gr_v3_default(false, 8, 6, false, 72.0 * GiB));
        CHECK(!gr_v3_default(false, 8, 9, false, 24.0 * GiB));
        CHECK(!gr_v3_default(false, 12, 1, false, 128.0 * GiB));
        CHECK(!gr_v3_default(false, 12, 0, true, 128.0 * GiB));
        CHECK(!gr_v3_default(true, 12, 0, false, 32.0 * GiB));
    }
    {
        using namespace strata;
        // the prompt attention on int8 tensor cores: every CUDA card from sm_80 on, not Turing, not HIP
        CHECK(prompt_attn_imma_default(false, 120));
        CHECK(prompt_attn_imma_default(false, 86));
        CHECK(prompt_attn_imma_default(false, 80));
        CHECK(prompt_attn_imma_default(false, 89));
        CHECK(!prompt_attn_imma_default(false, 75));
        CHECK(!prompt_attn_imma_default(true, 120));
    }
    {
        using namespace strata;
        // the small-card prompt path: one CUDA card, a native pack, a default prompt chunk below 8,192 tokens
        auto sc = [](long long chunk, bool hip = false, int stages = 1, bool native = true, bool fe = false, bool le = false) {
            return small_card_prompt_path(chunk, hip, stages, native, fe, le);
        };
        CHECK(sc(2048).fused_off && sc(2048).layer_major);
        CHECK(sc(3840).fused_off && sc(3840).layer_major);
        CHECK(sc(5888).fused_off && sc(5888).layer_major);
        CHECK(sc(8191).any());
        CHECK(!sc(8192).any());
        CHECK(!sc(16384).any());
        CHECK(!sc(0).any());
        CHECK(!sc(-1).any());
        CHECK(!sc(2048, true).any());
        CHECK(!sc(2048, false, 2).any());
        CHECK(!sc(2048, false, 4).any());
        CHECK(sc(2048, false, 0).any());
        CHECK(!sc(2048, false, 1, false).any());
        CHECK(!sc(2048, false, 1, true, true).any());
        CHECK(sc(2048, false, 1, true, false, true).fused_off);
        CHECK(!sc(2048, false, 1, true, false, true).layer_major);
        CHECK(!sc(2048, false, 1, true, true, true).any());
    }
    {
        using namespace strata;
        CHECK(!prefill_layer_major_default(false, 2));
        CHECK(!prefill_layer_major_default(false, 4));
        CHECK(!prefill_layer_major_default(false, 1));
        CHECK(!prefill_layer_major_default(false, 0));
        CHECK(!prefill_layer_major_default(true, 2));
        // a set switch (Settings::tri 1 or 0) wins in both directions, whatever the rule says
        CHECK(!prefill_layer_major_resolve(0, false, 2));
        CHECK(prefill_layer_major_resolve(1, false, 1));
        CHECK(!prefill_layer_major_resolve(0, true, 2));
        // unset (-1): the rule
        CHECK(!prefill_layer_major_resolve(-1, false, 2));
        CHECK(prefill_layer_major_resolve(1, false, 2));
        CHECK(!prefill_layer_major_resolve(0, false, 3));
        CHECK(!prefill_layer_major_resolve(-1, false, 1));
        CHECK(!prefill_layer_major_resolve(-1, true, 2));
    }
    {   // STRATA_PLE_BATCH: on everywhere but an engine built with CUDA 12.8 on a compute capability 12.0 card (issues #220, #224)
        using strata::ple_batch_default;
        using strata::ple_batch_resolve;
        const int rt128 = 12080, rt129 = 12090, rt130 = 13000, rt132 = 13020, rt127 = 12070;
        // the one case that is off: CUDA 12.8 build, cc 12.0
        CHECK(!ple_batch_default(rt128, false, 12, 0));
        CHECK(!ple_batch_default(12089, false, 12, 0));                       // any 12.8.x
        // every other toolkit keeps it on on the same card
        CHECK(ple_batch_default(rt130, false, 12, 0));                        // the released cuda13 package
        CHECK(ple_batch_default(rt132, false, 12, 0));
        CHECK(ple_batch_default(rt129, false, 12, 0));
        CHECK(ple_batch_default(rt127, false, 12, 0));
        // every other card keeps it on with 12.8
        CHECK(ple_batch_default(rt128, false, 8, 6));                         // sm_86
        CHECK(ple_batch_default(rt128, false, 8, 9));
        CHECK(ple_batch_default(rt128, false, 7, 5));
        CHECK(ple_batch_default(rt128, false, 12, 1));                        // GB10 (sm_121) is not the 12.0 card
        CHECK(ple_batch_default(rt128, false, 9, 0));
        // a HIP build never turns it off (a gfx12 card reports 12.0 as well; there is no CUDART there)
        CHECK(ple_batch_default(0, true, 12, 0));
        CHECK(ple_batch_default(rt128, true, 12, 0));
        // a set switch wins both ways, on any toolkit and card
        CHECK(ple_batch_resolve(1, rt128, false, 12, 0));                   // on anyway
        CHECK(!ple_batch_resolve(0, rt130, false, 12, 0));
        CHECK(!ple_batch_resolve(0, rt128, false, 8, 6));
        // unset: the rule
        CHECK(!ple_batch_resolve(-1, rt128, false, 12, 0));
        CHECK(ple_batch_resolve(-1, rt130, false, 12, 0));
        CHECK(ple_batch_resolve(-1, rt128, false, 8, 6));
    }
    {   // the spill gate: only a discrete GPU may have its start moved off VRAM (draft layer dropped, head on the host, loan of 16, KV window below 20480)
        using strata::spill_allowed;
        CHECK(spill_allowed(false));     // CUDA / HIP discrete
        CHECK(!spill_allowed(true));     // an integrated GPU (Strix Halo gfx1151, APUs): one pool, "free VRAM" is the OS's available RAM
    }
    return fails ? 1 : 0;
}
