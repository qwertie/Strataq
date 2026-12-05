// src/core/nv_defaults.cpp - see include/strata/core/nv_defaults.hpp.
#include "strata/base/settings.hpp"
#include "strata/core/nv_defaults.hpp"

#include "strata/core/defaults_026.hpp"
#include "strata/base/gpu/emulate.hpp"

#include <cstdio>
#include <cstdlib>

namespace strata::core {

std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor) {
    std::vector<std::pair<std::string, std::string>> t;
    const int mj = strata::cc_major_of(major), mn = strata::cc_minor_of(minor);
    if (mj == 8 && mn == 6) {
        if (!strata::settings().is_on("sm86-perf", true)) return t;
        t = {
            // 148-nv, RTX 3060 + RTX A4000 (IQ3_XXS, default flags, 8 pairs): the stack +9.6% / +14.6% (8/8 each), identity gate IDENTICAL.
            // Each is in because removing it from the full stack cost speed on a card (drop-one, 4 rounds) and saved none on the other.
            {"side-mixer", "2"},          // A4000 -1.2, 3060 -2.3
            {"attn-daily", "1"},          // -1.2, -1.3
            {"gr-up75", "1"},             // -0.9, -1.8
            {"gu-swiglu", "1"},           // -0.8, -1.4
            {"qsa-rows", "1"},            // -0.5, -1.2
            {"b6-mmvq-rows", "1"},        // A4000 0, 3060 -1.7
        };
    } else if (mj == 6 && mn == 0) {
        if (!strata::settings().is_on("sm60-perf", true)) return t;
        t = {
            // 148-nv, Tesla P100 (IQ3_XXS, default flags, 8 pairs): the stack +17.8% (8/8), identity gate IDENTICAL.
            {"side-mixer", "2"},          // -1.8
            {"fuse-wait", "2"},           // -1.6
            {"b6-mmvq-rows", "1"},        // -1.3
            {"fuse-decode", "1"},         // -1.3
            {"gr-up75", "1"},             // -1.2
        };
    }
    return t;
}

std::vector<std::string> apply_nv_defaults(int major, int minor) {
    std::vector<std::string> set;
    for (const auto& kv : nv_default_env(major, minor)) {
        if (strata::settings().text(kv.first.c_str()) != nullptr) continue;   // the user's setting wins, whatever it is
        strata::settings().set(kv.first.c_str(), kv.second.c_str());
        set.push_back(kv.first);
    }
    if (!set.empty()) {
        const bool sm86 = strata::cc_major_of(major) == 8;
        std::fprintf(stderr, "strata: %s: %zu exact speed switches on by default (%s=0 turns them off; a switch you set is kept): ",
                     sm86 ? "sm_86 (Ampere)" : "sm_60 (Pascal)", set.size(),
                     strata::get_variable_name(sm86 ? "sm86-perf" : "sm60-perf").c_str());
        for (size_t i = 0; i < set.size(); ++i) std::fprintf(stderr, "%s%s", i ? " " : "", set[i].c_str());
        std::fprintf(stderr, "\n");
    }
    return set;
}

std::vector<std::pair<std::string, std::string>> nv_kq_default_env(int min_major, int min_minor) {
    return nv_kq_default_env(min_major, min_minor, strata::defaults_026());
}

std::vector<std::pair<std::string, std::string>> nv_kq_default_env(int min_major, int min_minor, bool defaults026) {
    std::vector<std::pair<std::string, std::string>> t;
    if (defaults026) return t;
    if (strata::cc_major_of(min_major) < 8) return t;   // Volta / Turing / Pascal: not measured, keep the FP16 prompt path
    const int sw = strata::settings().tri("nv-kq-default");
    if (sw == 0) return t;
    if (!kNvKqDefaultOn && sw != 1) return t;
    t.push_back({"mmq-kq", "1"});
    (void) min_minor;
    return t;
}

std::vector<std::string> apply_nv_kq_default(int min_major, int min_minor) {
    std::vector<std::string> set;
    for (const auto& kv : nv_kq_default_env(min_major, min_minor)) {
        if (strata::settings().text(kv.first.c_str()) != nullptr) continue;   // the user's setting wins, whatever it is
        strata::settings().set(kv.first.c_str(), kv.second.c_str());
        set.push_back(kv.first);
    }
    if (!set.empty())   // the engine says nothing more on a pack without K-quant experts: the variable is never read there
        std::fprintf(stderr, "strata: a model with K-quant experts (Unsloth UD-Q4/Q5/Q6_K_XL) reads its prompt on llama.cpp's MMQ kernels "
                             "(STRATA_MMQ_KQ=0 or STRATA_NV_KQ_DEFAULT=0 turns it off)\n");
    return set;
}

void apply_spec_adapt_default(int major, int minor) {
    const int mj = strata::cc_major_of(major), mn = strata::cc_minor_of(minor);
    // sm_86 only: the P100 (sm_60) gained 4-16% on JSON/code/chat/tool calls but lost 3% on the 4K agent transcript (5/5 pairs), so there it stays opt-in
    // Owner round 9 (2026-10-22): on the z440 A4000s the 5-pair A/B against 0.2.2 was 0.995 (code 0.996, json 1.019, tool 0.973,
    // agent 0.991) and the 3060 was length-confounded, so the earlier +9..17% did not reproduce: opt-in (STRATA_SPEC_ADAPT_SM86=1)
    // until a clean A/B shows it.
    const bool sm86 = mj == 8 && mn == 6;
    if (!sm86) return;
    if (!strata::settings().is_on("spec-adapt-sm86", false)) return;
    if (!strata::settings().is_on("sm86-perf", true)) return;
    const std::pair<const char*, const char*> kv[2] = {{"spec-adapt-every", "2"}, {"spec-adapt-warm", "200"}};
    for (const auto& p : kv)
        strata::settings().set_default(p.first, p.second);
}

}  // namespace strata::core
