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
            // the fused prompt expert kernels instead of MMQ (they round differently).  Qwen3.8 IQ3_S, each card alone,
            // 2 starts x 2 reads: 1K prompt RTX 3080 365 -> 387 tok/s, RTX 3060 89 -> 93; 4K-16K within 1%.
            {"pf-fused", "1"},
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
        std::fprintf(stderr, "strata: %s: %zu speed switches on by default (%s=0 turns them off; a switch you set is kept): ",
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

}  // namespace strata::core
