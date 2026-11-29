// src/common/settings_names.cpp - the engines' warning about settings that no Strata program reads.
#include "strata/common/settings_names.hpp"

#include "strata/base/settings.hpp"

#include <algorithm>
#include <cstdio>
#include <iterator>
#include <string_view>

namespace strata {

namespace {

/// The names Strata knows; one ending in '_' is a prefix of names made at run time.
constexpr std::string_view kKnownNames[] = {
#include "settings_names.inc"
};

/// Tells whether the setting `name` is one that Strata knows.
bool is_known(std::string_view name) {
    return std::any_of(std::begin(kKnownNames), std::end(kKnownNames), [&](std::string_view known) {
        return known == name || (known.back() == '_' && name.starts_with(known));
    });
}

}  // namespace

void report_unknown_settings(const std::string& program) {
    std::string unknown;
    for (const std::string& name : settings().names()) {
        const bool ours = name.starts_with("STRATA_") || name.starts_with("DS4_");
        if (ours && !is_known(name))
            unknown += (unknown.empty() ? "" : ", ") + name;
    }
    if (!unknown.empty())
        std::fprintf(stderr, "%s: no Strata program reads these settings (misspelt, or from another version): %s\n",
                     program.c_str(), unknown.c_str());
}

}  // namespace strata
