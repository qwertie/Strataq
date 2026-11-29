// include/strata/common/settings_names.hpp - the names of the settings that Strata knows, from the register
// (data/settings-register.json, by tools/settings_register.py).
#pragma once

#include <string>

namespace strata {

/// Says on stderr, in one line, which STRATA_* and DS4_* settings have a value that no Strata program reads, such as a
/// misspelt name or one an older version read. `program` begins the line. Called by each engine's start.
void report_unknown_settings(const std::string& program);

}  // namespace strata
