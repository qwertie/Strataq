// include/strata/common/settings_list.hpp - the list of every setting the engines read (src/common/settings_list.cpp),
// the command line's way to set them and the engines' warning about settings that no Strata program reads.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace strata {

/// How the engine reads a setting's value (include/strata/base/settings.hpp).
enum class SettingKind : uint8_t {
    Switch,   ///< 1/Y on, 0/N off (is_on, tri)
    Int,      ///< a whole number (int_or, i64_or)
    Number,   ///< a decimal number (double_or)
    Text,     ///< a word, list or path (text)
};

/// The code that reads a setting.
enum class SettingOwner : uint8_t {
    Shared,   ///< code that more than one model family uses
    Qwen38,   ///< Qwen3.8 (strata-q38)
    DSV41,    ///< DeepSeek V4.1 (strata-ds41)
    Qwen36,   ///< Qwen3.6 (strata-q36)
    Tests,    ///< only tests, parity and bench programs
};

/// Who a setting is for.
enum class SettingStatus : uint8_t {
    Default,        ///< part of the normal path: the engine or its per-card defaults set it, or users tune it
    OptIn,          ///< off unless set; meant for users
    Rollback,       ///< takes a newer default back to the earlier behaviour
    Experimental,   ///< another code path or tuning knob, for measuring
    Debug,          ///< prints, traces, dumps, checks and fault injection
    Retired,        ///< no longer read; listed so that its doc says what it was
};

/// One setting: `name` as the engine reads it (include/strata/base/settings.hpp, `is_setting_name`), or the name of the
/// environment variable for one whose name does not follow that rule yet.
struct SettingInfo {
    const char* name;
    SettingKind kind;
    SettingOwner owner;
    SettingStatus status;
    /// What the setting does and its default, in one or two sentences.
    const char* doc;
};

/// Gets the listed setting called `name`, or nullptr.
const SettingInfo* find_setting(std::string_view name);

/// Takes the listed settings out of the command line `argv` and gives them to `strata::settings()`: `--name value`,
/// `--name=value`, and for a switch also a bare `--name` (on); an argument that begins with `--` is never a value. A
/// value given here replaces the environment's, and the engine's own defaults fill only settings that neither gives.
/// Leaves every other argument in place and returns false (after saying why on stderr, after `program`) when a setting
/// has no value. Called first by each engine's start.
///
/// A setting read into a variable at namespace scope (a few kernel switches, such as iq-gather and verify-coherent) is
/// read when the program loads, before this runs, and sees only the environment. Reading each of them later would put
/// a check in hot kernel code; taking the command line inside `settings()` would read engine options as settings while
/// some still share a setting's name (lookahead, route-tail-skip).
bool take_setting_args(int& argc, char** argv, const std::string& program);

/// Says on stderr, in one line, which STRATA_* and DS4_* environment variables no Strata program reads, such as a
/// misspelt name or one an older version read. `program` begins the line. Called by each engine's start.
void report_unknown_settings(const std::string& program);

}  // namespace strata
