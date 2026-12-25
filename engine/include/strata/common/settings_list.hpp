// include/strata/common/settings_list.hpp - the list of every setting the engines read (src/common/settings_list.cpp),
// their other names, the command line's way to set them and the engines' warning about settings that no Strata program
// reads.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>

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
    Qwen38,   ///< Qwen3.8, Qwen4-35B and Qwen3.6 (strata-qwen4)
    DSV41,    ///< DeepSeek V4.1 (strata-ds41)
    NemoChonk,   ///< Mistral 5 Nano (strata-nemochonk)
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

/// One setting: `name` as the engine reads it (include/strata/base/settings.hpp, `is_setting_name`).
struct SettingInfo {
    const char* name;
    SettingKind kind;
    SettingOwner owner;
    SettingStatus status;
    /// What the setting does and its default, in one or two sentences.
    const char* doc;
    /// May change while the engine runs: the paged engines' `set` takes it, and their memory report's
    /// SETTINGS line gives its value, under this name (src/common/serve/paged_engine.cpp)
    bool live = false;
};

/// Another name of a setting, or of an engine's own command-line option, such as an older one that setup still writes.
/// An alias `n` of a setting is the option --n and the variable STRATA_N; one of an engine option is only --n.
struct SettingAlias {
    const char* name;
    /// The name it stands for: a listed setting's, or an engine option's without the "--"
    const char* primary;
    /// Left out of listings made from this list, such as a --help (an old name kept so that old run configs work)
    bool hidden;
    /// Turns a value given under this name into the primary setting's value, when the old name took other units
    /// (nullptr: the value is the same)
    std::string (*convert)(std::string_view value) = nullptr;
};

/// Gets the listed setting called `name`, or nullptr. Aliases are not resolved: engine code reads the primary name.
const SettingInfo* find_setting(std::string_view name);

/// Gets the name and value that setting or engine option `name`, given `value`, stands for: the primary's name and
/// value when `name` is an alias, else both as given. For readers of names outside the command line and the
/// environment, such as the paged engines' `set`.
std::pair<std::string, std::string> get_primary_setting(std::string_view name, std::string_view value);

/// Gets the name an engine's parser compares command-line option `option` (such as "--native") with: its primary's
/// option ("--model") when it is an alias, else `option` itself.
const char* get_primary_option(const char* option);

/// Takes the listed settings out of the command line `argv` and gives them to `strata::settings()`: `--name value`,
/// `--name=value`, and for a switch also a bare `--name` (on); an argument that begins with `--` is never a value. A
/// value given here replaces the environment's, and the engine's own defaults fill only settings that neither gives.
/// An alias stands for its primary, on the command line and in the environment. When two names of one setting are
/// given in one place, it says so on stderr, and the later option, or the primary's variable, wins. Leaves every
/// other argument in place and returns false (after saying why on stderr, after `program`) when a setting has no
/// value. Called first by each engine's start.
///
/// A setting read into a variable at namespace scope (a few kernel switches, such as iq-gather and verify-coherent) is
/// read when the program loads, before this runs, and sees only the environment. Reading each of them later would put
/// a check in hot kernel code; taking the command line inside `settings()` would read engine options as settings while
/// a Retired setting still has an engine option's name (route-tail-skip).
bool take_setting_args(int& argc, char** argv, const std::string& program);
/// Does what the overload above does with `aliases` instead of the list's own; for tests.
bool take_setting_args(int& argc, char** argv, const std::string& program, std::span<const SettingAlias> aliases);

/// Says on stderr, in one line, which STRATA_* and DS4_* environment variables no Strata program reads, such as a
/// misspelt name or one an older version read (an old DS4_* setting with its new name). `program` begins the line.
/// Called by each engine's start.
void report_unknown_settings(const std::string& program);

/// Prints get_settings_listing(program) on stdout when `argv` holds --list-settings, for the app's settings editor
/// (docs/contracts/settings.md). Gets whether it printed it; the engine then ends. Called by each engine's start.
bool print_settings_if_asked(int argc, char** argv, std::string_view program);
/// Gets the settings that engine `program` (strata-qwen4 or strata-ds41) reads, its own and the shared
/// ones, one line each: name, kind, status, 1 if live else 0, and doc, separated by tabs. Retired settings are left
/// out.
std::string get_settings_listing(std::string_view program);

}  // namespace strata
