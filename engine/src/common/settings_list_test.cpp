// src/common/settings_list_test.cpp - the other names of options and settings, and taking settings from the command
// line (strata/common/settings_list.hpp). CPU only.
#include "strata/common/settings_list.hpp"

#include "strata/base/settings.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace {
/// Stops the test at the first failed condition.
void check(bool ok, const char* what);
/// Runs take_setting_args on `args` (after a program name), with `aliases` when given, and gets what it leaves, or
/// {"FAILED"} when it refuses.
std::vector<std::string> take(std::initializer_list<const char*> args,
                              std::span<const strata::SettingAlias> aliases = {});
/// Gets twice the number `value`: an alias's conversion, as for an old name that counted in halves.
std::string get_doubled(std::string_view value);
}  // namespace

int main() {
    // an engine option's older name gives its primary; any other name is kept
    check(std::strcmp(strata::get_primary_option("--native"), "--model") == 0, "--native is --model");
    check(std::strcmp(strata::get_primary_option("--reserve-mib"), "--vram-reserve-mib") == 0, "--reserve-mib");
    for (const char* name : {"--gpu", "--prefill-chunk", "--model", "native", "--native-dense-gguf"})
        check(strata::get_primary_option(name) == name, "a name outside the table is kept");
    // a name given outside the command line, as CHANGE_SETTINGS gives it: an alias's primary and value
    using Setting = std::pair<std::string, std::string>;
    check(strata::get_primary_setting("route-tail-skip", "7") == Setting("expert-skip-hack", "-7") &&
              strata::get_primary_setting("prefill", "4096") == Setting("prefill-chunk", "4096") &&
              strata::get_primary_setting("rows", "4") == Setting("rows", "4"),
          "get_primary_setting");

    // listed settings leave the command line for the settings, in each form; other arguments stay in order
    strata::Settings& s = strata::settings();
    for (const char* name : {"gpu-experts-only", "host-core", "memory-limit-mib"})
        s.unset(name);
    check(take({"--pack", "p", "--gpu-experts-only", "--host-core", "last", "--memory-limit-mib=64", "--serve"}) ==
              std::vector<std::string>{"--pack", "p", "--serve"}, "settings taken, the rest kept");
    check(s.is_on("gpu-experts-only", false) && std::string(s.text("host-core")) == "last" &&
              s.int_or("memory-limit-mib", 0) == 64, "the values given");
    check(take({"--gpu-experts-only", "0", "--x"}) == std::vector<std::string>{"--x"} &&
              !s.is_on("gpu-experts-only", true),
          "a switch takes 1, 0, Y or N after it");

    // the command line beats the environment, and a following option is never a value
    s.set("memory-limit-mib", "8");
    take({"--memory-limit-mib", "16"});
    check(s.int_or("memory-limit-mib", 0) == 16, "the command line wins");
    check(take({"--memory-limit-mib", "--serve"}) == std::vector<std::string>{"FAILED"}, "a missing value is refused");
    check(take({"--memory-limit-mib=--serve"}).empty(), "a value given with = may look like an option");

    // an alias converts its value for the primary, as an option and as a variable
    const strata::SettingAlias halves[] = {{"half-limit-mib", "memory-limit-mib", true, get_doubled}};
    s.unset("memory-limit-mib");
    check(take({"--half-limit-mib", "8"}, halves).empty() && s.int_or("memory-limit-mib", 0) == 16,
          "an option's value converted");
    s.unset("memory-limit-mib");
    s.set("half-limit-mib", "5");
    check(take({}, halves).empty() && s.int_or("memory-limit-mib", 0) == 10, "a variable's value converted");
    s.unset("half-limit-mib");

    // --route-tail-skip R keeps each token's top R: expert-skip-hack -R; 0 stays off
    s.unset("expert-skip-hack");
    check(take({"--route-tail-skip", "9"}).empty() && s.int_or("expert-skip-hack", 1) == -9, "route-tail-skip 9");
    check(take({"--route-tail-skip", "0"}).empty() && s.int_or("expert-skip-hack", 1) == 0, "route-tail-skip 0");
    take({"--route-tail-skip", "9223372036854775808"});   // past any count: given on unchanged, for the reader
    check(std::string(s.text("expert-skip-hack")) == "9223372036854775808", "route-tail-skip out of range");
    s.unset("expert-skip-hack");

    // the paged engines' live settings are listed as such; a start-only one is not live
    check(strata::find_setting("expert-skip-hack")->live && strata::find_setting("route-prior-pct")->live &&
              strata::find_setting("rows")->live && !strata::find_setting("pause-dir")->live,
          "live settings");

    // an engine lists its own and the shared settings, without retired ones or other families'
    const std::string listing = strata::get_settings_listing("strata-ds41");
    check(listing.find("\nds4-async-t\tint\tdefault\t0\t") != std::string::npos &&
              listing.find("\nrows\tint\tdefault\t1\t") != std::string::npos, "an engine's settings listed");
    check(listing.find("\npcie-frac\t") == std::string::npos &&
              listing.find("\ncpu-iq-all-exact1\t") == std::string::npos,
          "another family's and retired settings left out");
    // a line's last field is the default: the engine's own, else the shared one, else empty
    const auto is_listed_with_default = [&](const std::string& name, const std::string& value) {
        const size_t at = listing.find('\n' + name + '\t'), end = listing.find('\n', at + 1);
        return at != std::string::npos && listing.compare(end - value.size() - 1, value.size() + 1, '\t' + value) == 0;
    };
    check(is_listed_with_default("draft-rule", "speculative") && is_listed_with_default("rows", "8") &&
              is_listed_with_default("pause-dir", ""), "defaults listed");
    std::puts("settings_list_test: passed");
    return 0;
}

namespace {
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

std::string get_doubled(std::string_view value) { return std::to_string(2 * std::atoi(std::string(value).c_str())); }

std::vector<std::string> take(std::initializer_list<const char*> args, std::span<const strata::SettingAlias> aliases) {
    std::vector<std::string> text{"settings_list_test"};
    text.insert(text.end(), args.begin(), args.end());
    std::vector<char*> argv;
    for (std::string& t : text)
        argv.push_back(t.data());
    argv.push_back(nullptr);
    int argc = (int) text.size();
    const bool taken = aliases.empty() ? strata::take_setting_args(argc, argv.data(), "settings_list_test")
                                       : strata::take_setting_args(argc, argv.data(), "settings_list_test", aliases);
    if (!taken)
        return {"FAILED"};
    return std::vector<std::string>(argv.begin() + 1, argv.begin() + argc);
}
}  // namespace
