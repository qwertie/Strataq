// src/common/settings_list_test.cpp - the other names of options and settings, and taking settings from the command
// line (strata/common/settings_list.hpp). CPU only.
#include "strata/common/settings_list.hpp"

#include "strata/base/settings.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

namespace {
/// Stops the test at the first failed condition.
void check(bool ok, const char* what);
/// Runs take_setting_args on `args` (after a program name) and gets what it leaves, or {"FAILED"} when it refuses.
std::vector<std::string> take(std::initializer_list<const char*> args);
}  // namespace

int main() {
    // an engine option's older name gives its primary; any other name is kept
    check(std::strcmp(strata::get_primary_option("--native"), "--model") == 0, "--native is --model");
    check(std::strcmp(strata::get_primary_option("--reserve-mib"), "--vram-reserve-mib") == 0, "--reserve-mib");
    for (const char* name : {"--gpu", "--prefill-chunk", "--model", "native", "--native-dense-gguf"})
        check(strata::get_primary_option(name) == name, "a name outside the table is kept");

    // listed settings leave the command line for the settings, in each form; other arguments stay in order
    strata::Settings& s = strata::settings();
    for (const char* name : {"kv-grow", "host-core", "memory-limit-mib"})
        s.unset(name);
    check(take({"--pack", "p", "--kv-grow", "--host-core", "last", "--memory-limit-mib=64", "--serve"}) ==
              std::vector<std::string>{"--pack", "p", "--serve"}, "settings taken, the rest kept");
    check(s.is_on("kv-grow", false) && std::string(s.text("host-core")) == "last" &&
              s.int_or("memory-limit-mib", 0) == 64, "the values given");
    check(take({"--kv-grow", "0", "--x"}) == std::vector<std::string>{"--x"} && !s.is_on("kv-grow", true),
          "a switch takes 1, 0, Y or N after it");

    // the command line beats the environment, and a following option is never a value
    s.set("memory-limit-mib", "8");
    take({"--memory-limit-mib", "16"});
    check(s.int_or("memory-limit-mib", 0) == 16, "the command line wins");
    check(take({"--memory-limit-mib", "--serve"}) == std::vector<std::string>{"FAILED"}, "a missing value is refused");
    check(take({"--memory-limit-mib=--serve"}).empty(), "a value given with = may look like an option");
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

std::vector<std::string> take(std::initializer_list<const char*> args) {
    std::vector<std::string> text{"settings_list_test"};
    text.insert(text.end(), args.begin(), args.end());
    std::vector<char*> argv;
    for (std::string& t : text)
        argv.push_back(t.data());
    argv.push_back(nullptr);
    int argc = (int) text.size();
    if (!strata::take_setting_args(argc, argv.data(), "settings_list_test"))
        return {"FAILED"};
    return std::vector<std::string>(argv.begin() + 1, argv.begin() + argc);
}
}  // namespace
