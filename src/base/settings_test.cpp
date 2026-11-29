// src/base/settings_test.cpp - the readers of strata/base/settings.hpp (CPU only).
#include "strata/base/settings.hpp"

#include <cstdio>
#include <cstring>

namespace {

/// A source with one setting, to check that install_settings replaces the environment's.
class OneSetting final : public strata::Settings {
public:
    std::vector<std::string> variable_names() const override { return {"ONE"}; }

protected:
    const char* variable_text(const char* name) const override { return std::strcmp(name, "ONE") == 0 ? "7" : nullptr; }
    void set_variable(const char*, const char*) override {}
};

}  // namespace

int main() {
    strata::Settings& s = strata::settings();
    const char* k = "settings-test-value";
    const std::string variable = strata::get_variable_name(k);
    // the name rule: a setting's variable, and back; any other name is a variable of its own
    if (variable != "STRATA_SETTINGS_TEST_VALUE" || strata::get_setting_name(variable) != k ||
        strata::get_variable_name("CUDA_VISIBLE_DEVICES") != "CUDA_VISIBLE_DEVICES" ||
        !strata::get_setting_name("DS4_CHUNK").empty() || !strata::get_setting_name("STRATA_A__B").empty() ||
        strata::is_setting_name("-a") || strata::is_setting_name("a_b") || !strata::is_setting_name("sm120-perf")) {
        std::printf("FAIL: the name rule\n");
        return 1;
    }
    // value nullptr: not set. A value that is not a switch or not a number reads the default (false/true, 7, 2.5)
    struct Case { const char* value; int tri; int num; double dec; };
    const Case cases[] = {{nullptr, -1, 7, 2.5}, {"", -1, 7, 2.5},     {"1", 1, 1, 1.0},    {"0", 0, 0, 0.0},
                          {"y", 1, 7, 2.5},      {"Y", 1, 7, 2.5},     {"n", 0, 7, 2.5},    {"N", 0, 7, 2.5},
                          {" 1 ", 1, 1, 1.0},    {"00", -1, 0, 0.0},   {"2", -1, 2, 2.0},   {"-2", -1, -2, -2.0},
                          {"yes", -1, 7, 2.5},   {"12junk", -1, 7, 2.5}, {"0.75", -1, 7, 0.75},
                          {"4294967296", -1, 7, 4294967296.0}, {"   ", -1, 7, 2.5},
                          {"nan", -1, 7, 2.5}, {"inf", -1, 7, 2.5}, {"-inf", -1, 7, 2.5},
                          {"1e999", -1, 7, 2.5}, {"9223372036854775808", -1, 7, 9223372036854775808.0}};
    int failed = 0;
    for (const Case& c : cases) {
        s.set(k, c.value);
        const bool ok = s.tri(k) == c.tri && s.is_on(k, false) == (c.tri == 1) && s.is_on(k, true) == (c.tri != 0) &&
                        s.int_or(k, 7) == c.num && s.double_or(k, 2.5) == c.dec &&
                        (s.text(k) != nullptr) == (c.value != nullptr && c.value[0] != '\0');
        if (!ok) {
            std::printf("FAIL: value \"%s\"\n", c.value != nullptr ? c.value : "(not set)");
            ++failed;
        }
    }
    s.set(k, "4294967296");
    const char* before = s.text(k);
    if (s.i64_or(k, 7) != 4294967296LL) {
        std::printf("FAIL: wide integer was narrowed\n");
        ++failed;
    }
    s.set_default(k, "5");
    if (std::strcmp(s.text(k), "4294967296") != 0) {
        std::printf("FAIL: set_default replaced a value\n");
        ++failed;
    }
    s.set(k, "3");
#if defined(_WIN32)
    if (s.int_or("strata_settings_test_value", 7) != 3) {
        std::printf("FAIL: Windows setting names were case sensitive\n");
        ++failed;
    }
#endif
    const char* env = std::getenv(variable.c_str());
    if (std::strcmp(before, "4294967296") != 0 || env == nullptr || std::strcmp(env, "3") != 0) {
        std::printf("FAIL: a change moved an old value or did not reach the environment\n");
        ++failed;
    }
    s.unset(k);
    s.set_default(k, "5");
    if (s.int_or(k, 7) != 5 || std::getenv(variable.c_str()) == nullptr) {
        std::printf("FAIL: set_default did not fill a missing value\n");
        ++failed;
    }
    s.unset(k);
    if (std::getenv(variable.c_str()) != nullptr || s.text(k) != nullptr) {
        std::printf("FAIL: unset left a value\n");
        ++failed;
    }
    OneSetting one;
    strata::install_settings(&one);
    if (strata::settings().int_or("ONE", 0) != 7 || strata::install_settings(nullptr) != &one ||
        &strata::settings() != &s) {
        std::printf("FAIL: install_settings\n");
        ++failed;
    }
    std::printf("settings_test: %d failed\n", failed);
    return failed == 0 ? 0 : 1;
}
