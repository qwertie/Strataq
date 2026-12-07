// include/strata/base/settings.hpp - the one reader of the engines' settings (docs/ARCHITECTURE.md, "One settings
// reader"). Engine and model code asks `strata::settings()` for a setting by its name, such as "gpu-experts-only",
// instead of calling getenv, and each kind of value is read one way, here. It knows no setting's name: those are listed
// in src/common/settings_list.cpp, which also takes them from the command line.
//
// Header-only, so that every program and test that compiles a file reading a setting gets the reader without a
// library to link.
#pragma once

#include <atomic>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <vector>

#if !defined(_WIN32)
extern "C" char** environ;
#endif

namespace strata {

/// Tells whether `name` is the name of a Strata setting: lower-case words of letters and digits joined by '-'.
inline bool is_setting_name(std::string_view name) {
    if (name.empty() || name.front() == '-' || name.back() == '-' || name.find("--") != std::string_view::npos)
        return false;
    for (const char c : name) {
        if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-'))
            return false;
    }
    return true;
}

/// Gets the environment variable that holds setting `name`: STRATA_ and the name in capitals, '_' for '-'
/// ("gpu-experts-only": STRATA_GPU_EXPERTS_ONLY). Any other `name`, such as CUDA_VISIBLE_DEVICES, is a variable of
/// another program and is returned as it is.
inline std::string get_variable_name(std::string_view name) {
    if (!is_setting_name(name))
        return std::string(name);
    std::string out = "STRATA_";
    for (const char c : name)
        out += c == '-' ? '_' : c >= 'a' && c <= 'z' ? static_cast<char>(c - 'a' + 'A') : c;
    return out;
}

/// Gets the setting that environment variable `variable` holds ("STRATA_GPU_EXPERTS_ONLY": "gpu-experts-only"), or ""
/// when it holds none.
inline std::string get_setting_name(std::string_view variable) {
    if (variable.substr(0, 7) != "STRATA_")
        return "";
    std::string out;
    for (const char c : variable.substr(7))
        out += c == '_' ? '-' : c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
    return is_setting_name(out) ? out : "";
}

/// A source of named settings, such as the environment variables of the process. Code reads it through
/// `settings()`; tests can install their own source with `install_settings`.
///
/// A setting is named as `is_setting_name` says and kept in the variable `get_variable_name` gives; any other name is
/// read as a variable of another program. The typed readers give one meaning to each kind of value. A switch is on for
/// `1`, `y` or `Y` and off for `0`, `n` or `N`; a number is the whole text (spaces around it allowed). Any other value
/// is reported once per setting on stderr, and the reader returns its default.
class Settings {
public:
    virtual ~Settings() = default;

    /// Gets the value of setting `name`, or nullptr when it has none or an empty one. The text stays valid while this
    /// source lives, also after the setting changes.
    const char* text(const char* name) const { return variable_text(get_variable_name(name).c_str()); }
    /// Gives setting `name` the value `value`; nullptr or "" removes it.
    void set(const char* name, const char* value) { set_variable(get_variable_name(name).c_str(), value); }
    /// Removes setting `name`.
    void unset(const char* name) { set(name, nullptr); }
    /// Gets the environment variables that have a value.
    virtual std::vector<std::string> variable_names() const = 0;

    /// Gives setting `name` the value `value` unless it has one: a default that the person's own choice overrides.
    /// Returns whether it gave the value. Callers serialize this with other writes to the same setting.
    bool set_default(const char* name, const char* value) {
        if (text(name) != nullptr)
            return false;
        set(name, value);
        return true;
    }

    /// Gets switch `name`: true when on, false when off, `dflt` when it has no value or one that is not a switch.
    bool is_on(const char* name, bool dflt) const {
        const int v = tri(name);
        return v < 0 ? dflt : v != 0;
    }

    /// Gets switch `name` as 1 (on), 0 (off) or -1 (no value, or one that is not a switch).
    int tri(const char* name) const {
        const char* raw = text(name);
        if (raw == nullptr)
            return -1;
        const std::string_view v = trimmed(raw);
        if (v.size() == 1) {
            switch (v[0]) {
                case '1': case 'y': case 'Y': return 1;
                case '0': case 'n': case 'N': return 0;
            }
        }
        warn_once(name, "is not 1, 0, Y or N");
        return -1;
    }

    /// Gets setting `name` as a whole number, or `dflt` when it has no value or one that is not a number in range.
    int int_or(const char* name, int dflt) const {
        const long long v = i64_or(name, dflt);
        if (v >= INT_MIN && v <= INT_MAX)
            return static_cast<int>(v);
        warn_once(name, "is out of range");
        return dflt;
    }

    /// Gets setting `name` as a 64-bit whole number, or `dflt` when it has no value or one that is not a number.
    long long i64_or(const char* name, long long dflt) const {
        return parse_or(name, dflt, "is not a whole number", [](const char* s, char** end) {
            return std::strtoll(s, end, 10);
        });
    }

    /// Gets setting `name` as a decimal number, or `dflt` when it has no value or one that is not a number.
    double double_or(const char* name, double dflt) const {
        const double v = parse_or(name, dflt, "is not a number", [](const char* s, char** end) {
            return std::strtod(s, end);
        });
        if (std::isfinite(v))
            return v;
        warn_once(name, "is not a finite number");
        return dflt;
    }

private:
    /// Gets `s` without the spaces and tabs around it; empty for nullptr.
    static std::string_view trimmed(const char* s) {
        std::string_view v = s != nullptr ? std::string_view(s) : std::string_view();
        while (!v.empty() && (v.front() == ' ' || v.front() == '\t'))
            v.remove_prefix(1);
        while (!v.empty() && (v.back() == ' ' || v.back() == '\t'))
            v.remove_suffix(1);
        return v;
    }

    /// Reads setting `name` with `parse` (a strtoll-like function), requiring it to take the whole trimmed text.
    template <class T, class Parse>
    T parse_or(const char* name, T dflt, const char* problem, Parse parse) const {
        const char* raw = text(name);
        if (raw == nullptr)
            return dflt;
        const std::string v(trimmed(raw));
        char* end = nullptr;
        errno = 0;
        const T x = parse(v.c_str(), &end);
        if (end != v.c_str() && end == v.c_str() + v.size() && errno != ERANGE)
            return x;
        warn_once(name, problem);
        return dflt;
    }

    /// Says on stderr, once per setting in the process, that the value of `name` is ignored because it `problem`.
    void warn_once(const char* name, const char* problem) const {
        static std::mutex lock;
        static std::set<std::string, std::less<>> warned;
        std::lock_guard<std::mutex> hold(lock);
        if (warned.emplace(name).second) {
            const char* value = text(name);
            std::fprintf(stderr, "strata: %s=\"%s\" %s; using the default\n", get_variable_name(name).c_str(),
                         value != nullptr ? value : "", problem);
        }
    }

protected:
    /// Gets the value of environment variable `variable`, as `text` describes.
    virtual const char* variable_text(const char* variable) const = 0;
    /// Gives environment variable `variable` the value `value`, as `set` describes.
    virtual void set_variable(const char* variable, const char* value) = 0;
};

/// Settings read from a copy of the environment, taken when the source is made, plus what the process sets. A change
/// is also made in the environment, which the GPU runtime and the programs the engine starts read.
class EnvironmentSettings final : public Settings {
public:
    EnvironmentSettings() {
#if defined(_WIN32)
        if (_environ == nullptr) {   // a read makes the C library build its narrow copy of the environment
            char* path = nullptr;
            size_t size = 0;
            _dupenv_s(&path, &size, "PATH");
            std::free(path);
        }
        char** env = _environ;
#else
        char** env = environ;
#endif
        for (; env != nullptr && *env != nullptr; ++env) {
            const char* eq = std::strchr(*env, '=');
            if (eq != nullptr && eq != *env)   // Windows keeps entries such as "=C:=C:\dir", which have no name
                keep(std::string(*env, eq - *env), eq + 1);
        }
    }

    std::vector<std::string> variable_names() const override {
        std::shared_lock<std::shared_mutex> hold(lock_);
        std::vector<std::string> out;
        for (const auto& kv : values_)
            out.push_back(kv.first);
        return out;
    }

protected:
    const char* variable_text(const char* name) const override {
        std::shared_lock<std::shared_mutex> hold(lock_);
        const auto it = values_.find(get_name(name));
        return it != values_.end() ? it->second : nullptr;
    }

    void set_variable(const char* name, const char* value) override {
        const bool has = value != nullptr && value[0] != '\0';
        std::unique_lock<std::shared_mutex> hold(lock_);
        if (has)
            keep(name, value);
        else
            values_.erase(get_name(name));
#if defined(_WIN32)
        _putenv_s(name, has ? value : "");
#else
        if (has)
            setenv(name, value, 1);
        else
            unsetenv(name);
#endif
    }

private:
    /// Stores `value` for `name` (with the lock held or during construction); an empty value is no value.
    void keep(std::string name, const char* value) {
        if (value[0] == '\0')
            return;
        values_[get_name(name)] = texts_.emplace_back(value).c_str();
    }

    /// Uses Windows' case-insensitive spelling for environment names.
    static std::string get_name(std::string name) {
#if defined(_WIN32)
        for (char& c : name) {
            if (c >= 'a' && c <= 'z')
                c -= 'a' - 'A';
        }
#endif
        return name;
    }

    mutable std::shared_mutex lock_;
    /// Each setting with a value, pointing into texts_.
    std::map<std::string, const char*, std::less<>> values_;
    /// Every value a setting has had; never shrinks, so that a pointer `text` returned stays valid.
    std::deque<std::string> texts_;
};

/// Settings held only in memory, never in the environment: a change checked before it is made (the paged engine's
/// CHANGE_SETTINGS), or a test's.  Not thread-safe.
class MemorySettings final : public Settings {
public:
    std::vector<std::string> variable_names() const override {
        std::vector<std::string> out;
        for (const auto& kv : values_)
            out.push_back(kv.first);
        return out;
    }

protected:
    const char* variable_text(const char* variable) const override {
        const auto it = values_.find(variable);
        return it != values_.end() ? it->second : nullptr;
    }
    void set_variable(const char* variable, const char* value) override {
        if (value != nullptr && value[0] != '\0')
            values_[variable] = texts_.emplace_back(value).c_str();
        else
            values_.erase(variable);
    }

private:
    std::map<std::string, const char*, std::less<>> values_;   ///< each setting with a value, pointing into texts_
    std::deque<std::string> texts_;   ///< every value given; never shrinks, so that a text returned stays valid
};

namespace detail {
/// The source given to install_settings, or nullptr for the environment's.
inline std::atomic<Settings*> installed_settings{nullptr};
}  // namespace detail

/// Gets the settings of this process: the source given to install_settings, else one that reads the environment.
inline Settings& settings() {
    if (Settings* s = detail::installed_settings.load(std::memory_order_acquire))
        return *s;
    static EnvironmentSettings env;
    return env;
}

/// Makes `source` the settings of this process (nullptr: the environment's again) and gets the one it replaces. The
/// caller keeps `source` alive until all reads using it finish, even after replacing it. For tests.
inline Settings* install_settings(Settings* source) {
    return detail::installed_settings.exchange(source, std::memory_order_acq_rel);
}

}  // namespace strata
