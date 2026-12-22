// include/strata/base/json.hpp - writes JSON text: objects and arrays built field by field. There is no reader.
//
//     Json::object().add("id", "r1").add("tokens", Json::array().add(15).add(16)).text()
//     // {"id":"r1","tokens":[15,16]}
#pragma once

#include <charconv>
#include <cmath>
#include <concepts>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace strata {

/// A JSON object or array under construction. A field added as an empty std::optional is left out.
class Json {
public:
    static Json object() { return Json('{', '}'); }
    static Json array() { return Json('[', ']'); }

    /// Adds field `key` to an object.
    template <class T>
    Json& add(std::string_view key, const T& value) {
        start_item();
        put(key);
        text_ += ':';
        put(value);
        return *this;
    }
    template <class T>
    Json& add(std::string_view key, const std::optional<T>& value) {
        return value ? add(key, *value) : *this;
    }
    /// Adds an item to an array.
    template <class T>
    Json& add(const T& value) {
        start_item();
        put(value);
        return *this;
    }
    /// Makes a value of JSON `text` written before.
    static Json raw(const std::string& text) {
        Json out(text.front(), text.back());
        out.text_ = text.substr(0, text.size() - 1);
        return out;
    }
    /// Appends the fields or items of `other`, which is of the same kind.
    Json& add_all(const Json& other) {
        if (other.text_.size() > 1) {
            start_item();
            text_.append(other.text_, 1);
        }
        return *this;
    }
    bool is_empty() const { return text_.size() == 1; }
    std::string text() const { return text_ + close_; }

    /// Makes an array of the items of `list`.
    template <class List>
    static Json make_array(const List& list) {
        Json out = array();
        for (const auto& item : list)
            out.add(item);
        return out;
    }

private:
    Json(char open, char close) : text_(1, open), close_(close) {}

    void start_item() {
        if (text_.size() > 1)
            text_ += ',';
    }
    void put(const Json& value) { text_ += value.text(); }
    void put(std::nullptr_t) { text_ += "null"; }
    template <std::same_as<bool> T>
    void put(T value) { text_ += value ? "true" : "false"; }
    template <class T>
        requires std::is_arithmetic_v<T> && (!std::same_as<T, bool>)
    void put(T value) {
        if constexpr (std::is_floating_point_v<T>)
            if (!std::isfinite(value))
                return put(nullptr);
        char buf[32];
        text_.append(buf, std::to_chars(buf, buf + sizeof buf, value).ptr);
    }
    void put(std::string_view value);
    void put(const char* value) { put(std::string_view(value)); }
    void put(const std::string& value) { put(std::string_view(value)); }

    std::string text_;
    char close_;
};

inline void Json::put(std::string_view value) {
    static constexpr char kHex[] = "0123456789abcdef";
    text_ += '"';
    for (const char c : value) {
        if (c == '"' || c == '\\')
            (text_ += '\\') += c;
        else if ((unsigned char) c < 0x20)
            (((text_ += "\\u00") += kHex[(unsigned char) c >> 4]) += kHex[c & 15]);
        else
            text_ += c;
    }
    text_ += '"';
}

}  // namespace strata
