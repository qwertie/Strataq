// include/strata/models/common/route_log.hpp - the route log (setting route-log, a measurement aid): the router
// inputs and expert picks of decoded tokens, written to a file for studying offline how early a layer's experts can
// be guessed. Used by strata-q38's verify window and strata-ds41's decode.
#pragma once

#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <mutex>

#include "strata/base/settings.hpp"

namespace strata::models {

/// Gets the file that the route-log setting names, created on the first call, or null when the setting is unset.
inline std::FILE* get_route_log() {
    static std::FILE* const file = [] {
        const char* path = strata::settings().text("route-log");
        return path != nullptr && *path != 0 ? std::fopen(path, "wb") : nullptr;
    }();
    return file;
}

/// Appends a record to the route log, if it is on: its 4-letter `kind`, the count of `head` values, the byte count of
/// `data`, the `head` values, then `data`. Any thread may call it.
inline void write_route_record(const char (&kind)[5], std::initializer_list<int32_t> head, const void* data,
                               size_t bytes) {
    std::FILE* const file = get_route_log();
    if (file == nullptr)
        return;
    static std::mutex lock;
    const std::lock_guard<std::mutex> hold(lock);
    const int32_t sizes[2] = {(int32_t) head.size(), (int32_t) bytes};
    std::fwrite(kind, 1, 4, file);
    std::fwrite(sizes, sizeof(int32_t), 2, file);
    std::fwrite(head.begin(), sizeof(int32_t), head.size(), file);
    std::fwrite(data, 1, bytes, file);
    std::fflush(file);
}

}  // namespace strata::models
