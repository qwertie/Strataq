// include/strata/base/platform/coarse_clock.hpp - a millisecond clock that is cheap to read on every OS.
#pragma once

#include <chrono>
#include <cstdint>
#include <ctime>

namespace strata::platform {

/// Gets a monotonic time in milliseconds, for timeouts checked in spin loops, diagnostics and recency stamps.  On
/// Linux it is CLOCK_MONOTONIC_COARSE, which reads in a few ns but moves only once a kernel tick (1-4 ms): where
/// the kernel's clock source is the HPET (a Ryzen 5 5600G whose TSC the kernel distrusts), steady_clock::now() is a
/// system call of 1.6 us.  Elsewhere it is steady_clock, which is cheap there (Windows: QueryPerformanceCounter).
inline int64_t coarse_now_ms() {
#if defined(__linux__) && defined(CLOCK_MONOTONIC_COARSE)
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC_COARSE, &ts);
    return (int64_t) ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
#else
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
#endif
}

}  // namespace strata::platform
