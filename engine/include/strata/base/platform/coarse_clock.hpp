// include/strata/base/platform/coarse_clock.hpp - clocks that are cheap to read on every OS: a coarse millisecond
// clock and a precise nanosecond one.
#pragma once

#include "strata/base/platform/cpu_relax.hpp"   // STRATA_X86

#include <chrono>
#include <cstdint>
#include <ctime>
#include <thread>
#if defined(__linux__) && defined(STRATA_X86)
#include <x86intrin.h>   // __rdtsc (Clang's immintrin.h does not declare it)
#endif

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

/// Gets steady_clock's time in nanoseconds.
inline int64_t steady_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

/// Gets a monotonic time in nanoseconds that is precise and cheap to read, for timing parts of the token path.  On
/// Linux x86, where steady_clock can be the HPET's system call (coarse_now_ms), it is the time stamp counter (~9 ns
/// a read), scaled by a calibration against steady_clock for which the first call sleeps 20 ms.  Elsewhere it is
/// steady_clock.  The counters of two CPUs may disagree slightly, so a difference is only exact on a pinned thread.
inline int64_t fast_now_ns() {
#if defined(__linux__) && defined(STRATA_X86)
    static const double ns_per_tick = [] {
        const int64_t t0 = steady_now_ns();
        const uint64_t c0 = __rdtsc();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        return (double) (steady_now_ns() - t0) / (double) (__rdtsc() - c0);
    }();
    return (int64_t) ((double) __rdtsc() * ns_per_tick);
#else
    return steady_now_ns();
#endif
}

}  // namespace strata::platform
