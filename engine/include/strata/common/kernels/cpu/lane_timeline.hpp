// include/strata/common/kernels/cpu/lane_timeline.hpp - a debug timeline of the CPU-expert lane's requests.
//
// With the setting lane-timeline=FILE (off by default), the lane, the expert dispatch and the pool stamp each step of
// a request into one record, and the lane appends it to FILE as a line once it has answered. It shows where a layer's
// CPU time goes between the kernels: the hand-out to the workers, their wake-up, uneven tasks, the barriers.
#pragma once

#include "strata/base/platform/cpu_relax.hpp"
#include "strata/base/settings.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>
#if defined(_MSC_VER)
#include <intrin.h>      // __rdtsc
#elif defined(STRATA_X86)
#include <x86intrin.h>   // __rdtsc (Clang's immintrin.h does not declare it)
#endif

namespace strata::kernels::cpu {

/// Gets the timeline's clock in nanoseconds: on x86 the time stamp counter scaled to steady_clock, which reads in a
/// few ns (steady_clock itself is a 1.6 us system call where the kernel's clock source is the HPET).
inline int64_t timeline_now_ns();

/// The steps of one lane request, as timeline_now_ns() stamps (0: the step did not happen).  The lane's thread writes
/// the request's fields; each pool thread writes only its own `Thread` slots, while a phase runs.
struct LaneTimeline {
    /// pool phases recorded per request (the two-phase native layer: gate/up, down; the one-batch layer has one)
    static constexpr int kPhases = 2;
    static constexpr int kThreads = 32;  ///< pool threads recorded (workers by index, then the lane's own thread)
    int64_t seen = 0;           ///< the lane saw the request
    int64_t plan = 0, actq = 0, jobs = 0, run = 0;   ///< the dispatch's plan, activations and jobs ended; pool ended
    int64_t answered = 0;       ///< the answer's flag was written
    int layer = 0, tokens = 0;  ///< the request's layer and its token count
    int experts = 0, entries = 0;   ///< distinct experts the pool ran, and their (token, expert) pairs
    int64_t bytes = 0;          ///< expert bytes the pool read
    int phases = 0;             ///< pool phases the request ran (beyond kPhases are counted, not recorded)
    int threads = 0;            ///< pool threads that may drain (workers and, last, the lane's thread)
    int64_t quant0 = 0, quant1 = 0;   ///< the serial quantization between the first two phases
    struct Phase {
        int64_t wait = 0, pub = 0, done = 0, parked = 0;   ///< wait for parked workers, publish, all done, re-parked
        int tasks = 0;   ///< tasks the phase handed out
    } phase[kPhases];
    struct alignas(64) Thread {
        int64_t first = 0, last = 0, busy = 0;   ///< its first task's start, its last task's end, its time in tasks
        int tasks = 0;   ///< tasks it ran in the phase
    } thread[kPhases][kThreads];

    /// Gets the record of the request in flight, or null when the setting is off.
    static LaneTimeline* get();
    /// Clears the record for a new request seen at `now`.
    void begin(int64_t now);
    /// Appends the record as one line to the setting's file (with a header line first).
    void write();
};

namespace detail {
/// Gets steady_clock's time in nanoseconds: timeline_now_ns's calibration, and its clock off x86.
inline int64_t steady_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
}  // namespace detail

inline int64_t timeline_now_ns() {
#if defined(STRATA_X86)
    static const double ns_per_tick = [] {
        const int64_t t0 = detail::steady_now_ns();
        const uint64_t c0 = __rdtsc();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        return (double) (detail::steady_now_ns() - t0) / (double) (__rdtsc() - c0);
    }();
    return (int64_t) ((double) __rdtsc() * ns_per_tick);
#else
    return detail::steady_now_ns();
#endif
}

inline LaneTimeline* LaneTimeline::get() {
    static LaneTimeline* const t = strata::settings().text("lane-timeline") != nullptr ? new LaneTimeline : nullptr;
    return t;
}

inline void LaneTimeline::begin(int64_t now) {
    *this = LaneTimeline{};
    seen = now;
}

inline void LaneTimeline::write() {
    static std::FILE* const f = [] {
        std::FILE* out = std::fopen(strata::settings().text("lane-timeline"), "a");
        if (out != nullptr) {
            std::fprintf(out, "# lane-timeline: seen_ns, then ns after it: plan actq jobs run answered | layer tokens "
                              "experts entries bytes phases threads quant0 quant1 | per phase: wait pub done parked "
                              "tasks | per phase and thread: first last busy tasks\n");
        }
        return out;
    }();
    if (f == nullptr)
        return;
    auto at = [&](int64_t t) { return (long long) (t != 0 ? t - seen : -1); };
    std::fprintf(f, "%lld %lld %lld %lld %lld %lld | %d %d %d %d %lld %d %d %lld %lld |", (long long) seen, at(plan),
                 at(actq), at(jobs), at(run), at(answered), layer, tokens, experts, entries, (long long) bytes, phases,
                 threads, at(quant0), at(quant1));
    const int np = phases < kPhases ? phases : kPhases;
    for (int p = 0; p < np; ++p)
        std::fprintf(f, " %lld %lld %lld %lld %d", at(phase[p].wait), at(phase[p].pub), at(phase[p].done),
                     at(phase[p].parked), phase[p].tasks);
    std::fputs(" |", f);
    for (int p = 0; p < np; ++p)
        for (int i = 0; i < threads && i < kThreads; ++i) {
            const Thread& t = thread[p][i];
            std::fprintf(f, " %lld %lld %lld %d", at(t.first), at(t.last), (long long) t.busy, t.tasks);
        }
    std::fputc('\n', f);
}

}  // namespace strata::kernels::cpu
