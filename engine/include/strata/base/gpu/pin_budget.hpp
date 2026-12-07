// include/strata/base/gpu/pin_budget.hpp - the page-locked buffers Qwen3.8's engine cannot run without, and how their
// failure is reported.
//
// Windows (WDDM) lets a process page-lock about half the RAM for the GPU (the shared-memory segment).  When that is
// spent, a few-MiB pinned buffer (the verify window's staging, the session's pool staging, the KV copy's tables)
// fails and ends the load; pin_exhausted_hint is the sentence such a failure ends with, so the app can recognise it.
//
// STRATA_TEST_PIN_BUDGET_MIB=N is a TEST knob: it makes the allocations through host_alloc_guarded fail once N MiB are
// outstanding, which is what the WDDM ceiling does on Windows.  It lets Linux reproduce the exhaustion.
#pragma once
#include "strata/base/gpu/managed_memory.hpp"
#include "strata/base/settings.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <mutex>
#include <string>

namespace strata::core {

namespace pin_detail {

/// The simulated pinned-memory ceiling (STRATA_TEST_PIN_BUDGET_MIB) and what host_alloc_guarded charged against it.
struct State {
    std::mutex mu;
    uint64_t sim_budget = 0;      // bytes; 0 = no simulated ceiling
    uint64_t sim_used = 0;
    State() {
        sim_budget = (uint64_t) strata::settings().i64_or("test-pin-budget-mib", 0) << 20;
    }
};
inline State& st() {
    static State s;
    return s;
}

}  // namespace pin_detail

/// Allocates a page-locked buffer the engine cannot run without (cudaHostAlloc), refused once the test ceiling
/// (STRATA_TEST_PIN_BUDGET_MIB) would be passed.  The caller reports a refusal, ending it with pin_exhausted_hint.
inline cudaError_t host_alloc_guarded(void** p, size_t bytes, unsigned flags) {
    auto& s = pin_detail::st();
    std::lock_guard<std::mutex> g(s.mu);
    if (s.sim_budget != 0 && s.sim_used + bytes > s.sim_budget) return cudaErrorMemoryAllocation;
    const cudaError_t e =
        strata::core::allocate_host(p, bytes, flags, {"other", "Device allocations", "Transfer buffers"});
    if (e == cudaSuccess) s.sim_used += bytes;
    else (void) cudaGetLastError();
    return e;
}

/// Gets the sentence every hard failure of a pinned allocation ends with, so the app can recognise it in the log.
inline std::string pin_exhausted_hint() { return "[pinned-memory-exhausted] the OS gave no more page-locked memory"; }

}  // namespace strata::core
