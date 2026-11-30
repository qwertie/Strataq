#pragma once

#include "strata/common/kernels/window_limits.hpp"

#include <cstdint>

namespace strata::kernels {

/// Bounds the token rows accepted by the grouped expert kernels and speculative verifier: one verify / batch window's
/// rows (8; 16 in the CUDA / HIP builds, window_limits.hpp).  A window of up to kVerifyNarrowT rows runs the kernels
/// it always ran.
inline constexpr int kVerifyMaxT = kWindowMaxT;

/// Records the device clock in nanoseconds for a captured window's profiler.
void gpu_stamp(unsigned long long* buf, int i, void* stream);

/// Publishes the device clock to mapped host memory after preceding stream work is visible to the host.
/// The verifier polls this word without synchronizing the stream, which may have a gated window queued next.
void publish_gpu_stamp(unsigned long long* buf, int i, void* stream);

}  // namespace strata::kernels
