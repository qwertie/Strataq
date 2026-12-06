// include/strata/base/gpu/runtime_calls.hpp - stand-ins for the CUDA runtime's copies, waits, events and streams, which
// code above this layer calls instead of the runtime (docs/ARCHITECTURE.md).  Each has its runtime call's parameters and
// result, so that a call site changes only its name, and calls it unchanged; HIP builds reach HIP through the hip_compat
// headers.  What they add is one place where a tool can watch these calls: see set_call_hook.
#pragma once

#include <atomic>
#include <cstddef>

#include <cuda_runtime.h>

namespace strata::gpu {

/// What a runtime call that a CallHook sees does.
enum class CallKind : unsigned char {
    copy,    ///< copies memory (cudaMemcpy*)
    set,     ///< fills memory with a byte (cudaMemset*)
    sync,    ///< waits for, or asks about, queued work (cudaDeviceSynchronize, cudaStreamWaitEvent, cudaEventQuery, ...)
    event,   ///< creates, records, destroys or times an event
    stream,  ///< creates or destroys a stream
};

/// Watches the stand-ins' runtime calls: it is called on the calling thread just before a call (`done` false) and just
/// after it (`done` true).  `name` is the runtime function's CUDA name.  Several threads may call it at once; it must
/// not throw or call a stand-in itself.
using CallHook = void (*)(CallKind kind, const char* name, bool done);

/// The hook set_call_hook installed; nullptr (the default) watches nothing.
inline std::atomic<CallHook> g_call_hook{nullptr};

/// Installs a hook that sees every later stand-in call of the process (nullptr: none).  With none, a stand-in costs
/// one load and one branch beyond its runtime call.  Removing a hook does not wait for the calls it is watching: what
/// it uses must outlive them.
inline void set_call_hook(CallHook hook) { g_call_hook.store(hook, std::memory_order_release); }

/// Makes `call` (a runtime call), telling the installed hook, if any, before and after it.
template <class Call>
inline cudaError_t observe_call(CallKind kind, const char* name, const Call& call) {
    const CallHook hook = g_call_hook.load(std::memory_order_acquire);
    if (hook == nullptr)
        return call();
    hook(kind, name, false);
    const cudaError_t e = call();
    hook(kind, name, true);
    return e;
}

// Copies

inline cudaError_t copy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
    return observe_call(CallKind::copy, "cudaMemcpy", [&] { return cudaMemcpy(dst, src, count, kind); });
}
inline cudaError_t copy_async(void* dst, const void* src, size_t count, cudaMemcpyKind kind,
                              cudaStream_t stream = 0) {
    return observe_call(CallKind::copy, "cudaMemcpyAsync",
                        [&] { return cudaMemcpyAsync(dst, src, count, kind, stream); });
}
inline cudaError_t copy_2d(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height,
                           cudaMemcpyKind kind) {
    return observe_call(CallKind::copy, "cudaMemcpy2D",
                        [&] { return cudaMemcpy2D(dst, dpitch, src, spitch, width, height, kind); });
}
inline cudaError_t copy_2d_async(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width,
                                 size_t height, cudaMemcpyKind kind, cudaStream_t stream = 0) {
    return observe_call(CallKind::copy, "cudaMemcpy2DAsync",
                        [&] { return cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, kind, stream); });
}
inline cudaError_t copy_peer(void* dst, int dst_device, const void* src, int src_device, size_t count) {
    return observe_call(CallKind::copy, "cudaMemcpyPeer",
                        [&] { return cudaMemcpyPeer(dst, dst_device, src, src_device, count); });
}
inline cudaError_t copy_peer_async(void* dst, int dst_device, const void* src, int src_device, size_t count,
                                   cudaStream_t stream = 0) {
    return observe_call(CallKind::copy, "cudaMemcpyPeerAsync",
                        [&] { return cudaMemcpyPeerAsync(dst, dst_device, src, src_device, count, stream); });
}
/// `symbol` is a __device__ or __constant__ variable, as for cudaMemcpyToSymbol.
template <class T>
inline cudaError_t copy_to_symbol(const T& symbol, const void* src, size_t count, size_t offset = 0,
                                  cudaMemcpyKind kind = cudaMemcpyHostToDevice) {
    return observe_call(CallKind::copy, "cudaMemcpyToSymbol",
                        [&] { return cudaMemcpyToSymbol(symbol, src, count, offset, kind); });
}
template <class T>
inline cudaError_t copy_from_symbol(void* dst, const T& symbol, size_t count, size_t offset = 0,
                                    cudaMemcpyKind kind = cudaMemcpyDeviceToHost) {
    return observe_call(CallKind::copy, "cudaMemcpyFromSymbol",
                        [&] { return cudaMemcpyFromSymbol(dst, symbol, count, offset, kind); });
}
inline cudaError_t set_bytes(void* p, int value, size_t count) {
    return observe_call(CallKind::set, "cudaMemset", [&] { return cudaMemset(p, value, count); });
}
inline cudaError_t set_bytes_async(void* p, int value, size_t count, cudaStream_t stream = 0) {
    return observe_call(CallKind::set, "cudaMemsetAsync", [&] { return cudaMemsetAsync(p, value, count, stream); });
}

// Waits

inline cudaError_t synchronize_device() {
    return observe_call(CallKind::sync, "cudaDeviceSynchronize", [] { return cudaDeviceSynchronize(); });
}
inline cudaError_t synchronize_stream(cudaStream_t stream) {
    return observe_call(CallKind::sync, "cudaStreamSynchronize", [&] { return cudaStreamSynchronize(stream); });
}
inline cudaError_t synchronize_event(cudaEvent_t event) {
    return observe_call(CallKind::sync, "cudaEventSynchronize", [&] { return cudaEventSynchronize(event); });
}
/// Makes later work on `stream` wait for `event` without blocking the host (cudaStreamWaitEvent).
inline cudaError_t queue_wait_for_event(cudaStream_t stream, cudaEvent_t event, unsigned int flags = 0) {
    return observe_call(CallKind::sync, "cudaStreamWaitEvent",
                        [&] { return cudaStreamWaitEvent(stream, event, flags); });
}
inline cudaError_t query_event(cudaEvent_t event) {
    return observe_call(CallKind::sync, "cudaEventQuery", [&] { return cudaEventQuery(event); });
}
inline cudaError_t query_stream(cudaStream_t stream) {
    return observe_call(CallKind::sync, "cudaStreamQuery", [&] { return cudaStreamQuery(stream); });
}

// Events

inline cudaError_t create_event(cudaEvent_t* event) {
    return observe_call(CallKind::event, "cudaEventCreate", [&] { return cudaEventCreate(event); });
}
inline cudaError_t create_event_with_flags(cudaEvent_t* event, unsigned int flags) {
    return observe_call(CallKind::event, "cudaEventCreateWithFlags",
                        [&] { return cudaEventCreateWithFlags(event, flags); });
}
inline cudaError_t record_event(cudaEvent_t event, cudaStream_t stream = 0) {
    return observe_call(CallKind::event, "cudaEventRecord", [&] { return cudaEventRecord(event, stream); });
}
inline cudaError_t destroy_event(cudaEvent_t event) {
    return observe_call(CallKind::event, "cudaEventDestroy", [&] { return cudaEventDestroy(event); });
}
/// Gets the milliseconds between two recorded events into `ms` (cudaEventElapsedTime).
inline cudaError_t get_elapsed_time(float* ms, cudaEvent_t start, cudaEvent_t end) {
    return observe_call(CallKind::event, "cudaEventElapsedTime", [&] { return cudaEventElapsedTime(ms, start, end); });
}

// Streams

inline cudaError_t create_stream(cudaStream_t* stream) {
    return observe_call(CallKind::stream, "cudaStreamCreate", [&] { return cudaStreamCreate(stream); });
}
inline cudaError_t create_stream_with_flags(cudaStream_t* stream, unsigned int flags) {
    return observe_call(CallKind::stream, "cudaStreamCreateWithFlags",
                        [&] { return cudaStreamCreateWithFlags(stream, flags); });
}
inline cudaError_t create_stream_with_priority(cudaStream_t* stream, unsigned int flags, int priority) {
    return observe_call(CallKind::stream, "cudaStreamCreateWithPriority",
                        [&] { return cudaStreamCreateWithPriority(stream, flags, priority); });
}
inline cudaError_t destroy_stream(cudaStream_t stream) {
    return observe_call(CallKind::stream, "cudaStreamDestroy", [&] { return cudaStreamDestroy(stream); });
}

}  // namespace strata::gpu
