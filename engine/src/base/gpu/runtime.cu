#include "strata/base/gpu/managed_memory.hpp"
// src/base/gpu/runtime.cu - runtime.hpp on the CUDA runtime (HIP through the hip_compat headers).
#include "strata/base/gpu/runtime.hpp"

#include "strata/base/gpu/runtime_calls.hpp"

namespace strata::core {

void* gpu_alloc_zeroed(size_t bytes, const char* label) {
    void* p = gpu_alloc(bytes, label);
    if (p == nullptr)
        return nullptr;
    if (gpu::set_bytes(p, 0, bytes) == cudaSuccess) return p;
    (void) strata::core::release_device(p);
    return nullptr;
}

void* gpu_alloc(size_t bytes, const char* label) {
    void* p = nullptr;
    return strata::core::allocate_device(&p, bytes,
        {"other", "Device allocations", label}) == cudaSuccess ? p : nullptr;
}

void gpu_free(void* p) { (void) strata::core::release_device(p); }

bool gpu_copy_2d_async(void* dst, size_t dst_pitch, const void* src, size_t src_pitch, size_t width, size_t height,
                       void* stream) {
    // one row as a plain copy: HIP's 2D copy of pageable host memory is not ordered like the 1D one
    const cudaError_t e = height == 1
        ? gpu::copy_async(dst, src, width, cudaMemcpyDefault, (cudaStream_t) stream)
        : gpu::copy_2d_async(dst, dst_pitch, src, src_pitch, width, height, cudaMemcpyDefault, (cudaStream_t) stream);
    return e == cudaSuccess;
}

bool gpu_memset_async(void* p, int value, size_t bytes, void* stream) {
    return gpu::set_bytes_async(p, value, bytes, (cudaStream_t) stream) == cudaSuccess;
}

bool gpu_stream_synchronize(void* stream) {
    return gpu::synchronize_stream((cudaStream_t) stream) == cudaSuccess;
}

void* gpu_stream_create() {
    cudaStream_t s = nullptr;
    if (gpu::create_stream_with_flags(&s, cudaStreamNonBlocking) == cudaSuccess)
        return (void*) s;
    (void) cudaGetLastError();
    return nullptr;
}

void gpu_stream_destroy(void* stream) { (void) gpu::destroy_stream((cudaStream_t) stream); }

int gpu_stream_query(void* stream) {
    const cudaError_t e = gpu::query_stream((cudaStream_t) stream);
    if (e == cudaSuccess)
        return 1;
    if (e == cudaErrorNotReady) {
        (void) cudaGetLastError();   // (not an error of the next call)
        return 0;
    }
    return -1;
}

void* gpu_event_create() {
    cudaEvent_t e = nullptr;
    if (gpu::create_event_with_flags(&e, cudaEventDisableTiming) == cudaSuccess)
        return (void*) e;
    (void) cudaGetLastError();
    return nullptr;
}

void gpu_event_destroy(void* event) {
    if (event)
        (void) gpu::destroy_event((cudaEvent_t) event);
}

bool gpu_event_record(void* event, void* stream) {
    return gpu::record_event((cudaEvent_t) event, (cudaStream_t) stream) == cudaSuccess;
}

bool gpu_stream_wait_event(void* stream, void* event) {
    return gpu::queue_wait_for_event((cudaStream_t) stream, (cudaEvent_t) event) == cudaSuccess;
}

bool gpu_event_synchronize(void* event) { return gpu::synchronize_event((cudaEvent_t) event) == cudaSuccess; }

bool gpu_copy(void* dst, const void* src, size_t bytes) {
    if (gpu::copy(dst, src, bytes, cudaMemcpyDefault) == cudaSuccess)
        return true;
    (void) cudaGetLastError();   // reported by the return value: do not leave it for the next launch check to blame
    return false;
}

void* gpu_host_alloc_mapped(size_t bytes, void** device_view) {
    void* p = nullptr;
    if (strata::core::allocate_host(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable,
        {"other", "Device allocations", "Engine buffers"}) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    if (cudaHostGetDevicePointer(device_view, p, 0) == cudaSuccess)
        return p;
    (void) strata::core::release_host(p);
    return nullptr;
}

void gpu_host_free(void* p) { (void) strata::core::release_host(p); }

bool gpu_set_device(int device) { return cudaSetDevice(device) == cudaSuccess; }

int gpu_get_device() {
    int device = 0;
    (void) cudaGetDevice(&device);
    return device;
}

std::string get_lost_context_error() {
    const cudaError_t sticky = cudaPeekAtLastError();
    if (sticky == cudaSuccess)
        return {};
    std::string text = cudaGetErrorString(sticky);
    return is_context_lost_error(text) ? text : std::string();
}

}  // namespace strata::core
