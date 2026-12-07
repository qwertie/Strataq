// runtime_calls_test: the stand-ins of include/strata/base/gpu/runtime_calls.hpp tell an installed hook about each call,
// once before and once after it, with its kind, and tell nothing once the hook is removed.  Skips without a GPU.
#include "strata/base/gpu/runtime_calls.hpp"

#include <cstdio>
#include <cstring>

namespace {

int g_before[5], g_after[5];
const char* g_last_name = nullptr;

void count_call(strata::gpu::CallKind kind, const char* name, bool done) {
    (done ? g_after : g_before)[(int) kind]++;
    g_last_name = name;
}

}  // namespace

int main() {
    namespace gpu = strata::gpu;
    using Kind = gpu::CallKind;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("runtime_calls_test: no GPU, skipped\n");
        return 77;
    }
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        std::printf("%-5s %s\n", ok ? "ok" : "FAIL", what);
        failures += !ok;
    };
    gpu::set_call_hook(count_call);
    cudaStream_t stream = nullptr;
    cudaEvent_t event = nullptr;
    int host = 7, device_copy = 0;
    void* device = nullptr;
    check(cudaMalloc(&device, sizeof host) == cudaSuccess, "cudaMalloc (not watched)");
    check(gpu::create_stream_with_flags(&stream, cudaStreamNonBlocking) == cudaSuccess, "create_stream_with_flags");
    check(gpu::create_event(&event) == cudaSuccess, "create_event");
    check(gpu::set_bytes_async(device, 0, sizeof host, stream) == cudaSuccess, "set_bytes_async");
    check(gpu::copy_async(device, &host, sizeof host, cudaMemcpyHostToDevice, stream) == cudaSuccess, "copy_async");
    check(gpu::record_event(event, stream) == cudaSuccess, "record_event");
    check(gpu::synchronize_event(event) == cudaSuccess, "synchronize_event");
    check(gpu::copy(&device_copy, device, sizeof host, cudaMemcpyDeviceToHost) == cudaSuccess && device_copy == 7,
          "copy brings the value back");
    check(std::strcmp(g_last_name, "cudaMemcpy") == 0, "the hook gets the CUDA name");
    const int expected[5] = {2, 1, 1, 2, 1};   // copy, set, sync, event, stream
    bool counts_ok = true;
    for (int k = 0; k < 5; ++k)
        counts_ok = counts_ok && g_before[k] == expected[k] && g_after[k] == expected[k];
    check(counts_ok, "each kind seen before and after each call");
    gpu::set_call_hook(nullptr);
    check(gpu::destroy_event(event) == cudaSuccess && gpu::destroy_stream(stream) == cudaSuccess, "destroy");
    check(g_before[(int) Kind::event] == 2 && g_before[(int) Kind::stream] == 1, "no calls seen without a hook");
    (void) cudaFree(device);
    std::printf("runtime_calls_test: %d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
