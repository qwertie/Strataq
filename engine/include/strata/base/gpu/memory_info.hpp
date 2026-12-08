#pragma once
// A GPU's memory as the runtime reports it now: its name, size and free bytes, and whether it is integrated (its
// memory is the system RAM, as on Strix Halo).  Used by the engines' answer to GET_MEMORY_USE
// (strata/common/serve/memory_report.hpp).

#include "strata/base/gpu/on_device.hpp"
#include "strata/base/platform/memory.hpp"

#include <cstdint>
#include <optional>
#include <string>

#include <cuda_runtime.h>

namespace strata::core {

/// Reads GPU `device`'s name, total and free bytes and whether it is integrated; what the runtime refuses is left as
/// it was.
inline void read_gpu_memory(int device, std::string& name, uint64_t& total, uint64_t& free, bool& integrated) {
    const OnDevice on(device);
    size_t f = 0, t = 0;
    if (cudaMemGetInfo(&f, &t) == cudaSuccess) {
        total = t;
        free = f;
    } else {
        (void) cudaGetLastError();
    }
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, device) == cudaSuccess)
        name = p.name;
    else
        (void) cudaGetLastError();
#if !defined(STRATA_HIP_GFX906)   // (the gfx906 compat layer has no cudaDevAttrIntegrated; that GPU is discrete)
    int v = 0;
    if (cudaDeviceGetAttribute(&v, cudaDevAttrIntegrated, device) == cudaSuccess)
        integrated = v != 0;
    else
        (void) cudaGetLastError();
#endif
}

/// Reads integrated GPU `device`'s dedicated share (the part of the system RAM the BIOS gives it; past it, the GPU's
/// allocations borrow system RAM, which it reads more slowly) into `share` (platform::gpu_local_memory).  False for a
/// discrete GPU, and where the share is not known (elsewhere than Windows).
inline bool read_share_use(int device, platform::GpuLocalMemory& share) {
    std::string name, why;
    uint64_t total = 0, free = 0;
    bool integrated = false;
    read_gpu_memory(device, name, total, free, integrated);
    cudaDeviceProp p{};
    if (!integrated || cudaGetDeviceProperties(&p, device) != cudaSuccess ||
        !platform::gpu_local_memory(p.luid, share, why)) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

/// Reads GPU `device`'s memory as GET_MEMORY_USE reports it: as read_gpu_memory, except that on an integrated GPU
/// whose dedicated share the display driver states (platform::read_driver_memory_size; Windows only), `total` is that
/// share and `shared` the rest of the runtime's total, the system RAM the GPU may borrow beyond it; `shared` is 0
/// elsewhere.  `free` stays the runtime's, across both; `share` gets the dedicated memory's use (gpu_local_memory)
/// where `shared` is set and Windows answers, and is reset otherwise.
inline void read_reported_gpu_memory(int device, std::string& name, uint64_t& total, uint64_t& shared, uint64_t& free,
                                     bool& integrated, std::optional<platform::GpuLocalMemory>& share) {
    read_gpu_memory(device, name, total, free, integrated);
    shared = 0;
    share.reset();
    cudaDeviceProp p{};
    if (!integrated || cudaGetDeviceProperties(&p, device) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    uint64_t dedicated = 0;
    std::string why;
    if (platform::read_driver_memory_size(p.luid, dedicated, why) && dedicated < total) {
        shared = total - dedicated;
        total = dedicated;
        if (platform::GpuLocalMemory use; platform::gpu_local_memory(p.luid, use, why))
            share = use;
    }
}

}  // namespace strata::core
