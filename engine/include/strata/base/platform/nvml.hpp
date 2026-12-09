// strata/base/platform/nvml.hpp - NVIDIA's driver library (NVML), loaded at run time: a build needs no NVIDIA SDK and
// still runs where the library is missing (an AMD card, no driver).  Used by the report of a failed GPU allocation
// (gpu/gpu_report.hpp) and by strataq-util's hardware monitor (hardware_monitor.hpp).
#pragma once

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace strata::platform {

/// NVML, opened and initialized for the object's life.  Not open when the library is missing or will not start.
class Nvml {
public:
    Nvml() {
#if defined(_WIN32)
        lib_ = (void*) LoadLibraryA("nvml.dll");
#else
        for (const char* n : {"libnvidia-ml.so.1", "libnvidia-ml.so"})
            if ((lib_ = dlopen(n, RTLD_LAZY | RTLD_LOCAL)) != nullptr)
                break;
#endif
        const auto init = find<int (*)()>("nvmlInit_v2");
        if (init == nullptr || init() != 0)
            close();
    }
    ~Nvml() {
        if (const auto shutdown = find<int (*)()>("nvmlShutdown"))
            shutdown();
        close();
    }
    Nvml(const Nvml&) = delete;
    Nvml& operator=(const Nvml&) = delete;

    bool is_open() const { return lib_ != nullptr; }
    /// Gets NVML's function `name` as a `Call`; null when NVML is not open or lacks it.
    template <typename Call>
    Call find(const char* name) const {
        if (lib_ == nullptr)
            return nullptr;
#if defined(_WIN32)
        return (Call) (void*) GetProcAddress((HMODULE) lib_, name);
#else
        return (Call) dlsym(lib_, name);
#endif
    }
    /// Gets NVML's handle of the card whose PCI bus id is `bus_id` ("0000:65:00.0", as cudaDeviceGetPCIBusId writes
    /// it); null when NVML does not know the card.
    void* find_device(const char* bus_id) const {
        const auto by_bus = find<int (*)(const char*, void**)>("nvmlDeviceGetHandleByPciBusId_v2");
        void* device = nullptr;
        return by_bus != nullptr && by_bus(bus_id, &device) == 0 ? device : nullptr;
    }

private:
    void close() {
#if defined(_WIN32)
        if (lib_)
            FreeLibrary((HMODULE) lib_);
#else
        if (lib_)
            dlclose(lib_);
#endif
        lib_ = nullptr;
    }

    void* lib_ = nullptr;
};

}  // namespace strata::platform
