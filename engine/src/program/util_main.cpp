// src/program/util_main.cpp - `strataq-util`: describes the GPUs, lists them as the runtime numbers them, prints
// Qwen3.8-Flash-Next's memory plan against a card, exercises the device arena, and reads the hardware for the app's
// Activity page (`--hardware-monitor`, hardware_monitor.hpp).  It is built and shipped beside the engines, with the
// same GPU runtime, so it numbers the GPUs as they do.
#include "strata/base/gpu/device.hpp"
#include "strata/base/platform/hardware_monitor.hpp"
#include "strata/base/platform/memory.hpp"
#include "strata/models/qwen38/plan/plan.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#if defined(STRATA_USE_HIP) && defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

const char* const USAGE =
    "usage: strataq-util [--gpu N] [--list-devices | --qwen38-plan | --selftest | --hardware-monitor]\n"
    "  (no option)         describe each GPU, or the one --gpu N names\n"
    "  --list-devices      one line per GPU the runtime enumerates, numbered as HIP_VISIBLE_DEVICES /\n"
    "                      CUDA_VISIBLE_DEVICES number them, and whether this program can run on it\n"
    "  --qwen38-plan       also print Qwen3.8-Flash-Next's memory plan against each GPU described\n"
    "  --selftest          exercise the device arena on the first GPU, or the one --gpu N names\n"
    "  --hardware-monitor  print a line of JSON each second with each GPU's load, memory, temperature, power and\n"
    "                      PCIe traffic and the disks' read rate, until standard input closes (the app's Monitor)\n";

std::string human(uint64_t b) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.3f GiB (%llu B)", (double) b / (1024.0 * 1024 * 1024), (unsigned long long) b);
    return buf;
}

void list_devices(const std::vector<int>& devices);
void describe_device(int ordinal, bool with_plan);
int run_selftest(int ordinal);
void run_hardware_monitor(const std::vector<int>& devices);

}  // namespace

int main(int argc, char** argv) {
    bool list = false, plan = false, selftest = false, monitor = false;
    int gpu = -1;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--list-devices") == 0) list = true;
        else if (std::strcmp(argv[i], "--qwen38-plan") == 0) plan = true;
        else if (std::strcmp(argv[i], "--selftest") == 0) selftest = true;
        else if (std::strcmp(argv[i], "--hardware-monitor") == 0) monitor = true;
        else if (std::strcmp(argv[i], "--gpu") == 0 && i + 1 < argc) {
            const char* value = argv[++i];
            char* end = nullptr;
            errno = 0;
            const long ordinal = std::strtol(value, &end, 10);
            if (errno || end == value || *end || ordinal < 0 || ordinal > std::numeric_limits<int>::max()) {
                std::fprintf(stderr, "error: strataq-util: invalid GPU number: %s\n", value);
                return 2;
            }
            gpu = (int) ordinal;
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            std::printf("%s", USAGE);
            return 0;
        } else {
            std::fprintf(stderr, "error: unknown argument: %s\n%s", argv[i], USAGE);
            return 2;
        }
    }
    const int count = strata::core::device_count();
    if (gpu >= count) {
        std::fprintf(stderr, "error: strataq-util: there is no GPU %d; the runtime sees %d\n", gpu, count);
        return 2;
    }
    std::vector<int> devices;
    for (int d = 0; d < count; ++d)
        if (gpu < 0 || d == gpu)
            devices.push_back(d);
    if (list) {
        list_devices(devices);
        return 0;
    }
    if (monitor) {
        run_hardware_monitor(devices);
        return 0;
    }
    try {
        if (selftest)
            return run_selftest(gpu < 0 ? 0 : gpu);
        if (devices.empty())
            std::printf("(no GPU device)\n");
        for (const int d : devices)
            describe_device(d, plan);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: strataq-util: %s\n", e.what());
        return 1;
    }
}

namespace {

/// Prints one entry per GPU in `devices`, including cards this program cannot run.  On Windows the HIP runtime puts
/// an integrated Radeon first, before a discrete card (#325).  Format:
///   device N: <name>
///     arch gfx1201, 15.9 GiB, wave32          (CUDA: compute capability 12.0, 11.9 GiB)
///     cannot run: <why>                       (only for a card this program cannot run)
void list_devices(const std::vector<int>& devices) {
    if (devices.empty())
        std::printf("(no GPU device)\n");
    for (const int ordinal : devices) {
        std::string name, detail;
        if (!strata::core::device_summary(ordinal, name, detail)) {
            std::printf("device %d: (the runtime cannot describe it)\n", ordinal);
            continue;
        }
        std::printf("device %d: %s\n  %s\n", ordinal, name.c_str(), detail.c_str());
        if (const std::string why = strata::core::gpu_arch_problem(ordinal); !why.empty())
            std::printf("  cannot run: %s\n", why.c_str());
    }
}

/// Describes GPU `ordinal`: its architecture, memory and runtime and, with `with_plan`, how Qwen3.8-Flash-Next's
/// memory plan compares with its free memory.  A card this program cannot run gets the reason instead.
void describe_device(int ordinal, bool with_plan) {
    if (const std::string why = strata::core::gpu_arch_problem(ordinal); !why.empty()) {
        std::string name, detail;
        strata::core::device_summary(ordinal, name, detail);
        std::printf("device %d: %s\n  cannot run: %s\n", ordinal, name.c_str(), why.c_str());
        return;
    }
    const strata::core::DeviceInfo d = strata::core::device_info(ordinal);
    std::printf("device %d: %s\n", d.ordinal, d.name.c_str());
#if defined(STRATA_USE_HIP)
    std::printf("  HIP arch            %s wave32 (compiled for %s)\n", d.arch.c_str(), strata::core::compiled_gpu_archs());
#else
    std::printf("  compute capability  %d.%d   (sm_%d%d)\n", d.cc_major, d.cc_minor, d.cc_major, d.cc_minor);
#endif
    std::printf("  multiprocessors     %d\n", d.multi_processor_count);
    std::printf("  VRAM total / free   %s / %s\n", human(d.total_bytes).c_str(), human(d.free_bytes).c_str());
    std::printf("  driver / runtime    %d / %d\n", d.driver_version, d.runtime_version);
#if defined(STRATA_USE_HIP) && defined(_WIN32)
    // #468 #461: which HIP runtime this process loaded - the one beside the exe, or an AMD driver's System32 copy
    if (HMODULE h = GetModuleHandleA("amdhip64_7.dll")) {
        char path[MAX_PATH] = {};
        if (GetModuleFileNameA(h, path, MAX_PATH) > 0)
            std::printf("  HIP runtime         %s\n", path);
    }
#endif
    if (with_plan) {
        const auto plan = strata::plan::make_plan(20480, strata::plan::Geometry{}, strata::plan::Costs{});
        std::printf("\nQwen3.8-Flash-Next %s", strata::plan::to_string(plan).c_str());
        std::printf("  card free           %s\n", human(d.free_bytes).c_str());
        std::printf("  plan + KV vs free   %s\n", plan.vram_budget <= d.free_bytes ? "FITS" : "*** DOES NOT FIT ***");
    }
}

/// Exercises the device arena on GPU `ordinal` for real: allocates, checks alignment and that an over-allocation is
/// refused rather than wrapped.  A test that only asks the driver for the card's name does not test the runtime.
int run_selftest(int ordinal) {
    const uint64_t bytes = 64ull << 20;      // 64 MiB, small enough to be safe on any card
    strata::core::DeviceArena arena(bytes, ordinal, /*poison=*/true);
    void* a = arena.alloc(1 << 20, 256);
    void* b = arena.alloc(1 << 20, 4096);
    if (((uintptr_t) a % 256) || ((uintptr_t) b % 4096)) {
        std::fprintf(stderr, "error: selftest: alignment not honoured\n");
        return 1;
    }
    std::printf("selftest: arena %s, used %s after two 1 MiB allocations\n", human(arena.capacity()).c_str(),
                human(arena.used()).c_str());
    try {
        arena.alloc(bytes * 2);
        std::fprintf(stderr, "error: selftest: over-allocation did NOT throw\n");
        return 1;
    } catch (const strata::core::CudaError&) {
        std::printf("selftest: over-allocation refused as required\n");
    }
    std::printf("strataq-util selftest OK\n");
    return 0;
}

/// Gets how the hardware monitor's sources know GPU `ordinal`, from its properties alone: asking them starts no GPU
/// context, which would take memory on the card.
strata::platform::GpuIdentity find_gpu_identity(int ordinal) {
    strata::platform::GpuIdentity id;
    id.device = ordinal;
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, ordinal) != cudaSuccess) {
        (void) cudaGetLastError();
        return id;
    }
    id.name = p.name;
    id.memory_size = p.totalGlobalMem;
    char bus[32] = {};
    if (cudaDeviceGetPCIBusId(bus, (int) sizeof bus, ordinal) == cudaSuccess)
        id.pci_bus_id = bus;
    else
        (void) cudaGetLastError();
#if defined(_WIN32)
    std::array<unsigned char, 8> luid{};
    std::memcpy(luid.data(), p.luid, luid.size());
    if (luid != std::array<unsigned char, 8>{})
        id.luid = luid;
    // (an APU's runtime counts the RAM it may borrow too; the display driver states its own share)
    uint64_t own = 0;
    std::string why;
    if (strata::platform::read_driver_memory_size(p.luid, own, why))
        id.memory_size = own;
#endif
    return id;
}

/// Prints a reading of `devices` and the disks each second until standard input closes, which happens when the app
/// that started this program ends.
void run_hardware_monitor(const std::vector<int>& devices) {
    std::vector<strata::platform::GpuIdentity> gpus;
    for (const int d : devices)
        gpus.push_back(find_gpu_identity(d));
    strata::platform::HardwareMonitor monitor(std::move(gpus));
    std::atomic<bool> input_closed{false};
    std::thread([&input_closed] {
        while (std::fgetc(stdin) != EOF) {
        }
        input_closed = true;
    }).detach();
    // (a reading takes a few hundred milliseconds on Windows, so the second is counted from its start)
    for (auto next = std::chrono::steady_clock::now(); !input_closed;) {
        std::fputs(strata::platform::format_hardware_line(monitor.read()).c_str(), stdout);
        std::fflush(stdout);
        next = std::max(next + std::chrono::seconds(1), std::chrono::steady_clock::now());
        while (!input_closed && std::chrono::steady_clock::now() < next)
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

}  // namespace
