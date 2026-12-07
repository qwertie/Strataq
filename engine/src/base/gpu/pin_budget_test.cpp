// pin_budget_test: the required pinned buffers (include/strata/base/gpu/pin_budget.hpp) under the simulated ceiling.
// Needs a GPU for the pinned calls; without one it prints SKIP and passes.
#include "strata/base/gpu/pin_budget.hpp"
#include "strata/base/gpu/managed_memory.hpp"
#include "strata/base/settings.hpp"

#include <cstdio>
#include <cstring>

/// Checks the managed runtime on small real allocations without loading a model.
int test_managed_allocations();

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--gpu") == 0)
        return test_managed_allocations();
    // the singleton reads its environment on first use: set everything first
    strata::settings().set("test-pin-budget-mib", "100");
    using namespace strata::core;
    if (cudaFree(0) != cudaSuccess) {
        std::printf("pin_budget_test: SKIP (no GPU)\n");
        return 0;
    }
    (void) cudaGetLastError();

    // a buffer beyond the ceiling is refused, one inside it works and is charged, and the next that would pass the
    // ceiling is refused with the hint the app looks for
    void* a = nullptr;
    CHECK(host_alloc_guarded(&a, 200u << 20, cudaHostAllocMapped) != cudaSuccess);
    CHECK(host_alloc_guarded(&a, 60u << 20, cudaHostAllocMapped) == cudaSuccess);
    CHECK(pin_detail::st().sim_used == (60u << 20));
    void* b = nullptr;
    CHECK(host_alloc_guarded(&b, 60u << 20, cudaHostAllocMapped) != cudaSuccess);
    CHECK(pin_exhausted_hint().find("[pinned-memory-exhausted]") != std::string::npos);
    (void) release_host(a);
    std::printf(g_fail == 0 ? "pin_budget_test: OK\n" : "pin_budget_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}

int test_managed_allocations() {
    using namespace strata::core;
    constexpr size_t bytes = 1u << 20;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess)
        return 1;
    const std::string memory = "gpu" + std::to_string(device);
    const uint64_t mapped = get_memory_manager().get_mapped_bytes();
    void* gpu = nullptr;
    void* host = nullptr;
    if (allocate_device(&gpu, bytes, {"allocation_test", "Test pool", "Device block"}) != cudaSuccess)
        return 1;
    if (allocate_host(&host, bytes, cudaHostAllocMapped | cudaHostAllocPortable,
                      {"allocation_test", "Test pool", "Host block"}) != cudaSuccess) {
        (void) release_device(gpu);
        return 1;
    }
    bool found_device = false, found_host = false;
    for (const MemoryBlock& block : get_memory_manager().get_blocks(memory))
        found_device = found_device || (block.name.category == "allocation_test" && block.bytes == bytes &&
                                       block.name.label == "Device block");
    for (const MemoryBlock& block : get_memory_manager().get_blocks("ram"))
        found_host = found_host || (block.name.category == "allocation_test" && block.bytes == bytes &&
                                   block.name.label == "Host block");
    const bool counted = found_device && found_host && get_memory_manager().get_mapped_bytes() == mapped + bytes;
    const bool backed = get_memory_manager().mark_pool_backing((uint8_t*) gpu + 256, bytes - 512,
                                                              "Aligned test pool");
    uint64_t padding = 0;
    for (const MemoryBlock& block : get_memory_manager().get_blocks(memory))
        if (block.name.pool == "Aligned test pool")
            padding += block.bytes;
    const bool released_host = release_host(host) == cudaSuccess;
    const bool released_device = release_device(gpu) == cudaSuccess;
    bool retained = false;
    for (const std::string& place : {memory, std::string("ram")})
        for (const MemoryBlock& block : get_memory_manager().get_blocks(place))
            retained = retained || block.name.category == "allocation_test";
    const bool ok = counted && backed && padding == 512 && released_host && released_device && !retained &&
                    get_memory_manager().get_allocation_id(gpu) == 0 &&
                    get_memory_manager().get_mapped_bytes() == mapped;
    std::printf("managed allocations: labels, aligned backing, aliases and releases %s\n", ok ? "passed" : "FAILED");
    return ok ? 0 : 1;
}
