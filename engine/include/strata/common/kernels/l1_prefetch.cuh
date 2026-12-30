// include/strata/common/kernels/l1_prefetch.cuh - brings a kernel's activations into the L1 cache before its first
// weights arrive.  Without it, a loop that alternates weight and activation loads waits for memory once per activation
// line, one line after the other, in the first block an SM runs.  With a megabyte of weights that is most of a launch.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

/// Starts loading the `bytes` bytes at `p`, shared out over `threads` threads, and does not wait.  The copies land in
/// `scrap`, 16 aligned bytes of shared memory for this thread alone, which must hold nothing else until the thread has
/// waited for its cp.async copies (or to the kernel's end).  Does nothing on HIP and below sm_80.
__device__ __forceinline__ void prefetch_l1(const void* p, size_t bytes, void* scrap, int thread, int threads) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kSector = 32;
    const auto* from = reinterpret_cast<const uint8_t*>(reinterpret_cast<std::uintptr_t>(p) & ~std::uintptr_t(15));
    for (size_t i = (size_t) thread * kSector; i < bytes; i += (size_t) threads * kSector)
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                     ::"r"((unsigned) __cvta_generic_to_shared(scrap)), "l"(from + i)
                     : "memory");
#else
    (void) p; (void) bytes; (void) scrap; (void) thread; (void) threads;
#endif
}

}  // namespace strata::kernels
