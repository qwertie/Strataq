// src/core/gpu_defaults.cpp - see include/strata/core/gpu_defaults.hpp.
#include "strata/core/gpu_defaults.hpp"

#include "strata/base/gpu/gpu_set.hpp"
#include "strata/core/arch_defaults.hpp"
#include "strata/core/nv_defaults.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <numeric>
#include <utility>
#include <vector>

namespace strata::core {

#if defined(STRATA_USE_HIP)

VisibleGpus apply_gpu_defaults() {
    VisibleGpus found;
    cudaDeviceProp first{};
    if (cudaGetDeviceProperties(&first, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        return found;
    }
    int n = 0;
    const bool count_known = cudaGetDeviceCount(&n) == cudaSuccess;
    std::vector<int> visible(count_known ? std::clamp(n, 0, 64) : 0);
    std::iota(visible.begin(), visible.end(), 0);
    const GpuSetFacts gpus = read_gpu_set_facts(visible);
    // an integrated Radeon (UMA / APU: the device property, not the name): the matrix-core prompt set is on by default.
    // Only when EVERY visible GPU is integrated and of the same architecture, so a box that also holds a discrete card
    // (whichever the engine ends up using) keeps the old defaults.
    found.arch = first.gcnArchName;
    found.all_integrated = visible.empty() ? first.integrated != 0 : gpus.all_integrated && gpus.same_arch;
    apply_arch_defaults(first.gcnArchName, found.all_integrated);
    return found;
}

#else

VisibleGpus apply_gpu_defaults() {
    // sm_86 / sm_60: the measured speed switches are on by default when every visible card has that one compute
    // capability; the K-quant MMQ prompt kernels (round 0212) go by the lowest one
    using Capability = std::pair<int, int>;   // major, minor
    int n = 0;
    std::vector<Capability> cards;
    if (cudaGetDeviceCount(&n) == cudaSuccess)
        for (int d = 0; d < n; ++d)
            if (Capability c; cudaDeviceGetAttribute(&c.first, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                              cudaDeviceGetAttribute(&c.second, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess)
                cards.push_back(c);
    (void) cudaGetLastError();
    if (cards.empty())
        return {};
    const auto [least, most] = std::minmax_element(cards.begin(), cards.end());
    if (*least == *most && (int) cards.size() == n)
        apply_nv_defaults(least->first, least->second);
    apply_nv_kq_default(least->first, least->second);
    return {};
}

#endif

}  // namespace strata::core
