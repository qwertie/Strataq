#pragma once

/// --ram-keep-gib W (default 0; STRATA_RAM_KEEP_GIB is the same for a program that cannot pass the flag): the RAM the
/// person wants left free for their own work.  Qwen3.8's options make it the RAM pool's headroom.

#include <cstdint>

namespace strata::core {

inline constexpr uint64_t kGiB = 1073741824ull;
inline constexpr uint64_t kRamKeepMax = 1024ull * kGiB;   // a typo cannot ask for more than any PC has

/// Converts --ram-keep-gib's GiB to bytes: 0 for none (or a negative value), at most kRamKeepMax.
inline uint64_t ram_keep_from_gib(double gib) {
    if (!(gib > 0.0)) return 0;
    if (gib >= (double) (kRamKeepMax / kGiB)) return kRamKeepMax;
    return (uint64_t) (gib * (double) kGiB);
}

} // namespace strata::core
