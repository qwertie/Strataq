#pragma once
// The decode miss split between the CPU pool and the PCIe link (PcieAuto): the share of a layer's missed experts the link carries is
// link / (link + k R), R the CPU pool's rate in GB/s of expert bytes, rounded to 0.05 and kept between 0.10 and a ceiling.
// 0.2.10.1 (HYBRID, round 0211): the ceiling is 0.95 and k falls with R, on a discrete card; STRATA_PCIE_SHARE_MAX and STRATA_PCIE_K_RULE
// set either by hand, STRATA_PCIE_AUTO_SPLIT=0/1 decides whether a CUDA layer split refines its shares too.  Pure functions, no GPU.
#include <algorithm>
#include <cmath>

namespace strata {

/// The share on an integrated GPU, whose "link" is the RAM itself: every missed expert the RAM pool holds.  Measured on
/// a Strix Halo (Radeon 8060S, Windows, HIP), Qwen3.8 IQ3_S, --gpu-mib 30000 --ram-mib 30000, one conversation,
/// 256-token greedy answers: 37.8 tok/s, against 33.5 at 0 and 34.3 at 0.55 (the probe's share); what holds a window up
/// is each layer's round trip to the CPU lane more than the CPU's experts.
inline constexpr double kPcieShareIntegrated = 1.0;

/// The shipped ceiling and the 0.95 of the rule that follows the pool.
inline constexpr double kPcieCeilingShipped = 0.60;
inline constexpr double kPcieCeilingFollow  = 0.95;

/// The factor k.  1.85 (shipped; fits a strong pool whose reads compete with the uploads for RAM bandwidth) at R >= 30 GB/s of expert bytes,
/// falling linearly to 0.8 at R <= 12 (a compute-bound weak pool: 4 workers settled best at 0.85 where 1.85 gave 0.70).  k_rule false: 1.85.
inline double pcie_pool_k(double r, bool k_rule) {
    if (!k_rule || r >= 30.0) return 1.85;
    if (r <= 12.0) return 0.8;
    return 0.8 + (r - 12.0) / 18.0 * (1.85 - 0.8);
}

/// The share for a link of `link` GB/s against a pool of `r` GB/s, rounded to 0.05, between 0.10 and `ceiling`.
inline double pcie_share_for(double link, double r, double ceiling, bool k_rule) {
    const double raw = link / (link + pcie_pool_k(r, k_rule) * r);
    return std::min(ceiling, std::max(0.10, std::round(raw * 20.0) / 20.0));
}

/// The decode miss split's start value (the share of a native pack's missing experts the CPU pool takes) when
/// --pcie-frac is not given: NVFP4 packs 0.25, other native packs 0.55 (the x16 share), and 0.15 on gfx12 unless
/// STRATA_PCIE_FRAC_DEFAULT=old; a canonical pack 0.2.
inline double pcie_start_frac(bool nvfp4_pack, bool native_pack, bool gfx12_default, bool pf_old) {
    if (nvfp4_pack) return 0.25;
    if (!native_pack) return 0.2;
    return gfx12_default && !pf_old ? 0.15 : 0.55;
}

/// Does PcieAuto also refine a layer split's shares?  `choice` is STRATA_PCIE_AUTO_SPLIT as a Settings::tri choice (1 on,
/// 0 off, -1 unset): a set switch wins either way.  Unset: on for a discrete CUDA card (2 x RTX PRO 6000, 12 GB per card:
/// +12% decode), off on HIP (opt-in; measured on 2 x R9700 with mixed results), off on an integrated GPU.
inline bool pcie_auto_split_default(bool hip_build, bool discrete, int choice) {
    return choice >= 0 ? choice != 0 : !hip_build && discrete;
}

/// The pool-rate factor on?  STRATA_PCIE_K_RULE as a Settings::tri choice wins when set; unset: on for a discrete card,
/// off for an integrated GPU (its "link" is the shared memory, not PCIe).
inline bool pcie_k_rule_default(bool discrete, int choice) {
    return choice >= 0 ? choice != 0 : discrete;
}

/// The ceiling.  `share` is the number STRATA_PCIE_SHARE_MAX, negative when unset; a set one wins (clamped 0.10..1.0);
/// unset: 0.95 on a discrete card, 0.60 otherwise.
inline double pcie_share_ceiling(bool discrete, double share) {
    if (share >= 0) return std::min(1.0, std::max(0.10, share));
    return discrete ? kPcieCeilingFollow : kPcieCeilingShipped;
}

}  // namespace strata
