// strata/core/nv_defaults.hpp - the per-architecture speed defaults on NVIDIA sm_86 and sm_60.
//
// The decode switches preserve bits. The sm_86 fused prompt kernels round differently from MMQ.
// See nv_defaults.cpp for measurements.
//
//   STRATA_SM86_PERF=0   turns the sm_86 table off (cards of compute capability 8.6: RTX 3050-3090, RTX A2000-A6000)
//   STRATA_SM60_PERF=0   turns the sm_60 table off (Pascal GP100: Tesla P100)
//
// A switch the user set (to anything, including 0) is never overridden.  Applied once at start, before any engine code reads its
// switches; the table is used only when every visible CUDA device has the same compute capability.
#pragma once

#include <string>
#include <utility>
#include <vector>

namespace strata::core {

/// The environment settings that are the defaults of a card with compute capability major.minor (raw, as the driver reports it);
/// empty for every other card and when its off switch is 0.
std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor);

/// Sets `nv_default_env(major, minor)` in this process's environment where the user has not set the variable, prints one line to
/// stderr when it set anything, and returns the names it set.
std::vector<std::string> apply_nv_defaults(int major, int minor);

}  // namespace strata::core

namespace strata::core {

/// NVIDIA default that changes the answers (round 0212, NVSINGLE; the owner said yes 11-03): STRATA_MMQ_KQ=1, the K-quant MMQ prompt
/// kernels for the experts of Unsloth's UD-Q4/Q5/Q6_K_XL files (Q4_K / Q5_K / Q5_1 / Q6_K), which otherwise are dequantized to FP16 and multiplied by
/// cuBLAS.  A pack without K-quant experts never reads the variable.  Cards of compute capability 8.0 and up only (measured on sm_86 and sm_120).
/// On by default; STRATA_MMQ_KQ=0, STRATA_NV_KQ_DEFAULT=0 and STRATA_DEFAULTS=026 are the off switches (kNvKqDefaultOn=false would leave it behind
/// STRATA_NV_KQ_DEFAULT=1).  Measured: RTX PRO 6000 prompt +26..38%, A6000 +2..11%, first-token KL 0.024 / 0.035, 61-task suite 54 vs 53.
/// min_major / min_minor are the lowest compute capability among the visible cards.
constexpr bool kNvKqDefaultOn = true;
std::vector<std::pair<std::string, std::string>> nv_kq_default_env(int min_major, int min_minor, bool defaults026);
std::vector<std::pair<std::string, std::string>> nv_kq_default_env(int min_major, int min_minor);
/// Sets what nv_kq_default_env returns where the user has not set the variable; prints one line to stderr when it set anything.
std::vector<std::string> apply_nv_kq_default(int min_major, int min_minor);

}  // namespace strata::core
