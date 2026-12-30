// include/strata/common/kernels/mma_card.hpp - whether the current card can run this build's int8 tensor-core kernels.
#pragma once

namespace strata::kernels {

struct MmaCard {
    int cc = 0;    ///< compute capability, 86 for 8.6 (the emulated one with STRATA_EMULATE_CC); 0: cannot run them
    int sms = 0;   ///< multiprocessors
};

/// Gets the current device's sizes, or MmaCard{} when it is older than sm_80, or runs code that was built for an older
/// architecture (a build for sm_75 alone, on any card: kernels for sm_80 are empty there), and always on HIP.
MmaCard get_mma_card();

}  // namespace strata::kernels
