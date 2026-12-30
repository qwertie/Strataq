// include/strata/common/kernels/whole_row_experts.hpp - the grouped experts of iq_kernels.hpp whose weights are copied
// to shared memory in whole rows, for NVIDIA cards from Ampere on: what native_expert_grouped runs for the layouts
// below.
#pragma once

#include "strata/common/kernels/iq_kernels.hpp"

namespace strata::kernels {

/// native_expert_grouped's arguments and the parts of its scratch memory.
struct WholeRowExpertCall {
    const unsigned long long* grp_ptr;   ///< at multiples of 16
    const int32_t *grp_start, *n_groups, *ent_dst, *ent_tok;
    const void* x_q8_1;
    float *gate, *up;   ///< gate's and up's products (not without a gate)
    void* h_q8_1;       ///< the activations between up and down
    float* out;
    int64_t side_by_side;   ///< how many groups are computed at once, each block row going on to the next
    void* stream;
};

/// Whether the kernels take layout `L` and the current GPU has them (never with HIP).
bool has_whole_row_experts(const NativeExpertLayout& L);
/// Launches gate and up, without a gate up and its activation.  The outputs' bits are those of the older kernels.
void run_whole_row_experts_up(const NativeExpertLayout& L, const WholeRowExpertCall& call);
/// Launches down on the activations.
void run_whole_row_experts_down(const NativeExpertLayout& L, const WholeRowExpertCall& call);

}  // namespace strata::kernels
