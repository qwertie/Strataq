// include/strata/common/kernels/prefill/moe_f16_relu.hpp - a prompt's routed experts without a gate matrix (Mistral 5
// NemoChonk's) on AMD's matrix cores: each expert's weights are read once for up to 64 of its tokens, where
// native_expert_grouped, which a step of a few tokens uses, reads them for every token.
#pragma once

#include "strata/common/kernels/expert_groups.hpp"
#include "strata/common/kernels/iq_kernels.hpp"

#include <cstdint>

namespace strata::prefill {

/// Whether run_relu_experts takes experts of this layout on the current GPU: MXFP4 weights on gfx11.
bool has_relu_expert_kernels(const kernels::NativeExpertLayout& layout);

/// Computes the experts of `n` grouped entries of `n_expert` experts: x[token] -> up -> relu_square -> down ->
/// out[entry].  `x`: FP16, [tokens][n_embd]; `inner`: room for [n][n_ff] FP16 values; `out`: [n][n_embd].  An entry
/// gets the same bits whatever others it is grouped with.
void run_relu_experts(const kernels::NativeExpertLayout& layout, const kernels::ExpertGroups& groups, int n,
                      int n_expert, const uint16_t* x, uint16_t* inner, float* out, void* stream);

}  // namespace strata::prefill
