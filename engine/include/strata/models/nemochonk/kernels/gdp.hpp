// include/strata/models/nemochonk/kernels/gdp.hpp - the recurrent step of a GDP (Gated Delta Product) layer.
//
// Each of the 24 heads keeps a state S of 64 value columns by 128 key rows.  A token decays it once, applies
// kGdpUpdates delta-rule updates one after the other, and then reads it:
//
//   S <- exp(decay) S
//   S <- S + beta_u (v_u - S k_u) k_u^T      for u = 0, 1, 2
//   o  = S q / sqrt(128),   o' = o * silu(z),   y = gamma * o' / sqrt(mean(o'^2) + eps)
//
// Qwen's GDN step (strata/models/common/kernels/fused_gdn.hpp) is the case of one update and square heads, except
// that its norm comes before its gate.  llama.cpp runs this step as three GDN steps, of which the last two do not
// decay.
#pragma once

#include "strata/models/nemochonk/geometry.hpp"

#include <cstdint>

namespace strata::nemochonk {

/// The inputs of a run of tokens, one row per token.  All in device memory.
struct GdpRows {
    /// Geometry::gdp_conv_channels() floats, after the convolution, SiLU and (queries and keys) L2 norm: the queries
    /// [24][128], then the keys [3][24][128], then the values [3][24][64], by update and head
    const float* qkv = nullptr;
    const float* decay = nullptr;   ///< [24]: the logarithm of each head's decay
    const float* beta = nullptr;    ///< [3][24], by update and head
    const float* z = nullptr;       ///< [24][64]: the output gate's input (read only for outputs)
};

/// Runs `n_tok` tokens, or the first min(*n_keep, n_tok) of them when `n_keep` (device memory, so that a captured
/// graph can take a new count) is given, from the state `state` ([24][64][128]).
///
/// `y` (rows of [24][64], or null) gets the outputs; `gamma` is the output norm's weight [24][64].  The state is
/// written back only with `write_state`.  A window of guessed tokens runs without it, and again with it and without
/// outputs once `n_keep` is known.  How the tokens are cut into runs does not change a bit of the results.
void gdp_scan(float* state, const GdpRows& rows, const float* gamma, float eps, float* y, int n_tok,
              const int32_t* n_keep, bool write_state, void* stream);

}  // namespace strata::nemochonk
