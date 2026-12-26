// include/strata/models/common/kernels/gdn_conv.hpp - the convolution at the start of a GDN layer (Qwen's) or
// a GDP layer (Mistral 5 NemoChonk's), for several tokens at once.
#pragma once

#include <cstdint>

namespace strata::kernels {

/// For token t of n_tok, from `t_begin` on: conv over [history(3) | qkv_0 .. qkv_t] -> SiLU -> L2 norm of the first
/// `qk_heads` heads of 128 channels -> h[t].  `history` is NOT written, but with `commit` (one token): it then keeps
/// the token, as gdn_conv_commit.  Bitwise `fused_gdn_conv_l2` per token.
void gdn_conv_l2_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels,
                       int qk_heads, float eps, int n_tok, void* stream, int t_begin = 0, bool commit = false);
/// history <- the last 3 entries of [history | qkv_0 .. qkv_{n-1}], n = *n_keep (0 leaves it as it was).
void gdn_conv_commit(float* history, const float* qkv, int channels, const int32_t* n_keep, void* stream);

}  // namespace strata::kernels
