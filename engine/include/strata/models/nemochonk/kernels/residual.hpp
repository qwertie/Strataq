// include/strata/models/nemochonk/kernels/residual.hpp - NemoChonk's "wide" residual.
//
// A token's residual is three streams of n_embd values.  A half of a layer reads one weighted sum of them and
// writes its output back into all three, which it also mixes:
//
//   read:   x = rms_norm(sum_s weights[s] streams[s]) * norm
//   write:  streams[i] <- sum_j mix[i][j] streams[j] + weights[i] * update
//
// (Qwen's hyper-connections compute a token's stream weights with matrices; here they are fixed numbers.)
#pragma once

#include <cstdint>

namespace strata::nemochonk {

/// One write.  All in device memory.
struct ResidualWrite {
    const float* mix = nullptr;       ///< hc_*_mix [3][3]
    const float* weights = nullptr;   ///< hc_*_write [3]
    const float* update = nullptr;    ///< the half's output, a row of n_embd per token
};

/// One read.  All in device memory.
struct ResidualRead {
    const float* weights = nullptr;   ///< hc_*_read [3]
    const float* norm = nullptr;      ///< the norm's weight [n_embd]
    float* out = nullptr;             ///< a row of n_embd per token
};

/// Starts `n_tok` tokens' residuals (`streams`: [n_tok][3][n_embd]) from their embeddings: a copy in every stream.
void residual_init(float* streams, const float* embeddings, int n_tok, void* stream);

/// Applies `write` to `n_tok` tokens' residuals unless its `update` is null, then makes the reads that have an `out`
/// in one launch: what follows a write is one read, or two before a mixer whose layer has routed experts, since they
/// take the residual from before it.  A token's results do not depend on `n_tok`.
void residual_step(float* streams, const ResidualWrite& write, const ResidualRead& read, const ResidualRead& read2,
                   float eps, int n_tok, void* stream);

}  // namespace strata::nemochonk
