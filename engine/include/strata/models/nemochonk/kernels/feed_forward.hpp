// include/strata/models/nemochonk/kernels/feed_forward.hpp - the steps between the matrix products of a feed-forward
// half: the activation of the dense layers and the shared expert, and the router's scores.
#pragma once

#include <cstdint>

namespace strata::nemochonk {

/// x[i] = relu(kReluLimit * tanh(x[i] / kReluLimit))^2, in place.
void apply_activation(float* x, int64_t n, void* stream);

/// logits[t][r] = sum_i weight[r][i] x[t][i] with F32 weights of `n_out` rows of `n_in` (a multiple of 128): the
/// router's and the indexer's head weights.  The bits do not depend on `n_tok`.
void multiply_f32(const float* weight, const float* x, int n_in, int n_out, float* logits, int n_tok, void* stream);

}  // namespace strata::nemochonk
