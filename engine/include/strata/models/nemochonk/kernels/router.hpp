// include/strata/models/nemochonk/kernels/router.hpp - which routed experts a token takes, and their weights.
#pragma once

#include <cstdint>

namespace strata::nemochonk {

/// For each of `n_tok` tokens, picks the 10 experts of 512 with the highest sigmoid(logit) + bias, best first (of
/// equal ones the lower), and weighs each by its sigmoid(logit), without the bias, over the ten's sum, times `scale`.
/// `logits`: [n_tok][512]; `bias`: exp_probs_b [512]; `ids` and `weights`: [n_tok][10].  All in device memory.
void route_experts(const float* logits, const float* bias, float scale, int32_t* ids, float* weights, int n_tok,
                   void* stream);

}  // namespace strata::nemochonk
