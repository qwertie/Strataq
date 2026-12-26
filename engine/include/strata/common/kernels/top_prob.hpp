// include/strata/common/kernels/top_prob.hpp - how sure a drafter is of its guess: the probability of its best token.
#pragma once

#include <cstdint>

namespace strata::kernels {

/// probs[t] = softmax(logits[t])[ids[t]] for n_rows rows of n_vocab floats, ids[t] being the row's best token.  Device
/// pointers; graph-capturable.
void row_top_prob(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* stream);

}  // namespace strata::kernels
