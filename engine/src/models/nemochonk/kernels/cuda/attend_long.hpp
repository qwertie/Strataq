// src/models/nemochonk/kernels/cuda/attend_long.hpp - attend (attention.hpp) for a prompt's tokens on NVIDIA's tensor
// cores.
#pragma once

#include "strata/models/common/kv_rows.hpp"

#include <cstdint>

namespace strata::nemochonk {

/// Tells whether the current GPU has the kernel.
bool has_attend_long();
/// Computes what attend does, a block a token, for tokens with at most kTopK cells each.  It rounds the queries and the
/// softmax's weights to FP16.  A token's results do not depend on the others.
void attend_long(const models::KvRows& kv, int64_t first, const float* q, const int32_t* ids, float* out, int n_tok,
                 void* stream);

}  // namespace strata::nemochonk
