// include/strata/common/kernels/quantize_weights.hpp - converting a file's 16-bit weights to 8-bit ones as a model
// loads.
#pragma once

#include <cstdint>

namespace strata::kernels {

/// Converts `n_blocks` * 32 BF16 weights to Q8_0 blocks (34 bytes each), byte for byte as llama.cpp's
/// quantize_row_q8_0_ref does - so a file's BF16 weights become the Q8_0 weights that its publisher's 8-bit file has.
/// `bf16` and `out` are device memory.  (quantize_q8_0 of quantize_act.hpp is for activations: it rounds ties to even.)
void quantize_weights_q8_0(const uint16_t* bf16, uint8_t* out, int64_t n_blocks, void* stream);

}  // namespace strata::kernels
