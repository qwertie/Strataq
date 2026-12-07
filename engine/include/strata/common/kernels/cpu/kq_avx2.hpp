// include/strata/common/kernels/cpu/kq_avx2.hpp - AVX-2 multi-token dot products for Unsloth UD-Q4_K_XL's expert down
// formats (Q5_1 against Q8_1, Q8_0 against Q8_0), bit-exact against ggml-cpu's AVX2 vec_dot for every token.  See
// src/common/kernels/cpu/kq_avx2.cpp.  (Its Q4_K gate/up take the Q8F rows, q8f.hpp.)
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu {

/// Q5_1 (7), Q8_0 (8).
bool kq256_supported(int ggml_type) noexcept;
/// out[t][r] = w_r . a[t], rows [r0, r1).
void kq256_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                float* const* out, int r0, int r1);

}  // namespace strata::kernels::cpu
