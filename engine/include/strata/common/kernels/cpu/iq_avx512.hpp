// include/strata/common/kernels/cpu/iq_avx512.hpp - AVX-512 multi-token expert rows: the Q8F rows of the i-quants and
// K-quants (q8f.hpp) and the Q5_0 down rows.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu {

/// Whether the CPU has what iq512_q8f_rows needs beyond cpu_avx512_ok(): AVX512_VPOPCNTDQ.
bool iq512_q8f_ok() noexcept;
/// q8f_rows (q8f.hpp) in 512-bit lanes, 1-8 tokens a pass.  The caller checks cpu_avx512_ok() and iq512_q8f_ok().
void iq512_q8f_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                    float* const* out, int r0, int r1);

// Q5_0 down rows, 512-bit, ggml-cpu's dot bit for bit (see iq_avx512.cpp)
void q50_512_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt, float* const* out, int r0, int r1);

}  // namespace strata::kernels::cpu
