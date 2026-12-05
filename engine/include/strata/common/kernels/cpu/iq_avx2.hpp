// include/strata/common/kernels/cpu/iq_avx2.hpp - AVX-2 multi-token expert rows: the Q8F rows of the i-quants and
// K-quants (q8f.hpp), the IQ4_NL down rows against Q8_0, and the activation quantizers.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu {

/// The kernels' variants, a mask.  Every variant computes the same bits; they differ in speed from core to core.
/// kIq256Gather: the Q8F rows of IQ3_XXS, IQ3_S and IQ2_S read their grid entries with one gather
/// (STRATA_IQ256_GATHER).
/// kIq256Vnni: AVX-VNNI's vpdpbusd in iq4nl256_down_rows (cpu_avxvnni_ok).
inline constexpr int kIq256Gather = 1;
inline constexpr int kIq256Vnni = 2;
/// Gets the variant the rows take on the calling thread.
int iq256_variant() noexcept;
/// Gets every variant bit this build and this CPU can run (tests and benches).
int iq256_variants() noexcept;
/// q8f_rows (q8f.hpp) in 256-bit lanes, 1-4 tokens a pass.  The caller checks AVX2 support.
void iq256_q8f_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                    float* const* out, int r0, int r1);
/// The same in a given variant (only the kIq256Gather bit matters here).
void iq256_q8f_rows_v(int variant, int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act,
                      int nt, float* const* out, int r0, int r1);
/// q8f_quant (q8f.hpp) in 256-bit lanes, the same bytes.  The caller checks AVX2 support.
void q8f_quant_avx2(const float* x, int n, void* act);
/// q8f_quant_q8_1 (q8f.hpp) in 256-bit lanes, the same bytes.  The caller checks AVX2 support.
void q8f_quant_q8_1_avx2(const float* x, int n, void* act);

/// ggml's quantize_row_q8_K (x86 runs the scalar reference), byte-identical, in AVX-2: n values -> n/256 block_q8_K.
void q8k_quant_avx2(const float* x, void* y, int64_t n);

/// out[t][r] = w_r . h[t] for IQ4_NL (type 20) rows against Q8_0 activations (ggml's block_q8_0).
void iq4nl256_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt,
                        float* const* out, int r0, int r1);
/// The same in a given variant (only the kIq256Vnni bit matters here).
void iq4nl256_down_rows_v(int variant, const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt,
                          float* const* out, int r0, int r1);

// Singleton-equivalent IQ4_NL down rows; caller checks the linked ggml AVX2/FMA path.
void iq4nl_reference_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* hq,
                          int nt, float* const* out, int r0, int r1);

}  // namespace strata::kernels::cpu
