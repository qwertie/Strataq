// include/strata/common/kernels/cpu/q8f.hpp - the expert rows (i-quants and K-quants) against activations rounded per
// 32 values.
//
// ggml-cpu's i-quant and K-quant dots take Q8_K activations: one F32 scale per 256 values.  The GPU kernels round
// finer, with one scale per 32 values, and so are more accurate.  These rows take the GPU's rounding (a Q8F
// activation), so an expert computed on the CPU is as accurate as one computed on the GPU.
//
// A Q8F activation of n values (n % 32 == 0) is n / 32 F32 scales followed by n int8 values; value i is q[i] times
// scale i / 32.  Every ISA (scalar, AVX2, AVX-512) gives the same bits, at any number of tokens a call.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu {

/// Gets the bytes of a Q8F activation of n values.
inline size_t q8f_bytes(int n) { return (size_t) n / 32 * 4 + (size_t) n; }
/// Rounds 32 values as the DeepSeek GPU kernels' q8_quant does: scale = max|x| / 127, q = round-half-even(x / scale).
/// Returns the scale.  Inline because the MXFP4 CPU rows (ds4_gguf_cpu.cpp) round with it too, also in builds without
/// this library.
inline float q8f_round32(const float* x, int8_t* q) {
    float am = 0.0f;
    for (int j = 0; j < 32; ++j)
        am = std::max(am, std::fabs(x[j]));
    const float sc = am / 127.0f;
    for (int j = 0; j < 32; ++j)
        q[j] = sc > 0.0f ? (int8_t) (int) std::nearbyint(x[j] / sc) : (int8_t) 0;
    return sc;
}
/// Writes n values (n % 32 == 0) as a Q8F activation, q8f_round32's numbers.
void q8f_quant(const float* x, int n, void* act);
/// Rounds 32 values as the Qwen GPU kernels' q8_1 blocks do: scale = max|x| / 127 (at most 65504), q = x / scale
/// rounded half away from zero (within +-127).  Returns the scale rounded to F16, as the block keeps it.
float q8f_round32_q8_1(const float* x, int8_t* q);
/// Writes n values (n % 32 == 0) as a Q8F activation, q8f_round32_q8_1's numbers.
void q8f_quant_q8_1(const float* x, int n, void* act);
/// The activation-type id of a Q8F activation where code keeps ggml type ids for activations (not a ggml type).
inline constexpr int kQ8fAct = 100;

/// Whether q8f_rows takes this ggml type: the K-quants Q2_K, Q3_K, Q4_K, Q5_K and Q6_K (10-14) and the i-quants
/// IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS and IQ1_M (16-23, 29).
bool q8f_supported(int ggml_type) noexcept;
/// out[t][r] = (row r of W) . act[t] for rows [r0, r1) and nt tokens: W's rows hold n values (n % 256 == 0), row_bytes
/// apart; act[t] is a Q8F activation of n values.  Takes the ISA this CPU runs that measured fastest for the type.
void q8f_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
              float* const* out, int r0, int r1);

/// The ISAs of q8f_rows, for tests and benchmarks.
enum class Q8fIsa { scalar, avx2, avx512 };
/// Whether this CPU runs an ISA of q8f_rows.
bool q8f_isa_ok(Q8fIsa isa) noexcept;
/// q8f_rows on one ISA (q8f_isa_ok(isa) must hold).
void q8f_rows_isa(Q8fIsa isa, int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act,
                  int nt, float* const* out, int r0, int r1);

}  // namespace strata::kernels::cpu
