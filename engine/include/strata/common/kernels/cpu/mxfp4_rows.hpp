// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya,
// v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file and of
// src/models/deepseekv41/ds4_gguf_cpu.hpp, where these declarations were.
// include/strata/common/kernels/cpu/mxfp4_rows.hpp - matrix products with MXFP4 weights on the CPU (17 bytes a block of
// 32 weights: a power-of-two scale, then the 4-bit codes).  The weights are read where they lie, each block decoded
// once for all the activations of a call (mx_rows: int8 dots, the CPU's best vector tier at run time; a scalar loop
// otherwise).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu {

constexpr int kMxCpuMaxN = 8;   // activations a call

/// y[i][r - r0] = (row r of W) . x[i] for r0 <= r < r1 and i < n (n <= kMxCpuMaxN): W's rows hold k values
/// (k % 32 == 0) as MXFP4 blocks, rb bytes apart.  (F32 activations: the tests' and the benchmark's old path.)
void mx_cpu_rows(const uint8_t* w, size_t rb, int k, int r0, int r1, const float* const* x, int n, float* const* y);

/// MXFP4 rows in the GPU's arithmetic (DeepSeek's ds4_gguf.cu: mx_dot): the activations rounded to int8 per 32
/// values as the device rounds them (q8f_round32's q and scale), each block's products summed exactly in integers, then
/// times (weight scale x activation scale) into F32 sums - the same numbers as the device up to the order of the
/// blocks' sums.  The vector tiers (mxfp4_rows.inc): AVX2 vpmaddubsw, AVX-VNNI and AVX-512 (VNNI) vpdpbusd; the CPU's
/// fastest is taken at run time (STRATA_DS4_MX_TIER=<name> picks another one it runs).  Every tier, the scalar one
/// included, sums in the same order: they give the same bits, so the choice never changes an answer.
enum MxTier { kMxScalar = 0, kMxAvx2, kMxAvxVnni, kMxAvx512, kMxAvx512Vnni, kMxTiers };
/// Bytes of an activation of k values (k % 32 == 0) for mx_rows: the int8 values in quads of blocks, then a scale and
/// an offset correction a block in groups of 8 (mxfp4_rows.inc) - 1.25 k for k % 256 == 0.
inline size_t mx_act_bytes(int k) {
    const size_t nb = (size_t) k / 32;
    return 128 * ((nb + 3) / 4) + 64 * ((nb + 7) / 8);
}
/// (tests) value j (0..31) of block b of an activation, and the block's scale
int mx_act_value(const void* act, int b, int j);
float mx_act_scale(const void* act, int k, int b);
/// Blocks [b0, b1) of a k-value activation (x at block b0's first value: x[32 (b - b0) + j]) into act.
void mx_quant_blocks(const float* x, int b0, int b1, void* act, int k);
void mx_quant_blocks_scalar(const float* x, int b0, int b1, void* act, int k);   // (the same bytes, no vectors)
inline void mx_quant(const float* x, int k, void* act) { mx_quant_blocks(x, 0, k / 32, act, k); }
/// y[i][r - r0] = (row r of W) . act[i] for r0 <= r < r1, i < n (any n; act[i] mx_quant's of k values).
void mx_rows(const uint8_t* w, size_t rb, int k, int r0, int r1, const void* const* act, int n, float* const* y);
/// The same with tier t (the scalar one when the CPU does not run t, or k % 256 != 0); pf: bytes prefetched ahead.
void mx_rows_tier(int t, const uint8_t* w, size_t rb, int k, int r0, int r1, const void* const* act, int n,
                  float* const* y, int pf = 0);
int mx_tier();                   // the tier mx_rows takes (measured on first use: the fastest a core, ds4_gguf_cpu.cpp)
const char* mx_tier_report();    // the measurement behind it (each candidate's time), or how it was picked
bool mx_tier_ok(int t);          // this CPU runs tier t
const char* mx_tier_name(int t);

/// x rounded as the device's MXFP4 kernels round their activations (q8_quant: per 32 values sc = max|x| / 127, q =
/// round-half-even(x / sc), the same F32 operations, so the same q), into out as q sc - an expert gives the same sums
/// on the CPU lane as in VRAM (up to their order), whichever side the expert cache puts it on.
void q8_round(const float* x, int k, float* out);

}  // namespace strata::kernels::cpu
