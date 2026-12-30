// include/strata/common/kernels/q8_0_screen.hpp - the scores of a drafter's Q8_0 output layer from a small copy of it.
//
// A draft needs the best few tokens of the output layer and roughly how likely they are, but the plain product reads
// every weight for it.  Here every row is scored from a 2-bit copy (10 bytes per 32 weights instead of 34), and the
// rows whose copy scores within `kQ80ScreenMargin` of the best one are then computed from the Q8_0 weights, with the
// bits native_q8_0_mmvq gives.  All the other scores stay the copy's.  So the draft is the plain product's whenever
// its best row is among the recomputed ones, and its probability is a close estimate.  Not for scores that decide an
// answer's tokens.  CUDA only.
//
// The 2-bit copy, its fit and its scoring are Basalt-Ampere's (head_proxy.cuh, MIT).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

/// How far below the best copy score a row may score and still be recomputed, in logits.
inline constexpr float kQ80ScreenMargin = 5.0f;

/// Whether this build has the kernels for rows of `n_in` weights.
bool q8_0_screen_supported(int n_in);
/// Gets the size of the 2-bit copy of `n_rows` rows.
size_t q8_0_screen_bytes(int n_in, int64_t n_rows);
/// Gets the size of the scratch memory that q8_0_screen_scores needs.
size_t q8_0_screen_scratch_bytes(int64_t n_rows);
/// Writes the 2-bit copy of `n_rows` Q8_0 rows to `screen` (q8_0_screen_bytes).
void q8_0_screen_pack(const void* q8_0_rows, int n_in, int64_t n_rows, void* screen, void* stream);
/// Writes every row's score for one activation column of q8_1 blocks to scores[row].  Can be captured into a graph.
void q8_0_screen_scores(const void* screen, const void* q8_0_rows, const void* x_q8_1, float* scores, int n_in,
                        int64_t n_rows, void* scratch, void* stream);

}  // namespace strata::kernels
