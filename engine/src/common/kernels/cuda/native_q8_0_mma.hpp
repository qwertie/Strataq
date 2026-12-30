// src/common/kernels/cuda/native_q8_0_mma.hpp - several columns of a Q8_0 product on int8 tensor cores: an internal
// path of native_mmvq.cu, which chooses it.
#pragma once

namespace strata::kernels::detail {

/// Columns one launch takes.
constexpr int kQ80MmaMaxCols = 16;

/// Whether the current device can run this shape on the tensor-core kernel, and is expected to be faster with it (the
/// setting q8-mma overrides the latter).
bool is_q8_0_mma_wanted(const void* weights, int n_in, int n_out, int ncols);

/// y[j * n_out + r] = row r of `weights` . column j, every output bit for bit native_q8_0_mmvq's of that column alone.
/// w2, y2: a second matrix of the same shape on the same columns in the same launch, or null.
/// The caller has asked is_q8_0_mma_wanted for each matrix and checks the launch error.
void launch_q8_0_mma(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream,
                     const void* w2 = nullptr, float* y2 = nullptr);

}  // namespace strata::kernels::detail
