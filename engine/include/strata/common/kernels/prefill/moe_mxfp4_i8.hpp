// include/strata/common/kernels/prefill/moe_mxfp4_i8.hpp - the product of many MXFP4 experts with their tokens in one
// launch, on int8 tensor cores (CUDA).  It computes llama.cpp's MMQ sums value for value, but reads each expert where
// it is, lets entries share a row of activations, and can write the next product's input itself.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::prefill {

/// One matrix of `n` experts.  Entries are places in the order of their experts.  All pointers are the GPU's.
struct Mxfp4Product {
    const unsigned long long* expert = nullptr;   ///< [n]: the experts' weights, aligned to 8 bytes
    size_t offset = 0;                            ///< the matrix in them
    int n = 0, rows = 0, cols = 0;                ///< at most kMostExperts, and the matrix's size
    const int32_t* start = nullptr;               ///< [n + 1]: each expert's first place, from 0 on
    int64_t entries = 0;                          ///< start[n]
    const void* x = nullptr;                      ///< mmq::quantize's rows for MXFP4, `x_rows` of them
    int64_t x_rows = 0;
    const int32_t* x_row = nullptr;               ///< per place: its row of x; null: the place itself
    float* out = nullptr;                         ///< a row of `rows` floats a place, or null and
    void* out_x = nullptr;                        ///< the next product's x: relu_square(output, relu_limit), a row a
    int64_t out_x_rows = 0;                       ///< place of `out_x_rows`
    float relu_limit = 0.0f;
};

inline constexpr int kMostExperts = 1024;

/// Tells whether run_mxfp4_product takes matrices of this size on the current GPU: from sm_80 on.
bool takes_mxfp4_product(int64_t rows, int64_t cols);
void run_mxfp4_product(const Mxfp4Product& p, void* stream);

}  // namespace strata::prefill
