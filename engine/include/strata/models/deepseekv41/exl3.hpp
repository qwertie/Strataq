// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file.
// include/strata/models/deepseekv41/exl3.hpp - shared matrix/MoE descriptor structs and rows_f16 helper for strata-ds41.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace strata::dsv41k::exl3 {

/// One quantized or BF16 matrix descriptor for DeepSeek V4.1 (`fmt`: 1 BF16, 2 MXFP4, 3 Q8_0, 4 GGML block type).
struct Mat {
    const uint32_t* trellis = nullptr;
    const uint16_t* suh = nullptr;
    const uint16_t* svh = nullptr;
    int k = 0, n = 0;
    int K = 0;
    int cb = 2;
    int ld = 0;
    int fmt = 0;
    const void* raw = nullptr;
};

/// y[r] = alpha * (x W)[r] + (bias ? bias[r] : 0).
struct MvJob {
    const Mat* m = nullptr;
    const float* xf = nullptr;
    const void* xq = nullptr;
    float* y = nullptr;
    const float* bias = nullptr;
    float alpha = 1.0f;
    int ncol = 1;
    size_t xf_cs = 0, xq_cs = 0, y_cs = 0;
};
constexpr int kMaxMvJobs = 8;
constexpr int kMaxMvCols = 16;

/// One routed expert's blob layout (offsets and types of gate, up, down).
struct ExpertLayout {
    size_t suh[3] = {0, 0, 0}, svh[3] = {0, 0, 0}, trellis[3] = {0, 0, 0};
    int K[3] = {0, 0, 0};
    int cb = 2;
    int fmt = 0;
};

/// Routed experts of one token.
struct MoeArgs {
    const unsigned long long* plan_ptr = nullptr;
    const float* plan_w = nullptr;
    const float* cpu_part = nullptr;
    const int* cpu_flag = nullptr;
    ExpertLayout lay;
    int k = 8, n_embd = 4096, n_ff = 2048;
    float limit = 0.0f;
};

/// A verify window's routed experts grouped by expert.
struct WinArgs {
    const unsigned long long* grp_ptr = nullptr;
    const int *grp_start = nullptr, *grp_ent = nullptr, *n_groups = nullptr;
    const unsigned long long* plan_ptr = nullptr;
    const float* plan_w = nullptr;
    const float* cpu_part = nullptr;
    size_t cpu_stride = 0;
    const int* cpu_flag = nullptr;
    const float* x = nullptr;
    size_t x_stride = 0;
    float* h = nullptr;
    float* part = nullptr;
    const float* sh_out = nullptr;
    float* out = nullptr;
    size_t out_stride = 0;
    ExpertLayout lay;
    int T = 0, k = 8, n_embd = 4096, n_ff = 2048;
    float limit = 0.0f;
    const unsigned* wait_ptr = nullptr;
    unsigned wait_val = 0;
};

/// A set of n_exp routed experts in VRAM for prompt processing.
struct SetArgs {
    const uint8_t* wbase = nullptr;
    size_t stride = 0;
    const uint8_t* const* wtab = nullptr;
    ExpertLayout lay;
    int n_exp = 0;
    const int* bounds = nullptr;
    int row0 = 0;
    int max_rows = 0;
    int n_embd = 4096, n_ff = 2048;
    float limit = 0.0f;
    const uint16_t* x16 = nullptr;
};

/// out[r][c] = FP16(x[idx ? idx[r] : r][c]) for r < nrows, c < ncols (x: ldx floats a row).
void rows_f16(const float* x, int ldx, const int* idx, int nrows, int ncols, uint16_t* out, cudaStream_t s);

}  // namespace strata::dsv41k::exl3
