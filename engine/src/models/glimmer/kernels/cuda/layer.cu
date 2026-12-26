// src/models/glimmer/kernels/cuda/layer.cu - see include/strata/models/glimmer/kernels/layer.hpp.
#include "strata/models/glimmer/kernels/layer.hpp"

#include "strata/common/kernels/f16_bits.hpp"
#include "strata/common/kernels/launch_check.hpp"
#include "strata/models/common/kernels/attend_cells.cuh"
#include "strata/models/common/kernels/block_sum.cuh"

#include <cuda_runtime.h>

#include <cmath>

namespace strata::glimmer {
namespace {

using kernels::check_arguments, kernels::check_launch;
using kernels::f16_from_f32;
using models::KvRows;
namespace cells = models::attend_cells;

constexpr int kThreads = 256, kWarps = kThreads / 32;
constexpr int kValuesAt = kAttentionWidth + kKvHeads * kHeadDim;   // in a row of the attention's inputs
static_assert(Geometry{}.n_head == kHeads && Geometry{}.n_head_kv == kKvHeads && Geometry{}.head_dim == kHeadDim);
static_assert(kAttentionWidth == cells::kValues && kKvHeads * kHeadDim == cells::kElements);

/// One block per token.
__global__ void __launch_bounds__(kThreads)
normalize_kernel(const float* all_x, const float* __restrict__ weight, float eps, int width, float* all_y, bool adds) {
    __shared__ float parts[kWarps];
    const float* x = all_x + (size_t) blockIdx.x * width;
    float* y = all_y + (size_t) blockIdx.x * width;
    float squares = 0.0f;
    for (int i = threadIdx.x; i < width; i += kThreads)
        squares = fmaf(x[i], x[i], squares);
    const float scale = rsqrtf(models::add_up_block(squares, parts) / (float) width + eps);
    for (int i = threadIdx.x; i < width; i += kThreads) {
        const float v = weight ? x[i] * scale * weight[i] : x[i] * scale;
        y[i] = adds ? y[i] + v : v;
    }
}

/// One block per token; a warp takes every kWarps-th head, a lane two pairs of its elements.
__global__ void __launch_bounds__(kThreads)
prepare_attention_kernel(const float* __restrict__ inputs, const float* __restrict__ q_norm,
                         const float* __restrict__ k_norm, float eps, const float* __restrict__ angles, KvRows kv,
                         int64_t first, float* __restrict__ q) {
    const int token = blockIdx.x, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const float* row = inputs + (size_t) token * kAttentionInputs;
    uint16_t* cell = (uint16_t*) kv.row(first + token);
    for (int h = warp; h < kHeads + kKvHeads; h += kWarps) {   // (the keys follow the queries)
        const bool is_key = h >= kHeads;
        const float *x = row + h * kHeadDim + lane * 4, *norm = (is_key ? k_norm : q_norm) + lane * 4;
        const float squares = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
        const float scale = rsqrtf(kernels::s26ts::tplain<16>(squares) / (float) kHeadDim + eps);
#pragma unroll
        for (int i = 0; i < 4; i += 2) {
            const float a = x[i] * scale * norm[i], b = x[i + 1] * scale * norm[i + 1];
            const float* turn = angles ? angles + (size_t) token * kHeadDim + lane * 4 + i : nullptr;
            const float turned[2] = {turn ? a * turn[0] - b * turn[1] : a, turn ? a * turn[1] + b * turn[0] : b};
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int at = lane * 4 + i + j;
                if (is_key)
                    cell[(h - kHeads) * kHeadDim + at] = f16_from_f32(turned[j]);
                else
                    q[((size_t) token * kHeads + h) * kHeadDim + at] = turned[j];
            }
        }
    }
    const int i = threadIdx.x;
    cell[kKvHeads * kHeadDim + i] = f16_from_f32(row[kValuesAt + i]);
}

__global__ void apply_gate_kernel(float* __restrict__ x, const float* __restrict__ gate) {
    const size_t i = (size_t) blockIdx.x * kThreads + threadIdx.x;
    x[i] *= 1.0f / (1.0f + expf(-gate[i]));
}

__global__ void apply_swiglu_kernel(const float* __restrict__ gu, float* __restrict__ out, int width) {
    const int i = blockIdx.x * kThreads + threadIdx.x;
    const float* row = gu + (size_t) blockIdx.y * 2 * width;
    out[(size_t) blockIdx.y * width + i] = row[i] / (1.0f + expf(-row[i])) * row[width + i];
}

__global__ void cap_scores_kernel(float* x, int64_t n, float scale, float cap) {
    const int64_t i = (int64_t) blockIdx.x * kThreads + threadIdx.x;
    if (i < n)
        x[i] = cap * tanhf(x[i] * scale / cap);
}

}  // namespace

void normalize(const float* x, const float* weight, float eps, int width, float* y, bool adds, int n_tok,
               void* stream) {
    check_arguments(x && y && width > 0 && n_tok > 0, "normalize");
    normalize_kernel<<<n_tok, kThreads, 0, (cudaStream_t) stream>>>(x, weight, eps, width, y, adds);
    check_launch("normalize");
}

void append_angles(double base, int64_t first, int n_tok, std::vector<float>& angles) {
    double steps[kHeadDim / 2];
    for (int i = 0; i < kHeadDim / 2; ++i)
        steps[i] = std::pow(base, -2.0 * i / kHeadDim);
    for (int64_t position = first; position < first + n_tok; ++position)
        for (const double step : steps) {
            angles.push_back((float) std::cos((double) position * step));
            angles.push_back((float) std::sin((double) position * step));
        }
}

void prepare_attention(const float* inputs, const float* q_norm, const float* k_norm, float eps, const float* angles,
                       const KvRows& kv, int64_t first, float* q, int n_tok, void* stream) {
    check_arguments(inputs && q_norm && k_norm && kv && kv.bytes == kCellBytes && first >= 0 && q && n_tok > 0,
                    "prepare_attention");
    prepare_attention_kernel<<<n_tok, kThreads, 0, (cudaStream_t) stream>>>(inputs, q_norm, k_norm, eps, angles, kv,
                                                                           first, q);
    check_launch("prepare_attention");
}

void attend(const KvRows& kv, int64_t window, int64_t first, const float* q, float* out, int n_tok, void* scratch,
            void* stream) {
    check_arguments(kv && kv.bytes == kCellBytes && window > 0 && first >= 0 && q && out && n_tok > 0 && scratch,
                    "attend");
    cells::attend<kKvHeads>(kv, {nullptr, window}, first, q, out, n_tok, scratch, (cudaStream_t) stream);
}

size_t get_attend_scratch_bytes(int max_tokens) { return cells::get_scratch_bytes<kKvHeads>(max_tokens); }

void apply_gate(float* x, const float* gate, int n_tok, void* stream) {
    check_arguments(x && gate && n_tok > 0, "apply_gate");
    apply_gate_kernel<<<n_tok * (kAttentionWidth / kThreads), kThreads, 0, (cudaStream_t) stream>>>(x, gate);
    check_launch("apply_gate");
}

void apply_swiglu(const float* gu, float* out, int width, int n_tok, void* stream) {
    check_arguments(gu && out && width > 0 && width % kThreads == 0 && n_tok > 0, "apply_swiglu");
    apply_swiglu_kernel<<<dim3(width / kThreads, n_tok), kThreads, 0, (cudaStream_t) stream>>>(gu, out, width);
    check_launch("apply_swiglu");
}

void cap_scores(float* x, int64_t n, float scale, float cap, void* stream) {
    check_arguments(x && n > 0 && cap > 0, "cap_scores");
    cap_scores_kernel<<<(unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0, (cudaStream_t) stream>>>(x, n, scale,
                                                                                                       cap);
    check_launch("cap_scores");
}

}  // namespace strata::glimmer
