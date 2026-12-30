// src/models/nemochonk/kernels/cuda/attention.cu - see include/strata/models/nemochonk/kernels/attention.hpp.
#include "strata/models/nemochonk/kernels/attention.hpp"

#include "attend_long.hpp"
#include "strata/common/kernels/f16_bits.hpp"
#include "strata/common/kernels/launch_check.hpp"
#include "strata/models/common/kernels/attend_cells.cuh"
#include "strata/models/common/kernels/block_sum.cuh"
#include "strata/models/common/kernels/index_search.cuh"

#include <cuda_runtime.h>

#include <algorithm>

namespace strata::nemochonk {
namespace {

using kernels::check_arguments, kernels::check_launch;
using kernels::f16_from_f32;
using models::add_up_block, models::KvRows;
using models::attend_cells::divide_up;

constexpr int kThreads = 256, kWarps = kThreads / 32;
constexpr int H = 16, D = 256;                 // query heads and their width
constexpr int kIndexHeads = 4, kIndexDim = 128;
constexpr int kStepTokens = 16;                // more are a prompt's
// The tokens of one index search launch.  Its second half takes a block a token, which leaves most of a large GPU idle
// for few tokens, but each token needs a score for every cell.
constexpr int kLeastSearchTokens = 16, kMostSearchTokens = 64;
constexpr int64_t kSearchScores = 4 << 20;     // more only for kLeastSearchTokens
static_assert(Geometry{}.n_head == H && Geometry{}.head_dim == D && Geometry{}.idx_top_k == kTopK);
static_assert(Geometry{}.idx_heads == kIndexHeads && Geometry{}.idx_key_dim == kIndexDim);
static_assert(MqaCache::kKvBytes == 2 * D * sizeof(uint16_t) && MqaCache::kIndexBytes == kIndexDim * sizeof(uint16_t));

/// Gets how many tokens search `cells` cells together.
int get_search_tokens(int64_t cells) {
    return (int) std::clamp<int64_t>(kSearchScores / cells, kLeastSearchTokens, kMostSearchTokens);
}

// ---- layer norm and cache writes ------------------------------------------------------------------------------

/// One block per token.
__global__ void __launch_bounds__(kThreads)
normalize_layer_kernel(const float* __restrict__ all_x, const float* __restrict__ weight,
                       const float* __restrict__ bias, int width, float eps, float* all_y) {
    __shared__ float parts[2][kWarps];
    const size_t row = (size_t) blockIdx.x * width;
    const float* x = all_x + row;
    float sum = 0.0f, squares = 0.0f;
    for (int i = threadIdx.x; i < width; i += kThreads)
        sum += x[i];
    const float mean = add_up_block(sum, parts[0]) / (float) width;
    for (int i = threadIdx.x; i < width; i += kThreads)
        squares = fmaf(x[i] - mean, x[i] - mean, squares);
    const float scale = rsqrtf(add_up_block(squares, parts[1]) / (float) width + eps);
    for (int i = threadIdx.x; i < width; i += kThreads)
        all_y[row + i] = fmaf((x[i] - mean) * scale, weight[i], bias[i]);
}

/// One block per token.
__global__ void __launch_bounds__(kThreads)
store_cells_kernel(KvRows kv, KvRows index, int64_t first, const float* __restrict__ k, const float* __restrict__ v,
                   const float* __restrict__ index_key) {
    const size_t token = blockIdx.x;
    const int i = threadIdx.x;
    uint16_t* cell = (uint16_t*) kv.row(first + (int64_t) token);
    cell[i] = f16_from_f32(k[token * D + i]);
    cell[D + i] = f16_from_f32(v[token * D + i]);
    if (i < kIndexDim)
        ((uint16_t*) index.row(first + (int64_t) token))[i] = f16_from_f32(index_key[token * kIndexDim + i]);
}

}  // namespace

void normalize_layer(const float* x, const float* weight, const float* bias, int width, float eps, float* y, int n_tok,
                     void* stream) {
    check_arguments(x && weight && bias && y && width > 0 && n_tok > 0, "normalize_layer");
    normalize_layer_kernel<<<n_tok, kThreads, 0, (cudaStream_t) stream>>>(x, weight, bias, width, eps, y);
    check_launch("normalize_layer");
}

void store_cells(const MqaCache& cache, int64_t first, const float* k, const float* v, const float* index_key,
                 int n_tok, void* stream) {
    check_arguments(cache.kv && cache.kv.bytes == MqaCache::kKvBytes && cache.index &&
                        cache.index.bytes == MqaCache::kIndexBytes && first >= 0 && k && v && index_key && n_tok > 0,
                    "store_cells");
    store_cells_kernel<<<n_tok, kThreads, 0, (cudaStream_t) stream>>>(cache.kv, cache.index, first, k, v, index_key);
    check_launch("store_cells");
}

void find_cells(const KvRows& index, int64_t first, const float* q, const float* w, int32_t* ids, int n_tok,
                void* scratch, void* stream) {
    check_arguments(index && index.bytes == MqaCache::kIndexBytes && first >= 0 && q && w && ids && n_tok > 0 &&
                        scratch, "find_cells");
    const cudaStream_t s = (cudaStream_t) stream;
    float* const scores = (float*) scratch;
    models::QuerySizes sizes;
    sizes.gen = 1;   // the rows up to the token's own, and at most kcap of them
    sizes.kcap = kTopK;
    for (int t = 0, n = 0; t < n_tok; t += n) {
        n = std::min(get_search_tokens(first + n_tok), n_tok - t);
        sizes.p0 = first + t;
        const int cells = (int) (sizes.p0 + n);
        models::index_score_kernel<kIndexDim, models::Fp16Keys>
            <<<dim3((unsigned) divide_up(cells, 256), (unsigned) n), 256, kIndexHeads * (kIndexDim + 1) * sizeof(float),
               s>>>(q + (size_t) t * kIndexHeads * kIndexDim, w + (size_t) t * kIndexHeads, kIndexHeads, index,
                    kIndexHeads, cells, nullptr, 0, 1, sizes, scores, cells);
        models::topk_kernel<<<n, 1024, 0, s>>>(scores, cells, sizes, nullptr, 0, 1, ids + (size_t) t * kTopK, kTopK);
    }
    check_launch("find_cells");
}

size_t get_find_cells_scratch_bytes(int64_t cells, int n_tok) {
    // (as much as any smaller number of cells needs too)
    const int64_t scores = std::max(cells * kLeastSearchTokens, std::min(cells * kMostSearchTokens, kSearchScores));
    return (size_t) std::min(scores, cells * n_tok) * sizeof(float);
}

void attend(const KvRows& kv, int64_t first, const float* q, const int32_t* ids, float* out, int n_tok, void* scratch,
            void* stream) {
    check_arguments(kv && kv.bytes == MqaCache::kKvBytes && first >= 0 && q && out && n_tok > 0 &&
                        (ids || first + n_tok <= kTopK) && scratch, "attend");
    if (n_tok > kStepTokens && has_attend_long()) {
        attend_long(kv, first, q, ids, out, n_tok, stream);
        return;
    }
    models::attend_cells::attend<1>(kv, {ids, kTopK}, first, q, out, n_tok, scratch, (cudaStream_t) stream);
}

size_t get_attend_scratch_bytes(int max_tokens) {
    return models::attend_cells::get_scratch_bytes<1>(max_tokens);
}

}  // namespace strata::nemochonk
