// src/models/nemochonk/kernels/cuda/attention.cu - see include/strata/models/nemochonk/kernels/attention.hpp.
#include "strata/models/nemochonk/kernels/attention.hpp"
#include "block_sum.cuh"

#include "strata/common/kernels/f16_bits.hpp"
#include "strata/common/kernels/launch_check.hpp"
#include "strata/models/common/kernels/index_search.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>

namespace strata::nemochonk {
namespace {

using kernels::check_arguments, kernels::check_launch;
using kernels::f16_from_f32;
using models::KvRows;

constexpr int kThreads = 256, kWarps = kThreads / 32;
constexpr int H = 16, D = 256;                 // query heads and their width
constexpr int kIndexHeads = 4, kIndexDim = 128;
constexpr int kChunk = 64, kChunks = kTopK / kChunk;   // cells a step of the attention takes
constexpr int kSearchTokens = 16;              // tokens of one index search launch: bounds its scratch
constexpr int kMergeHeads = 4;                 // heads a block of the merge finishes
static_assert(Geometry{}.n_head == H && Geometry{}.head_dim == D && Geometry{}.idx_top_k == kTopK);
static_assert(Geometry{}.idx_heads == kIndexHeads && Geometry{}.idx_key_dim == kIndexDim);
static_assert(MqaCache::kKvBytes == 2 * D * sizeof(uint16_t) && MqaCache::kIndexBytes == kIndexDim * sizeof(uint16_t));

__host__ __device__ constexpr int divide_up(int64_t n, int by) { return (int) ((n + by - 1) / by); }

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

// ---- attention ------------------------------------------------------------------------------------------------
//
// A token's cells are taken kChunk at a time.  Each chunk gives, per head, a softmax over its own cells: the highest
// score, the sum of the exponentials relative to it, and the values they weigh.  add_chunk then joins the chunks one
// after the other.  A block per token does both (many tokens), or a block per chunk leaves its part in memory for a
// block per few heads to join (few tokens, whose chunks run at the same time).  Both do the same arithmetic in the
// same order, so their results have the same bits.

struct Part {
    float top[H], sum[H];
    float values[H][D];
};

/// Gets how many cells the token at `position` attends to.
__device__ __forceinline__ int count_cells(int64_t position) {
    return (int) min(position + 1, (int64_t) kTopK);
}

/// The shared memory of one chunk's step.
struct ChunkMemory {
    float p[H][kChunk];
    float top[H], sum[H];
    const uint8_t* cells[kChunk];
};

/// Computes a chunk of `n` cells for the queries `q`: `m.top` and `m.sum`, and in `values` each head's value element of
/// this thread.
__device__ __forceinline__ void attend_chunk(const KvRows& kv, const float (&q)[H][D], const int32_t* ids, int start,
                                             int n, ChunkMemory& m, float (&values)[H]) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (threadIdx.x < kChunk)
        m.cells[threadIdx.x] =
            (int) threadIdx.x < n ? kv.row(ids ? ids[start + threadIdx.x] : start + (int) threadIdx.x) : nullptr;
    __syncthreads();

    // the scores: a warp takes a cell, a lane 8 of its key's 256 values, and each two lanes end with one head's sum
#pragma unroll 1
    for (int c = warp; c < n; c += kWarps) {
        float k[8], dots[H];
        models::Fp16Keys::read(m.cells[c], lane * 8, k);
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const float* qh = q[h] + lane * 8;
            dots[h] = qh[0] * k[0];
#pragma unroll
            for (int i = 1; i < 8; ++i)
                dots[h] = fmaf(qh[i], k[i], dots[h]);
        }
        const float dot = kernels::s26ts::tsum<H>(dots, lane);
        if (lane % 2 == 0)
            m.p[kernels::s26ts::tsum_token<H>(lane)][c] = dot * (1.0f / 16.0f);
    }
    __syncthreads();

    // the softmax: a warp takes two heads
#pragma unroll
    for (int h = warp; h < H; h += kWarps) {
        float top = -FLT_MAX, sum = 0.0f;
        for (int c = lane; c < n; c += 32)
            top = fmaxf(top, m.p[h][c]);
        top = kernels::s26ts::tmax<16>(top);
        for (int c = lane; c < n; c += 32) {
            const float p = expf(m.p[h][c] - top);
            m.p[h][c] = p;
            sum += p;
        }
        sum = kernels::s26ts::tplain<16>(sum);
        if (lane == 0)
            m.top[h] = top, m.sum[h] = sum;
    }
    __syncthreads();

    // the values: a thread takes one of the 256
#pragma unroll
    for (int h = 0; h < H; ++h)
        values[h] = 0.0f;
    for (int c = 0; c < n; ++c) {
        const float v = __half2float(__ushort_as_half(((const uint16_t*) m.cells[c])[D + threadIdx.x]));
#pragma unroll
        for (int h = 0; h < H; ++h)
            values[h] = fmaf(m.p[h][c], v, values[h]);
    }
    __syncthreads();
}

/// A head's softmax over the chunks joined so far, with one value element.
struct Joined {
    float top = -FLT_MAX, sum = 0.0f, value = 0.0f;

    __device__ __forceinline__ void add_chunk(float chunk_top, float chunk_sum, float chunk_value) {
        const float new_top = fmaxf(top, chunk_top);
        const float old_scale = expf(top - new_top), scale = expf(chunk_top - new_top);
        sum = fmaf(sum, old_scale, chunk_sum * scale);
        value = fmaf(value, old_scale, chunk_value * scale);
        top = new_top;
    }
    __device__ __forceinline__ float get_result() const { return value / sum; }
};

__device__ __forceinline__ void load_queries(const float* all_q, int token, float (&q)[H][D]) {
#pragma unroll
    for (int h = 0; h < H; ++h)
        q[h][threadIdx.x] = all_q[((size_t) token * H + h) * D + threadIdx.x];
    // (attend_chunk's first barrier ends this)
}

/// A block per token.
__global__ void __launch_bounds__(kThreads)
attend_token_kernel(KvRows kv, int64_t first, const float* __restrict__ all_q, const int32_t* __restrict__ ids,
                    float* __restrict__ out) {
    __shared__ float q[H][D];
    __shared__ ChunkMemory m;
    const int token = blockIdx.x, cells = count_cells(first + token);
    load_queries(all_q, token, q);
    Joined joined[H];
    for (int start = 0; start < cells; start += kChunk) {
        float values[H];
        attend_chunk(kv, q, ids ? ids + (size_t) token * kTopK : nullptr, start, min(kChunk, cells - start), m, values);
#pragma unroll
        for (int h = 0; h < H; ++h)
            joined[h].add_chunk(m.top[h], m.sum[h], values[h]);
        __syncthreads();   // the next chunk overwrites m
    }
#pragma unroll
    for (int h = 0; h < H; ++h)
        out[((size_t) token * H + h) * D + threadIdx.x] = joined[h].get_result();
}

/// A block per chunk and token.
__global__ void __launch_bounds__(kThreads)
attend_part_kernel(KvRows kv, int64_t first, const float* __restrict__ all_q, const int32_t* __restrict__ ids,
                   Part* __restrict__ parts) {
    __shared__ float q[H][D];
    __shared__ ChunkMemory m;
    const int start = blockIdx.x * kChunk, token = blockIdx.y, n = min(kChunk, count_cells(first + token) - start);
    if (n <= 0)
        return;
    load_queries(all_q, token, q);
    float values[H];
    attend_chunk(kv, q, ids ? ids + (size_t) token * kTopK : nullptr, start, n, m, values);
    Part& part = parts[(size_t) token * kChunks + blockIdx.x];
#pragma unroll
    for (int h = 0; h < H; ++h)
        part.values[h][threadIdx.x] = values[h];
    if (threadIdx.x < H)
        part.top[threadIdx.x] = m.top[threadIdx.x], part.sum[threadIdx.x] = m.sum[threadIdx.x];
}

/// A block per kMergeHeads heads and token.
__global__ void __launch_bounds__(kThreads)
join_parts_kernel(const Part* __restrict__ parts, int64_t first, float* __restrict__ out) {
    const int token = blockIdx.y, chunks = divide_up(count_cells(first + token), kChunk);
#pragma unroll
    for (int i = 0; i < kMergeHeads; ++i) {
        const int h = blockIdx.x * kMergeHeads + i;
        Joined joined;
        for (int c = 0; c < chunks; ++c) {
            const Part& part = parts[(size_t) token * kChunks + c];
            joined.add_chunk(part.top[h], part.sum[h], part.values[h][threadIdx.x]);
        }
        out[((size_t) token * H + h) * D + threadIdx.x] = joined.get_result();
    }
}

/// Tells whether so few tokens attend at once that their chunks get blocks of their own.
constexpr int kMostPartTokens = 16;
constexpr bool has_block_per_chunk(int n_tok) { return n_tok <= kMostPartTokens; }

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
    for (int t = 0; t < n_tok; t += kSearchTokens) {
        const int n = std::min(kSearchTokens, n_tok - t);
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
    return (size_t) cells * (size_t) std::min(n_tok, kSearchTokens) * sizeof(float);
}

void attend(const KvRows& kv, int64_t first, const float* q, const int32_t* ids, float* out, int n_tok, void* scratch,
            void* stream) {
    check_arguments(kv && kv.bytes == MqaCache::kKvBytes && first >= 0 && q && out && n_tok > 0 &&
                        (ids || first + n_tok <= kTopK) && (scratch || !has_block_per_chunk(n_tok)), "attend");
    const cudaStream_t s = (cudaStream_t) stream;
    if (has_block_per_chunk(n_tok)) {
        Part* const parts = (Part*) scratch;
        const int chunks = divide_up(std::min(first + n_tok, (int64_t) kTopK), kChunk);
        attend_part_kernel<<<dim3((unsigned) chunks, (unsigned) n_tok), kThreads, 0, s>>>(kv, first, q, ids, parts);
        join_parts_kernel<<<dim3(H / kMergeHeads, (unsigned) n_tok), kThreads, 0, s>>>(parts, first, out);
    } else {
        attend_token_kernel<<<n_tok, kThreads, 0, s>>>(kv, first, q, ids, out);
    }
    check_launch("attend");
}

size_t get_attend_scratch_bytes(int max_tokens) {
    return (size_t) std::min(max_tokens, kMostPartTokens) * kChunks * sizeof(Part);
}

}  // namespace strata::nemochonk
