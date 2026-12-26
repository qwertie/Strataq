// include/strata/models/common/kernels/attend_cells.cuh - attention whose query heads share a few key and value heads:
// KV of them, with 16 query heads each, that together have 256 key and 256 value elements a cell.  Mistral 5
// NemoChonk's MQA has one of 256, Muse Glimmer two of 128.
//
// A cell is a row of KvRows: the keys [KV][256 / KV], then the values, as FP16.  A token's cells are taken kChunk at a
// time.  Each chunk gives, per query head, a softmax over its own cells: the highest score, the sum of the exponentials
// relative to it, and the values they weigh.  Joined::add_chunk then joins the chunks one after the other.  A block per
// token does it all (many tokens), or up to kMostParts blocks a token each leave the join of a run of its chunks in
// memory for a block per few heads to join (few tokens, or many cells).  How a token's chunks are cut into runs
// depends on its number of cells alone, and both ways do the same arithmetic in the same order while a run is one
// chunk, so how the tokens are cut into calls does not change a bit of the results.
#pragma once

#include "strata/common/kernels/launch_check.hpp"
#include "strata/common/kernels/s26_tsum.cuh"
#include "strata/models/common/kernels/index_search.cuh"
#include "strata/models/common/kv_rows.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>

namespace strata::models::attend_cells {

constexpr int kThreads = 256, kWarps = kThreads / 32;
constexpr int kGroupHeads = 16;    // query heads of one key and value head
constexpr int kElements = 256;     // key elements of a cell, and value elements
constexpr int kChunk = 64;         // cells a step takes
constexpr int kMostParts = 32;     // runs of chunks of a token
constexpr int kPartTokens = 16;    // tokens whose parts one launch computes: bounds the scratch
constexpr int kMergeHeads = 4;     // query heads (of each key head) a block of the join finishes
constexpr int kValues = kGroupHeads * kElements;   // query and output elements of a token

__host__ __device__ constexpr int divide_up(int64_t n, int by) { return (int) ((n + by - 1) / by); }

/// Which cells the tokens attend to: the last `window` up to their own, or the cells `ids` [n_tok][window].
struct Cells {
    const int32_t* ids = nullptr;
    int64_t window = 0;

    __host__ __device__ int count(int64_t position) const {
        return (int) (position + 1 < window ? position + 1 : window);
    }
    /// Gets the row of cell `i` of the `n` cells of token `token` at `position`.
    __device__ __forceinline__ int64_t get_row(int token, int64_t position, int n, int i) const {
        return ids ? ids[(size_t) token * window + i] : position + 1 - n + i;
    }
};

/// What a run of a token's chunks gives.
template <int KV> struct Part {
    float top[KV * kGroupHeads], sum[KV * kGroupHeads];
    float values[kGroupHeads][kElements];   ///< of query head h of each key head
};

/// The shared memory of a block that attends.
template <int KV> struct ChunkMemory {
    float q[KV * kGroupHeads][kElements / KV];
    float p[KV * kGroupHeads][kChunk];
    float top[KV * kGroupHeads], sum[KV * kGroupHeads];
    const uint8_t* cells[kChunk];
};

/// Computes the chunk of `n` cells whose rows are in `m.cells`: `m.top` and `m.sum`, and in `values` the value element
/// of this thread for each query head of its key head.
template <int KV>
__device__ __forceinline__ void attend_chunk(int n, ChunkMemory<KV>& m, float (&values)[kGroupHeads]) {
    constexpr int kHeads = KV * kGroupHeads, kDim = kElements / KV, kLanes = 32 / KV;
    constexpr float kScale = KV == 1 ? 1.0f / 16.0f : 0.0883883476f;   // 1 / sqrt(kDim)
    static_assert(KV == 1 || KV == 2);
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;

    // the scores: a warp takes a cell, a lane 8 of its 256 key elements, and each 2 / KV lanes end with a head's sum
    const int group = lane / kLanes, lane_of_group = lane % kLanes;
#pragma unroll 1
    for (int c = warp; c < n; c += kWarps) {
        float k[8], dots[kGroupHeads];
        Fp16Keys::read(m.cells[c], lane * 8, k);
#pragma unroll
        for (int h = 0; h < kGroupHeads; ++h) {
            const float* qh = m.q[group * kGroupHeads + h] + lane_of_group * 8;
            dots[h] = qh[0] * k[0];
#pragma unroll
            for (int i = 1; i < 8; ++i)
                dots[h] = fmaf(qh[i], k[i], dots[h]);
        }
        const float dot = kernels::s26ts::tsum<kGroupHeads, kLanes / 2>(dots, lane);
        if (lane % (2 / KV) == 0)
            m.p[group * kGroupHeads + lane_of_group * KV / 2][c] = dot * kScale;
    }
    __syncthreads();

    // the softmax: a warp takes every kWarps-th head
#pragma unroll
    for (int h = warp; h < kHeads; h += kWarps) {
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
    const int first_head = threadIdx.x / kDim * kGroupHeads;
#pragma unroll
    for (int h = 0; h < kGroupHeads; ++h)
        values[h] = 0.0f;
    for (int c = 0; c < n; ++c) {
        const float v = __half2float(__ushort_as_half(((const uint16_t*) m.cells[c])[kElements + threadIdx.x]));
#pragma unroll
        for (int h = 0; h < kGroupHeads; ++h)
            values[h] = fmaf(m.p[first_head + h][c], v, values[h]);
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

/// Joins the chunks [begin, end) of the token at `position`: `joined` gets one per query head of this thread's key
/// head.
template <int KV>
__device__ __forceinline__ void attend_chunks(const KvRows& kv, const Cells& cells, const float* q, int token,
                                              int64_t position, int begin, int end, ChunkMemory<KV>& m,
                                              Joined (&joined)[kGroupHeads]) {
    constexpr int kDim = kElements / KV;
    const int first_head = threadIdx.x / kDim * kGroupHeads, i = threadIdx.x % kDim;
#pragma unroll
    for (int h = 0; h < kGroupHeads; ++h)
        m.q[first_head + h][i] = q[(size_t) token * kValues + (first_head + h) * kDim + i];
    const int count = cells.count(position);
    for (int chunk = begin; chunk < end; ++chunk) {
        const int start = chunk * kChunk, n = min(kChunk, count - start), c = threadIdx.x;
        if (c < n)
            m.cells[c] = kv.row(cells.get_row(token, position, count, start + c));
        __syncthreads();
        float values[kGroupHeads];
        attend_chunk<KV>(n, m, values);
#pragma unroll
        for (int h = 0; h < kGroupHeads; ++h)
            joined[h].add_chunk(m.top[first_head + h], m.sum[first_head + h], values[h]);
        __syncthreads();   // the next chunk overwrites m
    }
}

/// Gets where this thread's value element of query head `h` of its key head goes.
template <int KV> __device__ __forceinline__ size_t get_output(int token, int h) {
    constexpr int kDim = kElements / KV;
    return (size_t) token * kValues + (threadIdx.x / kDim * kGroupHeads + h) * kDim + threadIdx.x % kDim;
}

/// Gets the chunks of each part of a token with `chunks` of them.
__host__ __device__ constexpr int get_part_chunks(int chunks) { return divide_up(chunks, kMostParts); }

/// A block per token.
template <int KV>
__global__ void __launch_bounds__(kThreads)
attend_token_kernel(KvRows kv, Cells cells, int64_t first, const float* __restrict__ q, float* __restrict__ out) {
    __shared__ ChunkMemory<KV> m;
    const int token = blockIdx.x;
    Joined joined[kGroupHeads];
    attend_chunks<KV>(kv, cells, q, token, first + token, 0, divide_up(cells.count(first + token), kChunk), m, joined);
#pragma unroll
    for (int h = 0; h < kGroupHeads; ++h)
        out[get_output<KV>(token, h)] = joined[h].get_result();
}

/// A block per part and token.
template <int KV>
__global__ void __launch_bounds__(kThreads)
attend_part_kernel(KvRows kv, Cells cells, int64_t first, const float* __restrict__ q, Part<KV>* __restrict__ parts) {
    __shared__ ChunkMemory<KV> m;
    const int token = blockIdx.y, chunks = divide_up(cells.count(first + token), kChunk),
              step = get_part_chunks(chunks), begin = blockIdx.x * step;
    if (begin >= chunks)
        return;
    Joined joined[kGroupHeads];
    attend_chunks<KV>(kv, cells, q, token, first + token, begin, min(begin + step, chunks), m, joined);
    Part<KV>& part = parts[(size_t) token * kMostParts + blockIdx.x];
    constexpr int kDim = kElements / KV;
#pragma unroll
    for (int h = 0; h < kGroupHeads; ++h) {
        part.values[h][threadIdx.x] = joined[h].value;
        if (threadIdx.x % kDim == 0) {
            const int head = threadIdx.x / kDim * kGroupHeads + h;
            part.top[head] = joined[h].top;
            part.sum[head] = joined[h].sum;
        }
    }
}

/// A block per kMergeHeads query heads of each key head, and token.
template <int KV>
__global__ void __launch_bounds__(kThreads)
join_parts_kernel(const Part<KV>* __restrict__ parts, Cells cells, int64_t first, float* __restrict__ out) {
    const int token = blockIdx.y, chunks = divide_up(cells.count(first + token), kChunk),
              n = divide_up(chunks, get_part_chunks(chunks)), first_head = threadIdx.x / (kElements / KV) * kGroupHeads;
#pragma unroll
    for (int i = 0; i < kMergeHeads; ++i) {
        const int h = blockIdx.x * kMergeHeads + i;
        Joined joined;
        for (int p = 0; p < n; ++p) {
            const Part<KV>& part = parts[(size_t) token * kMostParts + p];
            joined.add_chunk(part.top[first_head + h], part.sum[first_head + h], part.values[h][threadIdx.x]);
        }
        out[get_output<KV>(token, h)] = joined.get_result();
    }
}

/// Tells whether each token gets one block: many tokens with few cells each.
inline bool has_block_per_token(int64_t most_cells, int n_tok) {
    return n_tok > kPartTokens && most_cells <= kMostParts * kChunk;
}

/// Gets the size of attend's `scratch` for calls of any number of tokens up to `max_tokens`.
template <int KV> size_t get_scratch_bytes(int max_tokens) {
    return (size_t) std::min(max_tokens, kPartTokens) * kMostParts * sizeof(Part<KV>);
}

/// out[t][h] = sum_c softmax_c(q[t][h] . key(c) / sqrt(256 / KV)) value(c) over the cells of token t, which is at
/// position `first` + t; `q` and `out`: [n_tok][16 * KV][256 / KV].
template <int KV>
void attend(const KvRows& kv, const Cells& cells, int64_t first, const float* q, float* out, int n_tok, void* scratch,
            cudaStream_t stream) {
    const int64_t most_cells = std::min(first + n_tok, cells.window);
    if (has_block_per_token(most_cells, n_tok)) {
        attend_token_kernel<KV><<<n_tok, kThreads, 0, stream>>>(kv, cells, first, q, out);
        kernels::check_launch("attend");
        return;
    }
    Part<KV>* const parts = (Part<KV>*) scratch;
    const unsigned most_parts = (unsigned) std::min(divide_up(most_cells, kChunk), kMostParts);
    for (int t = 0; t < n_tok; t += kPartTokens) {
        const unsigned n = (unsigned) std::min(kPartTokens, n_tok - t);
        const Cells own{cells.ids ? cells.ids + (size_t) t * cells.window : nullptr, cells.window};
        const size_t row = (size_t) t * kValues;
        attend_part_kernel<KV><<<dim3(most_parts, n), kThreads, 0, stream>>>(kv, own, first + t, q + row, parts);
        join_parts_kernel<KV><<<dim3(kGroupHeads / kMergeHeads, n), kThreads, 0, stream>>>(parts, own, first + t,
                                                                                         out + row);
    }
    kernels::check_launch("attend");
}

}  // namespace strata::models::attend_cells
