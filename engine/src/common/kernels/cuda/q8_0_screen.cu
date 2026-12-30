// src/common/kernels/cuda/q8_0_screen.cu - see include/strata/common/kernels/q8_0_screen.hpp.  Built with
// --use_fast_math like native_mmvq.cu, whose one-column Q8_0 arithmetic the recomputed rows repeat.
//
// The copy's layout, from Basalt-Ampere's head_proxy.cuh (MIT): first the levels of all rows, a uint4 of 2-bit levels
// for every 64 weights; then the scales, a pair of fp16 for the same 64 weights (one for each 32).  A weight is
// (level - 1.5) * scale.  Both go by tiles of 32 rows: for each 64 weights of a tile, its 32 rows lie side by side, so
// that every lane of a warp reads its own row.
#include "strata/common/kernels/q8_0_screen.hpp"

#include "strata/common/kernels/dp4a.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace strata::kernels {

#if defined(__HIPCC__)
bool q8_0_screen_supported(int) { return false; }
size_t q8_0_screen_bytes(int, int64_t) { return 0; }
size_t q8_0_screen_scratch_bytes(int64_t) { return 0; }
void q8_0_screen_pack(const void*, int, int64_t, void*, void*) {}
void q8_0_screen_scores(const void*, const void*, const void*, float*, int, int64_t, void*, void*) {}
#else

namespace {

struct Q80Block {
    half d;
    int8_t qs[32];
};
struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q80Block) == 34 && sizeof(Q81Block) == 36);

constexpr int kTileRows = 32;
constexpr int kRescoreBlocks = 128, kRescoreWarps = 8;
/// The rows a block of the rescoring can list: all of its rows up to 262144 rows in the matrix.  In a larger one, rows
/// that do not fit keep the copy's score.
constexpr int kListed = 2048;

/// Gets how many uint4 of levels a row has.
__host__ __device__ constexpr int get_row_words(int n_in) { return n_in / 64; }
int64_t get_tiles(int64_t n_rows) { return (n_rows + kTileRows - 1) / kTileRows; }
size_t get_scales_offset(int n_in, int64_t n_rows) {
    return (size_t) get_tiles(n_rows) * get_row_words(n_in) * kTileRows * sizeof(uint4);
}

__device__ __forceinline__ int get_level(float w, float step) {
    return min(3, max(0, (int) floorf(w / step + 2.0f)));
}

/// Fits a group of 32 weights.  `step` gets the scale to take their levels with, the one of six with the least squared
/// error.  Returns the scale to store: the step stretched by sqrt(|w|^2 / <w, copy>), because the best rows' scores
/// would come out too low with the step itself.
__device__ __forceinline__ half fit_group(const float (&w)[32], float& step) {
    float amax = 1e-9f;
    for (float v : w) amax = fmaxf(amax, fabsf(v));
    float best_error = INFINITY;
    for (int t = 0; t < 6; ++t) {
        const float s = __half2float(__float2half(amax / 1.5f * (1.0f - 0.1f * (float) t)));
        float error = 0.0f;
        for (float v : w) {
            const float e = ((float) get_level(v, s) - 1.5f) * s - v;
            error += e * e;
        }
        if (error < best_error) {
            best_error = error;
            step = s;
        }
    }
    float ww = 0.0f, wc = 0.0f;
    for (float v : w) {
        ww += v * v;
        wc += v * ((float) get_level(v, step) - 1.5f) * step;
    }
    return __float2half(wc > 0.0f ? step * sqrtf(ww / wc) : step);
}

/// Makes the copy; each thread does a group of 32 weights.
__global__ void q8_0_screen_pack_kernel(const Q80Block* __restrict__ rows, int nb, int64_t n_rows,
                                        uint32_t* __restrict__ levels, uint16_t* __restrict__ scales) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows * nb) return;
    const int64_t row = i / nb;
    const int g = (int) (i % nb);
    const float d = __half2float(rows[i].d);
    float w[32], step = 0.0f;
    for (int l = 0; l < 32; ++l) w[l] = d * (float) rows[i].qs[l];
    const half scale = fit_group(w, step);
    // the group's half of its uint4, and of the uint32 of two scales
    const size_t at = ((size_t) (row / kTileRows) * (nb / 2) + g / 2) * kTileRows + row % kTileRows;
    for (int c = 0; c < 2; ++c) {
        uint32_t word = 0;
        for (int v = 0; v < 16; ++v)   // value v: byte v % 4 of the q8_1 word v / 4, at that word's bit pair
            word |= (uint32_t) get_level(w[16 * c + v], step) << (8 * (v % 4) + 2 * (v / 4));
        levels[at * 4 + 2 * (g % 2) + c] = word;
    }
    scales[at * 2 + g % 2] = __half_as_ushort(scale);
}

/// Scores every row from the copy, and stores each tile's best score.  A block does a tile of 32 rows: every lane a
/// row, every warp a quarter of the columns.
template <int N_IN>
__global__ void __launch_bounds__(128) q8_0_screen_score_kernel(const uint4* __restrict__ levels,
                                                                const uint32_t* __restrict__ scales,
                                                                const Q81Block* __restrict__ x, int n_rows,
                                                                float* __restrict__ scores,
                                                                float* __restrict__ tile_max) {
    constexpr int NB = N_IN / 32, W = get_row_words(N_IN) / 4;
    __shared__ __align__(16) int codes[N_IN / 4];
    __shared__ float dx[NB], mid[NB];   // a block's scale, and 1.5 * scale * the sum of its codes
    __shared__ float part[4][32];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const size_t base = ((size_t) blockIdx.x * get_row_words(N_IN) + warp * W) * kTileRows + lane;
    uint4 w[W];
    uint32_t s[W];
#pragma unroll
    for (int j = 0; j < W; ++j) {
        w[j] = __ldcs(levels + base + (size_t) j * kTileRows);
        s[j] = __ldcs(scales + base + (size_t) j * kTileRows);
    }
    for (int i = tid; i < N_IN / 4; i += 128) codes[i] = reinterpret_cast<const int*>(x[i / 8].qs)[i % 8];
    if (tid < NB) {
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) sum = STRATA_DP4A(0x01010101, reinterpret_cast<const int*>(x[tid].qs)[i], sum);
        dx[tid] = __low2float(x[tid].ds);
        mid[tid] = 1.5f * dx[tid] * (float) sum;
    }
    __syncthreads();
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < W; ++j) {
        const uint32_t v[4] = {w[j].x, w[j].y, w[j].z, w[j].w};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int g = 2 * (warp * W + j) + h;
            int dot = 0;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int4 q = *reinterpret_cast<const int4*>(&codes[8 * g + 4 * c]);
                const uint32_t l = v[2 * h + c];
                dot = STRATA_DP4A((int) (l & 0x03030303u), q.x, dot);
                dot = STRATA_DP4A((int) ((l >> 2) & 0x03030303u), q.y, dot);
                dot = STRATA_DP4A((int) ((l >> 4) & 0x03030303u), q.z, dot);
                dot = STRATA_DP4A((int) ((l >> 6) & 0x03030303u), q.w, dot);
            }
            acc += __half2float(__ushort_as_half((unsigned short) (s[j] >> (16 * h)))) * (dx[g] * (float) dot - mid[g]);
        }
    }
    part[warp][lane] = acc;
    __syncthreads();
    if (warp != 0) return;
    const int row = blockIdx.x * kTileRows + lane;
    float score = part[0][lane] + part[1][lane] + part[2][lane] + part[3][lane];
    if (row < n_rows) scores[row] = score;
    else score = -INFINITY;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) score = fmaxf(score, __shfl_xor_sync(0xffffffffu, score, o));
    if (lane == 0) tile_max[blockIdx.x] = score;
}

/// Computes row `w` . x with one warp, in the order of native_mmvq's one-column Q8_0 kernel.  There thread 32 v + lane
/// adds the blocks 8 v + lane / 4 + 32 p over p at the 8 values 8 (lane % 4)..; then warp 0 adds the warps v in order,
/// then the butterfly.
__device__ __forceinline__ float dot_row(const Q80Block* __restrict__ w, const Q81Block* __restrict__ x, int nb) {
    const int lane = threadIdx.x & 31, at = 2 * (lane % 4);
    float sum = 0.0f;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        float s = 0.0f;
        for (int b = 8 * v + lane / 4; b < nb; b += 32) {
            const auto* wh = reinterpret_cast<const uint16_t*>(w[b].qs) + 2 * at;
            const auto* xw = reinterpret_cast<const int*>(x[b].qs) + at;
            int dot = STRATA_DP4A((int) (wh[0] | ((uint32_t) wh[1] << 16)), xw[0], 0);
            dot = STRATA_DP4A((int) (wh[2] | ((uint32_t) wh[3] << 16)), xw[1], dot);
            const float dw = w[b].d, dx = __low2float(x[b].ds);
            s += dw * dx * (float) dot;
        }
        sum = v == 0 ? s : sum + s;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    return sum;
}

/// Recomputes the rows whose copy scores within `margin` of the best one.  A block takes every gridDim.x-th tile, lists
/// such rows of it and gives each to a warp.
__global__ void __launch_bounds__(kRescoreWarps * 32) q8_0_rescore_kernel(const Q80Block* __restrict__ rows,
                                                                          const Q81Block* __restrict__ x, int nb,
                                                                          int n_rows, int n_tiles, float margin,
                                                                          const float* __restrict__ tile_max,
                                                                          float* __restrict__ scores) {
    __shared__ int list[kListed];
    __shared__ int listed;
    __shared__ float best[kRescoreWarps];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (tid == 0) listed = 0;
    float top = -INFINITY;
    for (int i = tid; i < n_tiles; i += blockDim.x) top = fmaxf(top, tile_max[i]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
    if (lane == 0) best[warp] = top;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < kRescoreWarps; ++i) top = fmaxf(top, best[i]);
    const float from = top - margin;
    for (int i = warp, tile; (tile = blockIdx.x + i * gridDim.x) < n_tiles; i += kRescoreWarps) {
        if (!(tile_max[tile] >= from)) continue;
        const int row = tile * kTileRows + lane;
        if (row < n_rows && scores[row] >= from) {
            const int at = atomicAdd(&listed, 1);
            if (at < kListed) list[at] = row;
        }
    }
    __syncthreads();
    const int n = min(listed, kListed);
    for (int i = warp; i < n; i += kRescoreWarps) {
        const float score = dot_row(rows + (size_t) list[i] * nb, x, nb);
        if (lane == 0) scores[list[i]] = score;
    }
}

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

bool q8_0_screen_supported(int n_in) { return n_in == 2048 || n_in == 2560 || n_in == 3072; }

size_t q8_0_screen_bytes(int n_in, int64_t n_rows) {
    return get_scales_offset(n_in, n_rows) / sizeof(uint4) * (sizeof(uint4) + sizeof(uint32_t));
}

size_t q8_0_screen_scratch_bytes(int64_t n_rows) { return (size_t) get_tiles(n_rows) * sizeof(float); }

void q8_0_screen_pack(const void* q8_0_rows, int n_in, int64_t n_rows, void* screen, void* stream) {
    const int64_t groups = n_rows * (n_in / 32);
    auto* scales = reinterpret_cast<uint16_t*>(static_cast<char*>(screen) + get_scales_offset(n_in, n_rows));
    q8_0_screen_pack_kernel<<<(unsigned) ((groups + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        static_cast<const Q80Block*>(q8_0_rows), n_in / 32, n_rows, static_cast<uint32_t*>(screen), scales);
    check_launch("q8_0_screen_pack");
}

void q8_0_screen_scores(const void* screen, const void* q8_0_rows, const void* x_q8_1, float* scores, int n_in,
                        int64_t n_rows, void* scratch, void* stream) {
    if (!q8_0_screen_supported(n_in)) throw std::invalid_argument("q8_0_screen_scores: no kernel for this row width");
    const auto st = (cudaStream_t) stream;
    const auto tiles = (unsigned) get_tiles(n_rows);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto* scales =
        reinterpret_cast<const uint32_t*>(static_cast<const char*>(screen) + get_scales_offset(n_in, n_rows));
    auto* const score = n_in == 2048   ? q8_0_screen_score_kernel<2048>
                        : n_in == 2560 ? q8_0_screen_score_kernel<2560>
                                       : q8_0_screen_score_kernel<3072>;
    score<<<tiles, 128, 0, st>>>(static_cast<const uint4*>(screen), scales, x, (int) n_rows, scores,
                                 static_cast<float*>(scratch));
    q8_0_rescore_kernel<<<std::min<unsigned>(tiles, kRescoreBlocks), kRescoreWarps * 32, 0, st>>>(
        static_cast<const Q80Block*>(q8_0_rows), x, n_in / 32, (int) n_rows, (int) tiles, kQ80ScreenMargin,
        static_cast<const float*>(scratch), scores);
    check_launch("q8_0_screen_scores");
}

#endif

}  // namespace strata::kernels
