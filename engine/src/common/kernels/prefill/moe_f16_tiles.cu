// src/common/kernels/prefill/moe_f16_tiles.cu - see include/strata/common/kernels/prefill/moe_f16_tiles.hpp.
//
// The blocks of threads take tiles from a counter: 256 rows of weights by up to 128 rows of one expert. A warp takes
// 32 rows of weights and all of the expert's, so it decodes a weight once for 16 matrix products. The weights' own
// bytes and the activations come into shared memory a step of K ahead (cp.async); of Q6_K's large blocks only one
// fits.
//
// Why FP16 and not the int8 tensor cores, which are twice as fast on paper: these formats have a scale per 16 or 32
// weights, so each int8 product must become FP32 and be scaled after 16 or 32 values, and that work limits it.
//
// For gate and up, 8 gate rows and the 8 up rows of the same features take turns, so a lane holds both factors of a
// SwiGLU value.
#include "strata/common/kernels/prefill/moe_f16_tiles.hpp"

#include "strata/base/gpu/emulate.hpp"
#include "strata/base/gpu/runtime_calls.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

#if !defined(__HIPCC__)   // (the header has stand-ins for AMD builds)
namespace strata::prefill::f16_tiles {
namespace {

constexpr int Q6_K = 14, Q8_0 = 8;   // ggml types
constexpr int WIDTH = 2048, INNER = 512;   // Qwen4-35B-A3B's experts
constexpr int THREADS = 256;
constexpr int TILE_WEIGHTS = 256, TILE_ROWS = 128;   // a tile's rows of weights, and rows of the expert
constexpr int WARP_WEIGHTS = 32;
constexpr int STEP = 64;             // values of K whose activations are copied at once
constexpr int FEATURES = TILE_WEIGHTS / 2;
constexpr float TOP = 16384.0f;      // scaled activations are below this
constexpr float WEIGHT_UNIT = 256.0f;   // decoded weights are this much too large, away from FP16's smallest numbers
constexpr float H_UNIT = 1.0f / 16;     // and the SwiGLU's results this much too small, away from its largest
static_assert(FEATURES % STEP == 0 && TILE_ROWS % fused::kTileRows == 0);

/// A weight format: BLOCK successive values of a row are in BYTES bytes, copied at once, to one of BUFFERS places.
template <int TYPE> struct Weights;
template <> struct Weights<Q6_K> { static constexpr int BLOCK = 256, BYTES = 210, BUFFERS = 1; };
template <> struct Weights<Q8_0> { static constexpr int BLOCK = 64, BYTES = 2 * 34, BUFFERS = 2; };

template <int TYPE> struct Shared {
    static constexpr int COPIED = (Weights<TYPE>::BYTES + 14 + 15) / 16 * 16;   // whole 16-byte pieces around them
    static constexpr int STRIDE = STEP + 8;   // (so that ldmatrix reads eight rows from all banks)
    union {
        struct {
            alignas(16) uint8_t weights[Weights<TYPE>::BUFFERS][TILE_WEIGHTS][COPIED];
            alignas(16) uint16_t x[2][TILE_ROWS][STRIDE];
        };
        alignas(16) uint16_t h[TILE_ROWS][FEATURES];          // a gate and up tile's results
        alignas(16) uint16_t out[TILE_ROWS][TILE_WEIGHTS];    // a down tile's
    };
    float scale[TILE_ROWS];      // of each row's activations (gate and up)
    int source[TILE_ROWS];       // each row's place in the activations
    int item;
};
static_assert(sizeof(Shared<Q6_K>) <= 101376 && sizeof(Shared<Q8_0>) <= 101376, "more than a block's shared memory");

/// fused::group's tables (moe_fused.cu), then a counter for each of the two products.
struct Tables {
    const int32_t *first_row, *first_tile;   // by expert, and the end
    const int2* tiles;                       // {expert, first row} for each 64 rows
    int* counters;
};
size_t get_tiles_at(int n_expert) { return ((size_t) (4 * n_expert + 2) * 4 + 15) / 16 * 16; }
size_t get_counters_at(int64_t n, int n_expert) { return (fused::group_bytes(n, n_expert) + 15) / 16 * 16; }
Tables get_tables(void* scratch, int64_t n, int n_expert) {
    const int32_t* p = (const int32_t*) scratch;
    uint8_t* bytes = (uint8_t*) scratch;
    return {p + n_expert, p + 3 * n_expert + 1, (const int2*) (bytes + get_tiles_at(n_expert)),
            (int*) (bytes + get_counters_at(n, n_expert))};
}

/// Where value v of a run of 16 activations is stored: a lane decodes 4 successive weights at once, which the matrix
/// products take as values 2 t, 2 t + 1, 8 + 2 t and 9 + 2 t of the 16.
__device__ __forceinline__ int get_place(int v) { return (v & 1) + 2 * (v >> 2) + 8 * ((v >> 1) & 1); }

/// Gets the power of two by which activations of at most `most` are divided, to lie below TOP.
__device__ __forceinline__ float get_power(float most) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, o));
    // (the exponent alone, one up: `most` < 2^(e + 1); 0, and what FP32 calls subnormal, count as the smallest)
    const uint32_t e = min(max(__float_as_uint(most) >> 23, 32u), 250u);
    return __uint_as_float((e + 1) << 23) * (1.0f / TOP);
}

/// A warp a row.
template <int COLS>
__global__ void scale_kernel(const float* __restrict__ x, int64_t rows, uint16_t* __restrict__ to,
                             float* __restrict__ scales) {
    const int64_t row = (int64_t) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    float v[COLS / 32], most = 0.0f;
#pragma unroll
    for (int i = 0; i < COLS / 32; ++i) {
        v[i] = x[row * COLS + 32 * i + lane];
        most = fmaxf(most, fabsf(v[i]));
    }
    const float power = get_power(most);
#pragma unroll
    for (int i = 0; i < COLS / 32; ++i)
        to[row * COLS + 32 * i + (lane & 16) + get_place(lane & 15)] =
            __half_as_ushort(__float2half_rn(v[i] * (1.0f / power)));
    if (lane == 0) scales[row] = power;
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800

__device__ __forceinline__ unsigned get_shared_address(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void copy_ahead(void* to, const void* from) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(get_shared_address(to)), "l"(from));
}
__device__ __forceinline__ void commit_copies() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void wait_for_copies() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void load_x4(uint32_t (&r)[4], const void* from) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(get_shared_address(from)));
}
/// c [16 x 8] += a [16 x 16] b [16 x 8]
__device__ __forceinline__ void multiply(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ __half2 as_half2(uint32_t x) { return *(const __half2*) &x; }
__device__ __forceinline__ uint32_t as_bits(__half2 h) { return *(const uint32_t*) &h; }
__device__ __forceinline__ uint16_t to_half(float v) {   // the nearest FP16 number's bits, at most the largest
    return __half_as_ushort(__float2half_rn(isnan(v) ? v : fminf(fmaxf(v, -65504.0f), 65504.0f)));
}

/// A row's copied bytes: 4-byte words at `words`, `shift` bits into which the block starts.
struct Bytes {
    const uint8_t* words;
    uint32_t shift;
    /// Loads the 4 bytes at `offset`, a multiple of 4.
    __device__ __forceinline__ uint32_t load(int offset) const {
        const uint32_t* const p = (const uint32_t*) (words + offset);
        return __funnelshift_r(p[0], p[1], shift);
    }
    __device__ __forceinline__ uint32_t load_half(int offset) const {   // (an even offset)
        return *(const uint16_t*) (words + offset + shift / 8);
    }
};

/// WEIGHT_UNIT times the scale of values 16 i .. 16 i + 15 of a block.
template <int TYPE> __device__ __forceinline__ float get_scale(const Bytes& b, int i) {
    if constexpr (TYPE == Q6_K) {
        const float d = __half2float(__ushort_as_half((unsigned short) b.load_half(208))) * WEIGHT_UNIT;
        return d * (float) *(const int8_t*) (b.words + b.shift / 8 + 192 + i);
    } else {
        return __half2float(__ushort_as_half((unsigned short) b.load_half(34 * (i >> 1)))) * WEIGHT_UNIT;
    }
}

/// Gets values 16 i + at .. + 3 of a block times `scale`, as two pairs of FP16 numbers.
template <int TYPE>
__device__ __forceinline__ void decode_four(const Bytes& b, int i, int at, __half2 scale, uint32_t& first,
                                            uint32_t& second) {
    uint32_t codes;
    float zero;   // what a code of 0 is, plus 1024: a byte below 0x64 in an FP16 number is 1024 + that byte
    if constexpr (TYPE == Q6_K) {
        // (each half of 128 values: 64 bytes of low nibbles for two lots of 64 values, 32 bytes of high bits for all)
        const int half = i >> 3, part = (i >> 1) & 3, in32 = 16 * (i & 1);
        const uint32_t low = b.load(64 * half + 32 * (part & 1) + in32 + at) >> (4 * (part >> 1));
        const uint32_t high = b.load(128 + 32 * half + in32 + at) >> (2 * part);
        codes = (low & 0x0F0F0F0Fu) | ((high & 0x03030303u) << 4);
        zero = 1024.0f + 32.0f;
    } else {
        const int from = 34 * (i >> 1) + 2 + b.shift / 8;   // (the blocks of 34 bytes are 2 bytes out of step)
        const Bytes c{b.words + (from & ~3), 8 * (uint32_t) (from & 3)};
        codes = c.load(16 * (i & 1) + at) ^ 0x80808080u;
        zero = 1024.0f + 128.0f;
    }
    const __half2 z = __float2half2_rn(zero);
    first = as_bits(__hmul2(__hsub2(as_half2(__byte_perm(codes, 0x64646464u, 0x4140)), z), scale));
    second = as_bits(__hmul2(__hsub2(as_half2(__byte_perm(codes, 0x64646464u, 0x4342)), z), scale));
}

/// GATE_UP: gate and up rows of format TYPE by the rows' activations `x`, and the SwiGLU, to `out`. Else: down rows by
/// those results (`x`), to `out`.
template <int TYPE, bool GATE_UP>
__global__ void __launch_bounds__(THREADS, 1)
tile_kernel(const fused::Batch b, const Tables tables, size_t weights_at, size_t up_off, size_t row_bytes,
            const uint16_t* __restrict__ x, const float* __restrict__ scales, const int32_t* __restrict__ src,
            uint16_t* __restrict__ out) {
    using W = Weights<TYPE>;
    using S = Shared<TYPE>;
    constexpr int K = GATE_UP ? WIDTH : INNER, TILES_WIDE = (GATE_UP ? 2 * INNER : WIDTH) / TILE_WEIGHTS;
    constexpr int STEPS = K / STEP, BLOCK_STEPS = W::BLOCK / STEP;
    constexpr int COLUMNS = TILE_ROWS / 8, HEIGHT = WARP_WEIGHTS / 16;   // products side by side, and on top of another
    static_assert(K % W::BLOCK == 0);
    extern __shared__ __align__(16) uint8_t shared[];
    S& s = *(S*) shared;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, group = lane >> 2, part = lane & 3;
    const int mine = warp * WARP_WEIGHTS + group;   // a lane has every eighth row of its warp's weights from this one
    int* const counter = tables.counters + (GATE_UP ? 0 : 1);
    const int first_tile = tables.first_tile[b.e0], items = (tables.first_tile[b.e1] - first_tile) * TILES_WIDE;

    while (true) {
        if (tid == 0) s.item = atomicAdd(counter, 1);
        __syncthreads();
        const int item = s.item;
        if (item >= items) return;
        const int2 tile = tables.tiles[first_tile + item / TILES_WIDE];
        const int wide = item % TILES_WIDE, expert = tile.x, row0 = tile.y;
        const bool is_second = (row0 - tables.first_row[expert]) % TILE_ROWS != 0;   // (64 rows that another tile has)
        const int n = min(TILE_ROWS, tables.first_row[expert + 1] - row0);
        if (is_second) {
            __syncthreads();   // (every thread has read s.item)
            continue;
        }
        if (tid < TILE_ROWS) {
            const int token = tid < n ? src[row0 + tid] : 0;
            s.source[tid] = GATE_UP ? token : row0 + min(tid, n - 1);
            if (GATE_UP) s.scale[tid] = scales[token];
        }
        __syncthreads();

        const uint8_t* const weights = b.blob[expert - b.e0] + weights_at;
        const auto get_row = [&](int r) {   // gate and up rows take turns of eight
            if constexpr (GATE_UP)
                return weights + ((r & 8) ? up_off : 0) +
                       (size_t) (wide * FEATURES + (r >> 4) * 8 + (r & 7)) * row_bytes;
            else
                return weights + (size_t) (wide * TILE_WEIGHTS + r) * row_bytes;
        };
        const auto start_weights = [&](int block) {
            constexpr int PIECES = S::COPIED / 16;
#pragma unroll
            for (int i = tid; i < TILE_WEIGHTS * PIECES; i += THREADS) {
                const int r = i / PIECES, piece = i % PIECES;
                const uintptr_t from = (uintptr_t) get_row(r) + block * W::BYTES;
                const uintptr_t at = (from & ~(uintptr_t) 15) + 16 * piece;
                if (at < from + W::BYTES) copy_ahead(s.weights[block % W::BUFFERS][r] + 16 * piece, (const void*) at);
            }
        };
        const auto start_activations = [&](int step) {
#pragma unroll
            for (int i = tid; i < TILE_ROWS * STEP / 8; i += THREADS) {
                const int r = i / (STEP / 8), piece = i % (STEP / 8);
                if (r < n)
                    copy_ahead(s.x[step & 1][r] + 8 * piece,
                               x + (size_t) s.source[r] * K + step * STEP + 8 * piece);
            }
        };

        // a lane's columns are rows 2 `part` and 2 `part` + 1 of each eight of the expert's
        float acc[HEIGHT][COLUMNS][4];
#pragma unroll
        for (int i = 0; i < HEIGHT * COLUMNS * 4; ++i) acc[i / COLUMNS / 4][i / 4 % COLUMNS][i % 4] = 0.0f;
        start_weights(0);
        start_activations(0);
        commit_copies();
#pragma unroll 1
        for (int step = 0; step < STEPS; ++step) {
            const int block = step / BLOCK_STEPS;
            const bool is_new = step % BLOCK_STEPS == 0;
            if (W::BUFFERS == 1 && is_new && step > 0) {
                __syncthreads();   // the last block is read
                start_weights(block);
                commit_copies();
            }
            wait_for_copies();
            __syncthreads();   // the copies are there, and the step before the last one is read
            if (step + 1 < STEPS) start_activations(step + 1);
            if (W::BUFFERS == 2 && is_new && block + 1 < K / W::BLOCK) start_weights(block + 1);
            commit_copies();
            if (W::BUFFERS == 1 && is_new && block + 1 < K / W::BLOCK)
                asm volatile("prefetch.global.L2 [%0];" ::"l"(get_row(tid) + (block + 1) * W::BYTES + (W::BYTES - 1)));
            Bytes rows[2 * HEIGHT];
#pragma unroll
            for (int i = 0; i < 2 * HEIGHT; ++i) {
                const int r = mine + 8 * i, past = (int) (((uintptr_t) get_row(r) + block * W::BYTES) & 15);
                rows[i] = {s.weights[block % W::BUFFERS][r] + (past & ~3), 8 * (uint32_t) (past & 3)};
            }
            // (a tile of few rows takes fewer products; one choice a step, as a branch between products slows them)
            const auto multiply_step = [&]<int WIDE>() {
#pragma unroll
                for (int k = 0; k < STEP / 16; ++k) {
                    const int i16 = step % BLOCK_STEPS * (STEP / 16) + k;
                    uint32_t a[HEIGHT][4];
#pragma unroll
                    for (int i = 0; i < 2 * HEIGHT; ++i)
                        decode_four<TYPE>(rows[i], i16, 4 * part, __float2half2_rn(get_scale<TYPE>(rows[i], i16)),
                                          a[i / 2][i % 2], a[i / 2][2 + i % 2]);
#pragma unroll
                    for (int c = 0; c < WIDE; c += 2) {
                        // 16 rows, of which each lane addresses row (lane & 7) of one 8 x 8 matrix
                        uint32_t v[4];
                        load_x4(v, s.x[step & 1][8 * c + 8 * (lane >> 4) + (lane & 7)] + 16 * k +
                                       8 * ((lane >> 3) & 1));
#pragma unroll
                        for (int i = 0; i < HEIGHT; ++i) {
                            multiply(acc[i][c], a[i], v[0], v[1]);
                            multiply(acc[i][c + 1], a[i], v[2], v[3]);
                        }
                    }
                }
            };
            if (n > 96) multiply_step.template operator()<16>();
            else if (n > 64) multiply_step.template operator()<12>();
            else if (n > 32) multiply_step.template operator()<8>();
            else multiply_step.template operator()<4>();
        }
        __syncthreads();   // the last step is read

        // the results go through shared memory, so that they are written in whole pieces of 16 bytes
#pragma unroll
        for (int c = 0; c < COLUMNS; ++c)
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int r = 8 * c + 2 * part + q;
                const float unit = (GATE_UP ? s.scale[r] : 1.0f / H_UNIT) * (1.0f / WEIGHT_UNIT);
#pragma unroll
                for (int i = 0; i < HEIGHT; ++i) {
                    const float v[2] = {acc[i][c][q] * unit, acc[i][c][2 + q] * unit};
                    if constexpr (GATE_UP) {
                        const int feature = warp * (WARP_WEIGHTS / 2) + 8 * i + group;
                        s.h[r][feature / 16 * 16 + get_place(feature % 16)] =
                            to_half(v[0] / (1.0f + __expf(-v[0])) * v[1] * H_UNIT);
                    } else {
                        s.out[r][mine + 16 * i] = to_half(v[0]);
                        s.out[r][mine + 16 * i + 8] = to_half(v[1]);
                    }
                }
            }
        __syncthreads();
        constexpr int RESULTS = GATE_UP ? FEATURES : TILE_WEIGHTS;
        const uint16_t* const results = GATE_UP ? s.h[0] : s.out[0];
#pragma unroll
        for (int i = tid; i < TILE_ROWS * RESULTS / 8; i += THREADS) {
            const int r = i / (RESULTS / 8), piece = i % (RESULTS / 8);
            if (r < n)
                *(uint4*) (out + (size_t) (row0 + r) * (GATE_UP ? INNER : WIDTH) + wide * RESULTS + 8 * piece) =
                    *(const uint4*) (results + r * RESULTS + 8 * piece);
        }
        __syncthreads();   // the results are out before the next tile's copies overwrite them
    }
}
#else   // (an engine built for older cards too: is_supported keeps them off these)
template <int TYPE, bool GATE_UP>
__global__ void tile_kernel(const fused::Batch, const Tables, size_t, size_t, size_t, const uint16_t*, const float*,
                            const int32_t*, uint16_t*) { __trap(); }
#endif

void check(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "error: prefill expert tiles: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}

int get_attribute(cudaDeviceAttr attribute) {
    int device = 0, value = 0;
    if (cudaGetDevice(&device) != cudaSuccess || cudaDeviceGetAttribute(&value, attribute, device) != cudaSuccess)
        (void) cudaGetLastError();
    return value;
}

bool is_known(int type) { return type == Q6_K || type == Q8_0; }

/// Launches the products of format `type`: a block of threads for each of the card's processors.
template <bool GATE_UP, class... Args>
void launch(int type, int64_t most_items, cudaStream_t stream, const Args&... args) {
    const unsigned blocks = (unsigned) std::min<int64_t>(most_items, get_attribute(cudaDevAttrMultiProcessorCount));
    const auto go = [&]<int TYPE>() {
        check(cudaFuncSetAttribute(tile_kernel<TYPE, GATE_UP>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   (int) sizeof(Shared<TYPE>)), "shared memory");
        tile_kernel<TYPE, GATE_UP><<<blocks, THREADS, sizeof(Shared<TYPE>), stream>>>(args...);
    };
    if (type == Q6_K) go.template operator()<Q6_K>();
    else go.template operator()<Q8_0>();
}

}  // namespace

bool is_supported(const fused::NativeGeom& g) {
    return is_known(g.gu_type) && is_known(g.d_type) && g.n_embd == WIDTH && g.n_ff == INNER && g.gu_row % 2 == 0 &&
           g.d_row % 2 == 0 && g.up_off % 2 == 0 && g.down_off % 2 == 0 &&
           strata::cc_major_of(get_attribute(cudaDevAttrComputeCapabilityMajor)) >= 8;
}

size_t get_input_bytes(int64_t tokens) { return (size_t) tokens * (WIDTH * sizeof(uint16_t) + sizeof(float)); }
size_t get_scratch_bytes(int64_t n) { return (size_t) n * INNER * sizeof(uint16_t); }

void scale_input(const float* x, int64_t tokens, void* out, void* stream) {
    uint16_t* const to = (uint16_t*) out;
    float* const scales = (float*) (to + tokens * WIDTH);
    scale_kernel<WIDTH><<<(unsigned) ((tokens + 7) / 8), THREADS, 0, (cudaStream_t) stream>>>(x, tokens, to, scales);
    check(cudaGetLastError(), "input");
}

size_t get_group_bytes(int64_t n, int n_expert) { return get_counters_at(n, n_expert) + 2 * sizeof(int); }

void run(const fused::Batch& b, const fused::NativeGeom& g, int n_expert, int64_t n, void* scratch, const void* x,
         int64_t tokens, const int32_t* src, void* h, uint16_t* out, void* stream) {
    const Tables tables = get_tables(scratch, n, n_expert);
    const cudaStream_t s = (cudaStream_t) stream;
    check(gpu::set_bytes_async(tables.counters, 0, 2 * sizeof(int), s), "counters");
    const uint16_t* const values = (const uint16_t*) x;
    const float* const scales = (const float*) (values + tokens * WIDTH);
    const int64_t tiles = n / fused::kTileRows + (b.e1 - b.e0);
    launch<true>(g.gu_type, tiles * (2 * INNER / TILE_WEIGHTS), s, b, tables, (size_t) 0, g.up_off, g.gu_row, values,
                 scales, src, (uint16_t*) h);
    launch<false>(g.d_type, tiles * (WIDTH / TILE_WEIGHTS), s, b, tables, g.down_off, (size_t) 0, g.d_row,
                  (const uint16_t*) h, (const float*) nullptr, src, out);
    check(cudaGetLastError(), "launch");
}

}  // namespace strata::prefill::f16_tiles
#endif
