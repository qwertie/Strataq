// src/common/kernels/prefill/moe_mxfp4_i8.cu - see include/strata/common/kernels/prefill/moe_mxfp4_i8.hpp.
//
// Adapted from Basalt-Ampere's src/prefill/moe_mxfp4_i8.cu (MIT, engine/third_party/basalt-ampere/NOTICE.md).  The
// arithmetic is MMQ's: the int32 dot of 32 products, times the weights' scale, times the activations', added up over
// the columns in order in FP32.  The next stage's bytes are on their way while a stage is multiplied, where MMQ's tile
// loads wait for them.  New here: an entry finds its activations through its token, so they are stored once a token.
#include "strata/common/kernels/prefill/moe_mxfp4_i8.hpp"

#include "strata/common/kernels/launch_check.hpp"
#include "strata/common/kernels/mma_card.hpp"
#include "strata/common/kernels/relu_square.cuh"

#include <cuda_runtime.h>

#include <algorithm>

namespace strata::prefill {
namespace {

constexpr int kThreads = 256, kStages = 2;
constexpr int kRows = 128, kEntries = 128, kCols = 128;   // a block's weight rows and entries, a stage's columns
constexpr int kSteps = 24;          // stages that a block aims at, over one or more tiles of rows
constexpr int kBlockBytes = 17;     // MXFP4: a scale's exponent, then 32 4-bit codes
constexpr int kRawRow = 72;         // four MXFP4 blocks from an address rounded down to 8 bytes
constexpr int kRawBytes = kRows * kRawRow;

struct XBlock {   // mmq's block_q8_1_mmq for a format of one scale a 32 values
    float scale[4];
    int8_t values[128];
};
constexpr int kXPieces = sizeof(XBlock) / 16, kXBytes = kEntries * (int) sizeof(XBlock);
constexpr int kXLoads = (kXBytes / 16 + kThreads - 1) / kThreads;   // of a thread for a stage
constexpr int kShared = kStages * (kXBytes + kRawBytes) + kRows * kCols + kRows * 4 * (int) sizeof(float);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ unsigned get_shared_address(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }

__device__ __forceinline__ void load_tile(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(get_shared_address(p)));
}

__device__ __forceinline__ void multiply_tile(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

/// Gets the scale for the codes' doubled values (a block's exponent byte is FP32's).
__device__ __forceinline__ float get_half_scale(uint8_t e) {
    return __uint_as_float(e < 2 ? 0x00200000u << e : (uint32_t) (e - 1) << 23);
}

/// Gets four codes, one in each byte's high nibble, as twice their values: both signs looked up, one kept.
__device__ __forceinline__ uint32_t get_doubled_values(uint32_t q) {
    const uint32_t c = q >> 4 & 0x07070707u;
    const uint32_t pick = __byte_perm(c | c >> 4, 0u, 0x4420u);   // the four picks, a nibble each
    const uint32_t plus = __byte_perm(0x03020100u, 0x0C080604u, pick);
    const uint32_t minus = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, pick);
    uint32_t sign;   // each byte's top bit, eight times (which __byte_perm cannot do)
    asm("prmt.b32 %0, %1, 0, 0xBA98;" : "=r"(sign) : "r"(q));
    return (plus & ~sign) | (minus & sign);
}

/// Where a tile's byte is: a row's 16-byte pieces turn with the row, so that a warp's rows leave different banks.
__device__ __forceinline__ int get_code_place(int row, int byte) { return row * kCols + (byte ^ ((row & 7) << 4)); }

/// Unpacks block `b` of tile row `r`.
__device__ __forceinline__ void unpack_block(const uint8_t* raw_row, int r, int b, uint8_t* codes, float* scales) {
    const uint8_t* const block = raw_row + b * kBlockBytes;
    scales[b * kRows + r] = get_half_scale(*block);
    const uint32_t* const q = reinterpret_cast<const uint32_t*>(block + 1 - (b + 1) % 4);
    const uint32_t q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3], q4 = b == 3 ? 0u : q[4];
    const int shift = (b + 1) % 4 * 8;
    const uint32_t v0 = __funnelshift_r(q0, q1, shift), v1 = __funnelshift_r(q1, q2, shift);
    const uint32_t v2 = __funnelshift_r(q2, q3, shift), v3 = __funnelshift_r(q3, q4, shift);
    *reinterpret_cast<uint4*>(codes + get_code_place(r, b * 32)) =
        make_uint4(get_doubled_values(v0 << 4), get_doubled_values(v1 << 4), get_doubled_values(v2 << 4),
                   get_doubled_values(v3 << 4));
    *reinterpret_cast<uint4*>(codes + get_code_place(r, b * 32 + 16)) =
        make_uint4(get_doubled_values(v0), get_doubled_values(v1), get_doubled_values(v2), get_doubled_values(v3));
}

/// Stores the squared ReLU of 32 outputs of one entry, eight for each of four lanes, rounded as mmq's quantizer does.
__device__ __forceinline__ void store_relu_square(float (&v)[4][2], XBlock* to, int part, int lane, float limit,
                                                  bool is_entry) {
    float top = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float& value = v[i / 2][i % 2];
        value = kernels::get_relu_square(value, limit);
        top = fmaxf(top, value);
    }
    top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 1));
    top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 2));
    if (!is_entry)
        return;
    const float inverse = top > 0.0f ? __fdividef(127.0f, top) : 0.0f;
    if (lane % 4 == 0)
        to->scale[part] = top > 0.0f ? __fdividef(1.0f, inverse) : 0.0f;
    const auto round = [&](float x) { return (uint32_t) fminf(roundf(x * inverse), 127.0f); };
#pragma unroll
    for (int i = 0; i < 4; ++i)
        *reinterpret_cast<uint16_t*>(to->values + part * 32 + i * 8 + lane % 4 * 2) =
            (uint16_t) (round(v[i][0]) | round(v[i][1]) << 8);
}

/// Finds the expert of `slot`.  Expert e's tiles of entries are the slots from start[e] / kEntries + e on: at least as
/// many as it needs.  Its last slot is start[e + 1] / kEntries + e.  A vote over the last experts of the groups of 32,
/// then one inside the group.
__device__ __forceinline__ int find_expert(const Mxfp4Product& p, int slot, int lane) {
    const auto is_past = [&](int e) { return e < p.n && slot > e + p.start[min(e + 1, p.n)] / kEntries; };
    const int group = __popc(__ballot_sync(0xffffffffu, is_past(lane * 32 + 31))) * 32;
    return group + __popc(__ballot_sync(0xffffffffu, is_past(group + lane)));
}

#endif

/// Block i computes `tiles_each` tiles of kRows weight rows, one after the other, for kEntries entries of one expert,
/// so that their activations come from memory once.
__global__ void __launch_bounds__(kThreads, 1) multiply_kernel(const Mxfp4Product p, int tiles_each) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(128) uint8_t shared[];
    uint8_t *const x_stages = shared, *const raw_stages = x_stages + kStages * kXBytes,
            *const codes = raw_stages + kStages * kRawBytes;
    float* const scales = reinterpret_cast<float*>(codes + kRows * kCols);
    const int tid = threadIdx.x, lane = tid & 31, half = tid >> 7, quarter = tid >> 5 & 3;

    const int tiles = p.rows / kRows, blocks = (tiles + tiles_each - 1) / tiles_each;
    const int slot = blockIdx.x / blocks, first_tile = blockIdx.x % blocks * tiles_each;
    const int e = find_expert(p, slot, lane);
    if (e >= p.n)
        return;
    const int begin = p.start[e], first = begin + (slot - e - begin / kEntries) * kEntries;
    const int entries = min(kEntries, p.start[e + 1] - first);
    if (first < begin || entries <= 0)   // (the slots before the first expert's, and an expert's spare one)
        return;
    const uint8_t* const weights = reinterpret_cast<const uint8_t*>(p.expert[e]) + p.offset;
    const int row_bytes = p.cols / 32 * kBlockBytes, steps = p.cols / kCols;
    const int end = min(tiles_each, tiles - first_tile) * steps;

    const uint8_t* x_from[kXLoads];   // each of this thread's pieces in the first stage, or null
#pragma unroll
    for (int i = 0; i < kXLoads; ++i) {
        const int piece = i * kThreads + tid, entry = piece / kXPieces;
        x_from[i] = nullptr;
        if (entry < entries)
            x_from[i] = static_cast<const uint8_t*>(p.x) + piece % kXPieces * 16 +
                        (size_t) (p.x_row ? p.x_row[first + entry] : first + entry) * sizeof(XBlock);
    }
    // step i: columns i % steps of row tile i / steps
    const auto load = [&](int i) {
        const int stage = i % kStages, k = i % steps;
#pragma unroll
        for (int j = 0; j < kXLoads; ++j)
            if (x_from[j])
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(get_shared_address(
                                 x_stages + stage * kXBytes + (j * kThreads + tid) * 16)),
                             "l"(x_from[j] + (size_t) k * p.x_rows * sizeof(XBlock)) : "memory");
        const uint8_t* const from =
            weights + (size_t) (first_tile + i / steps) * kRows * row_bytes + (k * 4 * kBlockBytes & ~7);
#pragma unroll
        for (int id = 0; id < kRawBytes / 8; id += kThreads) {
            const int r = (id + tid) / 9, at = (id + tid) % 9 * 8;
            if (id + tid < kRawBytes / 8)
                asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(get_shared_address(
                                 raw_stages + stage * kRawBytes + r * kRawRow + at)),
                             "l"(from + (size_t) r * row_bytes + at) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float sums[4][4][4] = {};
    load(0);
    for (int i = 0; i < end; ++i) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();   // the stage has landed, and every warp is done with the last one, which the next load overwrites
        if (i + 1 < end)
            load(i + 1);
        const XBlock* const x = reinterpret_cast<const XBlock*>(x_stages + i % kStages * kXBytes);
        const uint8_t* const raw = raw_stages + i % kStages * kRawBytes + i % steps % 2 * 4;
#pragma unroll
        for (int id = 0; id < kRows * 4; id += kThreads) {
            const int r = (id + tid) / 4;
            unpack_block(raw + r * kRawRow, r, (id + tid) % 4, codes, scales);
        }
        __syncthreads();
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint32_t w[2][4];
            float2 w_scale[4];
#pragma unroll
            for (int j = 0; j < 2; ++j)
                load_tile(w[j], codes + get_code_place(quarter * 32 + j * 16 + (lane & 7) + (lane >> 4) * 8,
                                                       b * 32 + (lane >> 3 & 1) * 16));
#pragma unroll
            for (int j = 0; j < 4; ++j)
                w_scale[j] =
                    *reinterpret_cast<const float2*>(scales + b * kRows + quarter * 32 + j * 8 + (lane & 3) * 2);
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int at = (m * 2 + half) * 16;
                if (at >= entries)
                    break;
                uint32_t a[4];
                load_tile(a, x[at + (lane & 15)].values + b * 32 + (lane >> 4) * 16);
                const float s0 = x[at + (lane >> 2)].scale[b], s1 = x[at + (lane >> 2) + 8].scale[b];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int d[4] = {};
                    multiply_tile(d, a, w[j / 2][j % 2 * 2], w[j / 2][j % 2 * 2 + 1]);
                    sums[m][j][0] = fmaf((float) d[0] * w_scale[j].x, s0, sums[m][j][0]);
                    sums[m][j][1] = fmaf((float) d[1] * w_scale[j].y, s0, sums[m][j][1]);
                    sums[m][j][2] = fmaf((float) d[2] * w_scale[j].x, s1, sums[m][j][2]);
                    sums[m][j][3] = fmaf((float) d[3] * w_scale[j].y, s1, sums[m][j][3]);
                }
            }
        }
        if (i % steps < steps - 1)
            continue;
        const int tile = first_tile + i / steps;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            if ((m * 2 + half) * 16 >= entries)
                break;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int entry = (m * 2 + half) * 16 + h * 8 + (lane >> 2);
                float v[4][2];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    v[j / 2][j % 2] = sums[m][j / 2][h * 2 + j % 2];
                    sums[m][j / 2][h * 2 + j % 2] = 0.0f;
                }
                if (p.out_x) {
                    store_relu_square(v, static_cast<XBlock*>(p.out_x) + tile * p.out_x_rows + first + entry, quarter,
                                      lane, p.relu_limit, entry < entries);
                } else if (entry < entries) {
                    float* const out = p.out + (size_t) (first + entry) * p.rows + tile * kRows + quarter * 32 +
                                       (lane & 3) * 2;
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        *reinterpret_cast<float2*>(out + j * 8) = make_float2(v[j][0], v[j][1]);
                }
            }
        }
    }
#endif
}

}  // namespace

bool takes_mxfp4_product(int64_t rows, int64_t cols) {
    return rows % kRows == 0 && cols % (2 * kCols) == 0 && kernels::get_mma_card().cc >= 80;
}

void run_mxfp4_product(const Mxfp4Product& p, void* stream) {
    kernels::check_arguments(p.expert && p.start && p.x && (p.out || p.out_x) && p.n > 0 && p.n <= kMostExperts &&
                                 p.entries > 0 && takes_mxfp4_product(p.rows, p.cols), "run_mxfp4_product");
    // (the limit is the kernel's, per GPU)
    cudaFuncSetAttribute(multiply_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kShared);
    const int tiles = p.rows / kRows, tiles_each = std::max(1, kSteps * kCols / p.cols);
    const int64_t blocks = (p.entries / kEntries + p.n) * ((tiles + tiles_each - 1) / tiles_each);
    multiply_kernel<<<(unsigned) blocks, kThreads, kShared, (cudaStream_t) stream>>>(p, tiles_each);
    kernels::check_launch("run_mxfp4_product");
}

}  // namespace strata::prefill
