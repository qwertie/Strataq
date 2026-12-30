// src/models/nemochonk/kernels/cuda/attend_long.cu - see attend_long.hpp.
//
// A token's cells are taken kCells at a time.  Tensor cores multiply their keys with the 16 query heads, and their
// values with the softmax's weights, which are relative to the highest score so far; a higher one scales the sums down.
// What takes the time is reading the cells (1 KB each, anywhere in the cache): the next ones are on their way while
// some are computed.
#include "attend_long.hpp"

#include "strata/common/kernels/launch_check.hpp"
#include "strata/models/nemochonk/kernels/attention.hpp"

#include <cuda_runtime.h>

#if defined(__HIPCC__)

namespace strata::nemochonk {
bool has_attend_long() { return false; }
void attend_long(const models::KvRows&, int64_t, const float*, const int32_t*, float*, int, void*) {}
}  // namespace strata::nemochonk

#else

#include "strata/common/kernels/mma_card.hpp"

#include <cuda_fp16.h>

#include <cfloat>

namespace strata::nemochonk {
namespace {

using models::KvRows;
constexpr int H = 16, D = 256;                // query heads, and elements of a query, a key and a value
constexpr int kThreads = 256, kCells = 32;
constexpr int kPieces = D / 8;                // 16-byte pieces of a key or a value
constexpr float kWeightScale = 32768.0f;      // of the weights, so that FP16 holds those down to 2e-9 of the highest
static_assert(Geometry{}.n_head == H && Geometry{}.head_dim == D && MqaCache::kKvBytes == 4 * D);

struct Memory {
    uint16_t cells[2][2][kCells][D];   // [stage][keys, values]: a row's pieces turn with the row, as get_piece says
    const uint8_t* at[kTopK];          // the token's cells
    __half q[H][D];                    // each head's divided by q_scale
    float scores[2][H][kCells];        // of each half of the elements
    __half weights[H][kCells];
    float q_scale[H], fade[H], sum[H];
};

// Rows that a warp loads together lie in different banks.
__device__ __forceinline__ int get_piece(int row, int piece) { return (piece ^ (row & 7)) * 8; }
__device__ __forceinline__ int get_weight_piece(int head, int piece) { return (piece ^ (head >> 1 & 3)) * 8; }

__device__ __forceinline__ unsigned get_shared_address(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void load_tile(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(get_shared_address(p)));
}
__device__ __forceinline__ void load_turned_tile(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(get_shared_address(p)));
}
/// sums[16][8] += a[16][16] b[16][8]; lane l has rows l / 4 and l / 4 + 8, columns l % 4 * 2 and the next one.
__device__ __forceinline__ void multiply_tile(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

/// Starts to read cells `first` .. of the token's `n` into `stage`; those past the last are zeros.
__device__ __forceinline__ void fetch(Memory& m, int stage, int first, int n) {
#pragma unroll
    for (int i = 0; i < kCells * 2 * kPieces / kThreads; ++i) {
        const int id = i * kThreads + threadIdx.x, cell = id / (2 * kPieces), piece = id % (2 * kPieces);
        const bool is_cell = first + cell < n;
        uint16_t* const to = m.cells[stage][piece / kPieces][cell] + get_piece(cell, piece % kPieces);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(get_shared_address(to)),
                     "l"(m.at[is_cell ? first + cell : 0] + piece * 16), "r"(is_cell ? 16 : 0) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

/// Rounds query head `h` to FP16 after a division by a power of two that brings its largest element below 1.
__device__ __forceinline__ void load_query(Memory& m, const float* q, int h, int lane) {
    float top = 0.0f, v[D / 32];
#pragma unroll
    for (int i = 0; i < D / 32; ++i) {
        v[i] = q[h * D + i * 32 + lane];
        top = fmaxf(top, fabsf(v[i]));
    }
#pragma unroll
    for (int lanes = 16; lanes > 0; lanes >>= 1)
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, lanes));
    int exponent = 0;
    if (isfinite(top))
        frexpf(top, &exponent);
    exponent = min(max(exponent, -120), 120);
    const float inverse = ldexpf(1.0f, -exponent);
    if (lane == 0)
        m.q_scale[h] = ldexpf(1.0f, exponent) / 16.0f;   // (with attention's 1 / sqrt(D))
#pragma unroll
    for (int i = 0; i < D / 32; ++i) {
        const int at = i * 32 + lane;
        m.q[h][get_piece(h, at / 8) + at % 8] = __float2half_rn(v[i] * inverse);
    }
}

/// Turns the scores of head `h` for the stage's `n` cells into weights relative to the highest score so far, `top`.
__device__ __forceinline__ void weigh(Memory& m, int h, int n, int lane, float& top, float& sum) {
    const float score = lane < n ? (m.scores[0][h][lane] + m.scores[1][h][lane]) * m.q_scale[h] : -FLT_MAX;
    float new_top = fmaxf(top, score);
#pragma unroll
    for (int lanes = 16; lanes > 0; lanes >>= 1)
        new_top = fmaxf(new_top, __shfl_xor_sync(0xffffffffu, new_top, lanes));
    const __half weight = __float2half_rn(lane < n ? expf(score - new_top) * kWeightScale : 0.0f);
    m.weights[h][get_weight_piece(h, lane / 8) + lane % 8] = weight;
    float added = __half2float(weight);
#pragma unroll
    for (int lanes = 16; lanes > 0; lanes >>= 1)
        added += __shfl_xor_sync(0xffffffffu, added, lanes);
    const float fade = expf(top - new_top);
    if (lane == 0)
        m.fade[h] = fade;
    sum = fmaf(sum, fade, added);
    top = new_top;
}
#endif

__global__ void __launch_bounds__(kThreads, 1)
attend_long_kernel(KvRows kv, const int32_t* __restrict__ ids, int64_t first, const float* __restrict__ all_q,
                   float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(128) uint8_t shared[];
    Memory& m = *reinterpret_cast<Memory*>(shared);
    const int token = blockIdx.x, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int n = (int) min((int64_t) kTopK, first + token + 1);
    for (int i = tid; i < n; i += kThreads)
        m.at[i] = kv.row(ids ? ids[(size_t) token * kTopK + i] : i);
#pragma unroll
    for (int i = 0; i < 2; ++i)
        load_query(m, all_q + (size_t) token * H * D, warp + i * 8, lane);
    __syncthreads();
    fetch(m, 0, 0, n);

    constexpr int kSteps = D / 2 / 16;   // of 16 elements, in this warp's half of them
    uint32_t q[kSteps][4];
    const int half = warp / 4;
#pragma unroll
    for (int k = 0; k < kSteps; ++k)
        load_tile(q[k], &m.q[lane % 16][get_piece(lane % 16, half * 16 + k * 2 + lane / 16)]);

    float top[2] = {-FLT_MAX, -FLT_MAX}, sum[2] = {};
    float values[4][4] = {};   // [tile of 8 elements]: multiply_tile's sums
    for (int cell = 0, stage = 0; cell < n; cell += kCells, stage ^= 1) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();   // the stage has landed, and no warp reads the other one any more
        fetch(m, stage ^ 1, cell + kCells, n);

        float dots[4] = {};
        const int tile = warp % 4 * 8;   // this warp's cells
#pragma unroll
        for (int k = 0; k < kSteps; k += 2) {
            const int row = tile + (lane & 7);
            uint32_t keys[4];   // 8 cells by 32 elements
            load_tile(keys, &m.cells[stage][0][row][get_piece(row, half * 16 + k * 2 + (lane >> 3))]);
            multiply_tile(dots, q[k], keys[0], keys[1]);
            multiply_tile(dots, q[k + 1], keys[2], keys[3]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
            m.scores[half][lane / 4 + i / 2 * 8][tile + lane % 4 * 2 + i % 2] = dots[i];
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 2; ++i)
            weigh(m, warp + i * 8, n - cell, lane, top[i], sum[i]);
        __syncthreads();

        const float fade[2] = {m.fade[lane / 4], m.fade[lane / 4 + 8]};
#pragma unroll
        for (int i = 0; i < 16; ++i)
            values[i / 4][i % 4] *= fade[i % 4 / 2];
#pragma unroll
        for (int k = 0; k < kCells / 16; ++k) {
            uint32_t weights[4];
            load_tile(weights, &m.weights[lane % 16][get_weight_piece(lane % 16, k * 2 + lane / 16)]);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int row = k * 16 + (lane & 15);
                uint32_t v[4];   // 16 cells by 16 elements
                load_turned_tile(v, &m.cells[stage][1][row][get_piece(row, warp * 4 + i * 2 + (lane >> 4))]);
                multiply_tile(values[2 * i], weights, v[0], v[1]);
                multiply_tile(values[2 * i + 1], weights, v[2], v[3]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
        if (lane == 0)
            m.sum[warp + i * 8] = sum[i];
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int h = lane / 4 + i % 2 * 8, element = (warp * 4 + i / 2) * 8 + lane % 4 * 2;
        const float2 v = {values[i / 2][i % 2 * 2], values[i / 2][i % 2 * 2 + 1]};
        *reinterpret_cast<float2*>(out + ((size_t) token * H + h) * D + element) = {v.x / m.sum[h], v.y / m.sum[h]};
    }
#endif
}

}  // namespace

bool has_attend_long() { return kernels::get_mma_card().cc >= 80; }

void attend_long(const KvRows& kv, int64_t first, const float* q, const int32_t* ids, float* out, int n_tok,
                 void* stream) {
    // (the limit is the kernel's, per GPU)
    cudaFuncSetAttribute(attend_long_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Memory));
    attend_long_kernel<<<n_tok, kThreads, sizeof(Memory), (cudaStream_t) stream>>>(kv, ids, first, q, out);
    kernels::check_launch("attend_long");
}

}  // namespace strata::nemochonk

#endif
