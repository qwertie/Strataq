// src/models/qwen38/prefill/gdn_prompt.cu - a prompt chunk's convolution, gated delta rule and output norm on the
// tensor cores, 16 tokens at a time (CUDA, sm_80 and later; gdn_conv_recurrence_fused in prefill/kernels.hpp).
//
// Per 16 tokens and key head, prepare_kernel convolves q and k and normalizes them. For each value head it solves the
// recurrence inside the 16 tokens: with G_i = sum_{t<=i} gate_t and L_ij = beta_i exp(G_i - G_j) k_i.k_j (j < i),
//     Delta = (I + L)^-1 diag(beta) (V - diag(exp G) K S),    out = diag(exp G) Q S + M Delta,
//     S <- exp(G_15) S + K^T diag(exp(G_15 - G)) Delta,       M_ij = exp(G_i - G_j) q_i.k_j (j <= i).
// scan_kernel carries the FP32 state through the 16-token steps in its warps' registers. norm_kernel closes the layer.
//
// Rounding: q, k, and what a product reads of S and Delta, are FP16 (S and Delta scaled by a power of two, so that the
// largest value of a warp's part uses the top of the range); the solve and M take TF32; every sum is FP32.
//
// Adapted from Basalt-Ampere's gdn_prompt.cu (MIT, third_party/basalt-ampere/NOTICE.md), which adapted Infernix's
// chunked form and ninfer's pipeline (Apache-2.0, third_party/ninfer/NOTICE.md). Changed: FP16 operands instead of
// BF16, inputs and the output before the norm in FP32, and Strataq's shapes.
#include "strata/base/settings.hpp"
#include "strata/core/geometry.hpp"
#include "strata/models/common/kernels/gdn_out_gate.cuh"
#include "strata/models/qwen38/prefill/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

#if !defined(__HIPCC__)
namespace strata::prefill {
namespace {

constexpr int S = 128;      // the state's side
constexpr int STEP = 16;    // tokens a step
constexpr int STAGES = 4;   // steps in scan_kernel's ring
constexpr float LOG2_E = 1.4426950408889634f;

template <class Shape> struct Sizes {
    static constexpr int HK = Shape::g.ssm_k_heads, HV = Shape::g.ssm_v_heads, C = Shape::g.ssm_conv_channels;
    static constexpr int PER_KEY = HV / HK;   // value heads a key head
    static_assert(HK * PER_KEY == HV && C == 2 * HK * S + HV * S);
};

/// A key head's q and k of one step, which its value heads share; [row][column] by vector_index.
struct alignas(256) Keys {
    __half q[STEP * S];
    __half k[STEP * S];
};
/// A value head's part of one step; the matrices by fragment_index.
struct alignas(256) Control {
    float solve[STEP * STEP];   // (I + L)^-1 diag(beta)
    float m[STEP * STEP];
    float decay[STEP];          // exp(G_i)
    float rest[STEP];           // exp(G_15 - G_i)
};

/// The 8 rows an ldmatrix reads lie in different banks.
__host__ __device__ constexpr int vector_index(int row, int col) { return row * S + (col ^ (row * 8 % S)); }
/// A 16 x 16 matrix as the TF32 A operands of its two mma: lane (row % 8, col % 8 / 2) finds its four values side by
/// side for each 8 columns.
__host__ __device__ constexpr int fragment_index(int row, int col) {
    return (col / 8 * 32 + (row % 8) * 4 + (col % 8) / 2) * 4 + (col % 2) * 2 + row / 8;
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800

__device__ __forceinline__ unsigned get_shared_address(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ float exp_of(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x * LOG2_E));
    return y;
}
__device__ __forceinline__ unsigned pack_halves(float low, float high) {
    return (unsigned) __half_as_ushort(__float2half_rn(low)) | (unsigned) __half_as_ushort(__float2half_rn(high)) << 16;
}
__device__ __forceinline__ void load_x2(unsigned (&r)[2], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(get_shared_address(p)));
}
__device__ __forceinline__ void load_x4(unsigned (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(get_shared_address(p)));
}
__device__ __forceinline__ void load_x4_transposed(unsigned (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(get_shared_address(p)));
}
/// c [16 x 8] += a [16 x 16] b [16 x 8]
__device__ __forceinline__ void multiply_halves(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void multiply_tf32(float (&c)[4], uint4 a, float b0, float b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(__float_as_uint(b0)), "r"(__float_as_uint(b1)));
}
__device__ __forceinline__ void copy_ahead(void* to, const void* from, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 ::"r"(get_shared_address(to)), "l"(from), "r"(bytes));
}
__device__ __forceinline__ unsigned transpose_8x8(unsigned pair) {
    unsigned v;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(v) : "r"(pair));
    return v;
}
__device__ __forceinline__ void init_barrier(uint64_t* b, unsigned count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(get_shared_address(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void wait_barrier(uint64_t* b, unsigned parity) {
    asm volatile("{\n"
                 ".reg .pred done;\n"
                 "wait_%=:\n"
                 "mbarrier.test_wait.parity.shared::cta.b64 done, [%0], %1;\n"
                 "@!done bra wait_%=;\n"
                 "}" ::"r"(get_shared_address(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(get_shared_address(b)) : "memory");
}
__device__ __forceinline__ void arrive_after_copies(uint64_t* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(get_shared_address(b)) : "memory");
}

/// The 4-tap causal convolution and its SiLU for one channel, from its inputs of the last four tokens.
__device__ __forceinline__ float convolve(float x0, float x1, float x2, float x3, const float (&w)[4]) {
    const float s = x0 * w[0] + x1 * w[1] + x2 * w[2] + x3 * w[3];
    return s / (1.0f + __expf(-s));
}

template <int PER_KEY> struct PrepareShared {
    Keys keys;
    Control control[PER_KEY];
    float gram[2][STEP * STEP];   // K K^T and Q K^T
    float sums[PER_KEY][STEP];    // G
    float beta[PER_KEY][STEP];
    float lower[PER_KEY][STEP * STEP];
    float squares[8][STEP];       // of the q rows (warps 0 to 3) and the k rows (4 to 7)
};

/// Block (step, key head): a thread a channel of q and k, then the controls of the key head's value heads.
template <class Shape>
__global__ void __launch_bounds__(256, 2) prepare_kernel(const float* __restrict__ history, const float* __restrict__ qkv,
                                                         const float* __restrict__ conv_w, const float* __restrict__ gate,
                                                         const float* __restrict__ beta, float eps, int T,
                                                         Keys* __restrict__ keys_out, Control* __restrict__ control_out) {
    constexpr int HK = Sizes<Shape>::HK, HV = Sizes<Shape>::HV, C = Sizes<Shape>::C, PER_KEY = Sizes<Shape>::PER_KEY;
    __shared__ PrepareShared<PER_KEY> sm;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int head = blockIdx.x % HK, step = blockIdx.x / HK;
    const int start = step * STEP, length = min(STEP, T - start);
    {   // the convolution, sliding down the step's rows; then each row's norm over the head
        const int col = tid % S, channel = (tid < S ? 0 : HK * S) + head * S + col;
        const float* const taps = conv_w + channel * 4;
        const float w[4] = {taps[0], taps[1], taps[2], taps[3]};
        const auto input = [&](int t) { return t >= 0 ? qkv[(int64_t) t * C + channel] : history[channel * 3 + t + 3]; };
        float x0 = input(start - 3), x1 = input(start - 2), x2 = input(start - 1), v[STEP];
#pragma unroll
        for (int r = 0; r < STEP; ++r) {
            const float x = r < length ? input(start + r) : 0.0f;
            v[r] = r < length ? convolve(x0, x1, x2, x, w) : 0.0f;
            x0 = x1; x1 = x2; x2 = x;
        }
#pragma unroll
        for (int r = 0; r < STEP; ++r) {
            float square = v[r] * v[r];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) square += __shfl_xor_sync(0xffffffffu, square, o);
            if (lane == 0) sm.squares[warp][r] = square;
        }
        __syncthreads();
        const int first = tid < S ? 0 : 4, row = lane % STEP;
        const float norm = rsqrtf(sm.squares[first][row] + sm.squares[first + 1][row] + sm.squares[first + 2][row] +
                                  sm.squares[first + 3][row] + eps);
        __half* to = tid < S ? sm.keys.q : sm.keys.k;
#pragma unroll
        for (int r = 0; r < STEP; ++r)
            to[vector_index(r, col)] = __float2half_rn(v[r] * __shfl_sync(0xffffffffu, norm, r));
    }
    // G: a running sum over 16 lanes a value head
    if (tid < STEP * PER_KEY) {
        const int j = tid / STEP, i = tid % STEP;
        const int live = min(32, STEP * PER_KEY - 32 * warp);
        const unsigned mask = live == 32 ? 0xffffffffu : (1u << live) - 1u;
        const int64_t at = (int64_t) (start + i) * HV + head + j * HK;
        float sum = i < length ? gate[at] : 0.0f;
        sm.beta[j][i] = i < length ? beta[at] : 0.0f;
#pragma unroll
        for (int o = 1; o < STEP; o <<= 1) {
            const float before = __shfl_up_sync(mask, sum, o, STEP);
            if (i >= o) sum += before;
        }
        sm.sums[j][i] = sum;
        sm.control[j].decay[i] = exp_of(sum);
        sm.control[j].rest[i] = exp_of(__shfl_sync(mask, sum, STEP - 1, STEP) - sum);
    }
    __syncthreads();
    if (tid < 64) {   // K K^T (warp 0) and Q K^T (warp 1), from the rounded q and k that the scan multiplies too
        const __half* a = warp == 0 ? sm.keys.k : sm.keys.q;
        float sum[2][4] = {};
#pragma unroll
        for (int col = 0; col < S; col += 16) {
            unsigned af[4], bf[2];
            load_x4(af, a + vector_index((lane & 7) + ((lane >> 3) & 1) * 8, col + (lane >> 4) * 8));
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                load_x2(bf, sm.keys.k + vector_index(n * 8 + (lane & 7), col + ((lane >> 3) & 1) * 8));
                multiply_halves(sum[n], af, bf[0], bf[1]);
            }
        }
#pragma unroll
        for (int n = 0; n < 2; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                sm.gram[warp][(lane / 4 + (i / 2) * 8) * STEP + n * 8 + (lane & 3) * 2 + (i & 1)] = sum[n][i];
    }
    __syncthreads();
    for (int e = tid; e < PER_KEY * STEP * STEP; e += 256) {
        const int j = e / (STEP * STEP), r = e / STEP % STEP, c = e % STEP;
        // (nothing is computed above the diagonal, where the exponential could overflow)
        const float decay = r >= c ? exp_of(sm.sums[j][r] - sm.sums[j][c]) : 0.0f;
        sm.lower[j][r * STEP + c] = r > c ? sm.beta[j][r] * sm.gram[0][r * STEP + c] * decay : 0.0f;
        sm.control[j].m[fragment_index(r, c)] = r >= c ? sm.gram[1][r * STEP + c] * decay : 0.0f;
    }
    __syncthreads();
    if (tid < PER_KEY * STEP) {   // a column of (I + L)^-1 a lane, top down
        const int j = tid / STEP, c = tid % STEP;
        float column[STEP];
#pragma unroll
        for (int r = 0; r < STEP; ++r) {
            float v = r == c ? 1.0f : 0.0f;
#pragma unroll
            for (int i = 0; i < r; ++i) v = fmaf(-sm.lower[j][r * STEP + i], column[i], v);
            column[r] = v;
            sm.control[j].solve[fragment_index(r, c)] = v * sm.beta[j][c];
        }
    }
    __syncthreads();
    const int steps = (T + STEP - 1) / STEP;
    constexpr int WORDS = (int) (sizeof(Control) / 16);
    for (int e = tid; e < PER_KEY * WORDS; e += 256)
        reinterpret_cast<uint4*>(control_out + (int64_t) (head + e / WORDS * HK) * steps + step)[e % WORDS] =
            reinterpret_cast<const uint4*>(&sm.control[e / WORDS])[e % WORDS];
#pragma unroll
    for (int e = tid; e < (int) (sizeof(Keys) / 16); e += 256)
        reinterpret_cast<uint4*>(keys_out + (int64_t) head * steps + step)[e] =
            reinterpret_cast<const uint4*>(&sm.keys)[e];
}

/// The values' inputs of a step lie [token][column], so that a warp's reads of 8 rows by 8 columns spread over the
/// banks.
template <int COLS> __device__ __forceinline__ int value_index(int row, int col) {
    return row * COLS + (col ^ (row % 4 * 8));
}

template <int COLS> struct alignas(256) Stage {
    Keys keys;
    Control control;
    float value[STEP * COLS];
};
template <int COLS> struct ScanShared {
    Stage<COLS> stage[STAGES];
    uint64_t full[STAGES], empty[STAGES];
};

/// The power of two that takes the largest |value| of a warp just below 2^15 (FP16's range), and its inverse.
struct Scale {
    float up, down;
};
__device__ __forceinline__ Scale get_scale(float largest) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, o));
    const int exponent = min(max((int) (__float_as_uint(largest) >> 23), 64), 220);
    return {__uint_as_float((unsigned) (2 * 127 + 14 - exponent) << 23),
            __uint_as_float((unsigned) (exponent - 14) << 23)};
}

/// sum += m x, both 16 rows: `m` by fragment_index, x [16 x 8] in an accumulator's layout.
__device__ __forceinline__ void add_product(float (&sum)[4], const float* m, const float (&x)[4], int lane) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        // x's 8 x 8 half transposed in FP32: its low and high 16 bits travel on their own
        const unsigned a = __float_as_uint(x[2 * half]), b = __float_as_uint(x[2 * half + 1]);
        const unsigned low = transpose_8x8(__byte_perm(a, b, 0x5410)), high = transpose_8x8(__byte_perm(a, b, 0x7632));
        multiply_tf32(sum, *reinterpret_cast<const uint4*>(m + (32 * half + lane) * 4),
                      __uint_as_float(__byte_perm(low, high, 0x5410)), __uint_as_float(__byte_perm(low, high, 0x7632)));
    }
}

/// The last warp of a scan block copies the steps into the ring.
template <class Shape, int COLS>
__device__ __forceinline__ void produce_steps(ScanShared<COLS>& sm, const float* __restrict__ qkv,
                                              const Keys* __restrict__ keys, const Control* __restrict__ control, int head,
                                              int first, int T, int lane) {
    constexpr int HK = Sizes<Shape>::HK, C = Sizes<Shape>::C;
    const int steps = (T + STEP - 1) / STEP;
    const auto copy_struct = [&]<class Struct>(Struct* to, const Struct* from) {
#pragma unroll
        for (int i = lane; i < (int) (sizeof(Struct) / 16); i += 32)
            copy_ahead(reinterpret_cast<uint4*>(to) + i, reinterpret_cast<const uint4*>(from) + i, 16);
    };
    for (int step = 0; step < steps; ++step) {
        const int slot = step % STAGES;
        if (step >= STAGES) wait_barrier(&sm.empty[slot], (step / STAGES - 1) & 1);
        Stage<COLS>& stage = sm.stage[slot];
        copy_struct(&stage.keys, keys + (int64_t) (head % HK) * steps + step);
        copy_struct(&stage.control, control + (int64_t) head * steps + step);
#pragma unroll
        for (int i = lane; i < STEP * COLS / 4; i += 32) {
            const int row = i / (COLS / 4), col = i % (COLS / 4) * 4, t = step * STEP + row;
            copy_ahead(stage.value + value_index<COLS>(row, col),
                       qkv + (int64_t) (t < T ? t : 0) * C + 2 * HK * S + head * S + first + col, t < T ? 16 : 0);
        }
        arrive_after_copies(&sm.full[slot]);
    }
}

/// Warp `warp` of a scan block owns 8 value columns of the state, all 128 rows of them in its mma accumulators (lane
/// (g, i): rows g and g + 8 of each 16, columns 2 i and 2 i + 1). It waits for no other warp.
template <class Shape, int COLS>
__device__ __forceinline__ void scan_steps(ScanShared<COLS>& sm, float* __restrict__ state, const float* __restrict__ history,
                                           const float* __restrict__ conv_w, float* __restrict__ y, int head, int first,
                                           int T, int warp, int lane) {
    constexpr int HK = Sizes<Shape>::HK, HV = Sizes<Shape>::HV, TILES = S / 16;
    const int g = lane / 4, i = lane % 4, steps = (T + STEP - 1) / STEP;
    const int col = warp * 8 + i * 2, channel = 2 * HK * S + head * S + first + col;
    float2* const own = reinterpret_cast<float2*>(state + head * S + first + col);
    constexpr int ROW = HV * S / 2;   // float2s a row of the state
    float s[TILES][4];
#pragma unroll
    for (int m = 0; m < TILES; ++m) {
        const float2 a = own[(m * 16 + g) * ROW], b = own[(m * 16 + g + 8) * ROW];
        s[m][0] = a.x; s[m][1] = a.y; s[m][2] = b.x; s[m][3] = b.y;
    }
    float w[2][4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        w[0][k] = conv_w[channel * 4 + k];
        w[1][k] = conv_w[(channel + 1) * 4 + k];
    }
    // the convolution's inputs before a step are the last step's rows 13 to 15, which lanes g = 5 to 7 keep
    const float* const old = history + channel * 3 + g - 5;
    float2 last = g >= 5 ? make_float2(old[0], old[3]) : make_float2(0.0f, 0.0f);
    const float root = rsqrtf((float) S);
    for (int step = 0; step < steps; ++step) {
        const int slot = step % STAGES;
        float2 x[8];
#pragma unroll
        for (int k = 0; k < 3; ++k) {   // (row g - 3 + k where it lies before the step)
            const int from = min(g + k + 5, 7) * 4 + i;
            x[k] = make_float2(__shfl_sync(0xffffffffu, last.x, from), __shfl_sync(0xffffffffu, last.y, from));
        }
        wait_barrier(&sm.full[slot], (step / STAGES) & 1);
        const Stage<COLS>& stage = sm.stage[slot];
        const Control& c = stage.control;
        float largest = 0.0f;
#pragma unroll
        for (int m = 0; m < TILES; ++m)
#pragma unroll
            for (int k = 0; k < 4; ++k) largest = fmaxf(largest, fabsf(s[m][k]));
        const Scale of_state = get_scale(largest);
        float from_k[4] = {}, out[4] = {};   // K S and Q S
#pragma unroll
        for (int m = 0; m < TILES; ++m) {
            unsigned k[4], q[4];
            const int at = vector_index((lane & 7) + ((lane >> 3) & 1) * 8, m * 16 + (lane >> 4) * 8);
            load_x4(k, stage.keys.k + at);
            load_x4(q, stage.keys.q + at);
            const unsigned b0 = transpose_8x8(pack_halves(s[m][0] * of_state.up, s[m][1] * of_state.up));
            const unsigned b1 = transpose_8x8(pack_halves(s[m][2] * of_state.up, s[m][3] * of_state.up));
            multiply_halves(from_k, k, b0, b1);
            multiply_halves(out, q, b0, b1);
        }
        const auto read = [&](int row) {
            return *reinterpret_cast<const float2*>(stage.value + value_index<COLS>(row, col));
        };
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (g - 3 + k >= 0) x[k] = read(g - 3 + k);
            x[4 + k] = read(g + 5 + k);
        }
        last = x[7];
        float r[4], d[4] = {};   // V - diag(decay) K S, and Delta
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const bool live = step * STEP + g + 8 * half < T;
            const float2* v = x + 4 * half;
            const float scale = c.decay[g + 8 * half] * of_state.down;
            const float v0 = live ? convolve(v[0].x, v[1].x, v[2].x, v[3].x, w[0]) : 0.0f;
            const float v1 = live ? convolve(v[0].y, v[1].y, v[2].y, v[3].y, w[1]) : 0.0f;
            r[2 * half] = v0 - scale * from_k[2 * half];
            r[2 * half + 1] = v1 - scale * from_k[2 * half + 1];
            out[2 * half] *= scale;
            out[2 * half + 1] *= scale;
        }
        add_product(d, c.solve, r, lane);
        add_product(out, c.m, d, lane);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int t = step * STEP + g + 8 * half;
            if (t < T)
                *reinterpret_cast<float2*>(y + ((int64_t) t * HV + head) * S + first + col) =
                    make_float2(out[2 * half] * root, out[2 * half + 1] * root);
            d[2 * half] *= c.rest[g + 8 * half];
            d[2 * half + 1] *= c.rest[g + 8 * half];
        }
        const Scale of_delta = get_scale(fmaxf(fmaxf(fabsf(d[0]), fabsf(d[1])), fmaxf(fabsf(d[2]), fabsf(d[3]))));
        const unsigned d0 = transpose_8x8(pack_halves(d[0] * of_delta.up, d[1] * of_delta.up));
        const unsigned d1 = transpose_8x8(pack_halves(d[2] * of_delta.up, d[3] * of_delta.up));
        const float before = c.decay[STEP - 1] * of_delta.up;
#pragma unroll
        for (int m = 0; m < TILES; ++m) {
            unsigned k[4];
            const int at = vector_index((lane & 7) + (lane >> 4) * 8, m * 16 + ((lane >> 3) & 1) * 8);
            load_x4_transposed(k, stage.keys.k + at);
#pragma unroll
            for (int e = 0; e < 4; ++e) s[m][e] *= before;
            multiply_halves(s[m], k, d0, d1);
#pragma unroll
            for (int e = 0; e < 4; ++e) s[m][e] *= of_delta.down;
        }
        __syncwarp();
        if (lane == 0) arrive(&sm.empty[slot]);
    }
#pragma unroll
    for (int m = 0; m < TILES; ++m) {
        own[(m * 16 + g) * ROW] = make_float2(s[m][0], s[m][1]);
        own[(m * 16 + g + 8) * ROW] = make_float2(s[m][2], s[m][3]);
    }
}

/// Block (value head, COLS of its columns): COLS / 8 warps that scan and one that copies.
template <class Shape, int COLS>
__global__ void __launch_bounds__(COLS * 4 + 32) scan_kernel(float* __restrict__ state, const float* __restrict__ history,
                                                            const float* __restrict__ qkv, const float* __restrict__ conv_w,
                                                            const Keys* __restrict__ keys, const Control* __restrict__ control,
                                                            float* __restrict__ y, int T) {
    extern __shared__ __align__(256) unsigned char shared[];
    ScanShared<COLS>& sm = *reinterpret_cast<ScanShared<COLS>*>(shared);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = blockIdx.x / (S / COLS), first = blockIdx.x % (S / COLS) * COLS;
    if (threadIdx.x == 0)
#pragma unroll
        for (int i = 0; i < STAGES; ++i) {
            init_barrier(&sm.full[i], 32);
            init_barrier(&sm.empty[i], COLS / 8);
        }
    __syncthreads();
    if (warp == COLS / 8) produce_steps<Shape>(sm, qkv, keys, control, head, first, T, lane);
    else scan_steps<Shape>(sm, state, history, conv_w, y, head, first, T, warp, lane);
}
#else   // (an engine built for older cards too: runs_here() keeps them off these)
template <class Shape>
__global__ void prepare_kernel(const float*, const float*, const float*, const float*, const float*, float, int, Keys*,
                               Control*) { __trap(); }
template <int COLS> struct ScanShared { uint64_t unused; };
template <class Shape, int COLS>
__global__ void scan_kernel(float*, const float*, const float*, const float*, const Keys*, const Control*, float*, int) {
    __trap();
}
#endif

/// Block a token: each warp takes a value head at a time, y = rmsnorm(y) gamma gate(z) in FP16.
constexpr int NORM_WARPS = 16;
template <class Shape, core::GdnOutGate G>
__global__ void norm_kernel(const float* __restrict__ z, const float* __restrict__ gamma, float eps,
                            const float* __restrict__ y, uint16_t* __restrict__ y16, int64_t ld16) {
    constexpr int HV = Sizes<Shape>::HV;
    const int64_t t = blockIdx.x;
    const int lane = threadIdx.x & 31;
    for (int head = threadIdx.x >> 5; head < HV; head += NORM_WARPS) {
        const int64_t at = (t * HV + head) * S;
        float v[S / 32], square = 0.0f;
#pragma unroll
        for (int k = 0; k < S / 32; ++k) {
            v[k] = y[at + lane + 32 * k];
            square += v[k] * v[k];
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) square += __shfl_xor_sync(0xffffffffu, square, o);
        const float norm = rsqrtf(square / (float) S + eps);
#pragma unroll
        for (int k = 0; k < S / 32; ++k) {
            const int col = lane + 32 * k;
            const float out = v[k] * norm * gamma[col] * strata::kernels::get_gdn_out_gate<G, true>(z[at + col]);
            y16[t * ld16 + head * S + col] = __half_as_ushort(__float2half_rn(fminf(fmaxf(out, -65504.0f), 65504.0f)));
        }
    }
}

/// The history after the chunk: the last three inputs of every channel.
template <class Shape>
__global__ void history_kernel(float* __restrict__ history, const float* __restrict__ qkv, int64_t T) {
    constexpr int C = Sizes<Shape>::C;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int64_t t = T - 3 + k;
        v[k] = t >= 0 ? qkv[t * C + c] : history[c * 3 + t + 3];
    }
#pragma unroll
    for (int k = 0; k < 3; ++k) history[c * 3 + k] = v[k];
}

void check(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "error: prefill: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}

template <class Shape, int COLS>
void launch_scan(float* state, const float* history, const float* qkv, const float* conv_w, const Keys* keys,
                 const Control* control, float* y, int T, cudaStream_t stream) {
    constexpr size_t BYTES = sizeof(ScanShared<COLS>);
    // (a setting of the function on the current device, and free: no need to remember for which it was made)
    check(cudaFuncSetAttribute(scan_kernel<Shape, COLS>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) BYTES),
          "the GDN scan's shared memory");
    scan_kernel<Shape, COLS><<<Sizes<Shape>::HV * (S / COLS), COLS * 4 + 32, BYTES, stream>>>(state, history, qkv, conv_w,
                                                                                             keys, control, y, T);
}

constexpr int64_t SMALLEST = 128;   // tokens; the separate kernels take fewer

/// Gets the bytes of the steps' packets.
template <class Shape> size_t get_packet_bytes(int64_t T) {
    return (size_t) ((T + STEP - 1) / STEP) * (Sizes<Shape>::HK * sizeof(Keys) + Sizes<Shape>::HV * sizeof(Control));
}

bool is_wanted_here() {
    static const int asked = strata::settings().tri("gdn-fused");
    return runs_here_as_measured(asked);
}

}  // namespace

size_t get_gdn_scratch_floats(int64_t T) {
    return core::with_kernel_shape([&]<class Shape>() {
        const size_t convolved = (size_t) (T * Sizes<Shape>::C);
        if (T < SMALLEST || !is_wanted_here())
            return convolved;
        const size_t few_convolved = (size_t) (SMALLEST * Sizes<Shape>::C);
        return std::min(convolved, std::max(get_packet_bytes<Shape>(T) / sizeof(float), few_convolved));
    });
}

bool gdn_conv_recurrence_fused(float* history, const float* qkv, const float* conv_w, float* hbuf, float* state,
                               const float* gate, const float* beta, const float* z, const float* gamma, float eps,
                               float l2eps, core::GdnOutGate out_gate, float* y, uint16_t* y16, int64_t T, void* stream,
                               int64_t ld16) {
    return core::with_kernel_shape([&]<class Shape>() {
        constexpr int HK = Sizes<Shape>::HK, HV = Sizes<Shape>::HV, C = Sizes<Shape>::C;
        const int64_t steps = (T + STEP - 1) / STEP;
        // the steps' packets take the place of the convolved rows, which are never written out
        if (T < SMALLEST || (uintptr_t) hbuf % 16 != 0 || (uintptr_t) qkv % 16 != 0 || !is_wanted_here())
            return false;
        Keys* const keys = reinterpret_cast<Keys*>(hbuf);
        Control* const control = reinterpret_cast<Control*>(keys + HK * steps);
        const cudaStream_t s = (cudaStream_t) stream;
        prepare_kernel<Shape><<<(unsigned) (HK * steps), 256, 0, s>>>(history, qkv, conv_w, gate, beta, l2eps, (int) T, keys,
                                                                      control);
        // (32 columns a block took the RTX 3080 121 ms for 30 layers of 12,950 tokens, 64 columns 91 ms)
        launch_scan<Shape, 64>(state, history, qkv, conv_w, keys, control, y, (int) T, s);
        history_kernel<Shape><<<(C + 127) / 128, 128, 0, s>>>(history, qkv, T);
        core::with_gdn_out_gate(out_gate, [&]<core::GdnOutGate G>() {
            norm_kernel<Shape, G><<<(unsigned) T, NORM_WARPS * 32, 0, s>>>(z, gamma, eps, y, y16, ld16 > 0 ? ld16 : HV * S);
        });
        check(cudaGetLastError(), "the fused GDN");
        return true;
    });
}

}  // namespace strata::prefill
#endif
