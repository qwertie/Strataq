// src/common/kernels/cuda/whole_row_experts.cu - see include/strata/common/kernels/whole_row_experts.hpp.
//
// The other grouped kernels (native_gu_kernel, native_down_kernel) read a weight, multiply it and read the next: a warp
// waits for one block of a row at a time, and the card's memory is half idle.  Here a block of threads asks for all
// its rows at once (cp.async, 16 bytes a thread), so the memory always has enough to do; then a warp multiplies
// several rows by several entries' activations, reading each weight and each activation once.
//
// The outputs are the same bits: each lane does the same products of a row in the same order, and s26ts::tsum adds the
// lanes as warp_sum does.
//
// After Basalt-Ampere's mxfp4_expert_staged.cuh (MIT), which does this for MXFP4 experts; the Q6_K and Q8_0 rows and
// the shared sums are Strataq's.
#include "strata/common/kernels/whole_row_experts.hpp"

#include "strata/common/kernels/dp4a.hpp"
#include "strata/common/kernels/launch_check.hpp"
#include "strata/common/kernels/mma_card.hpp"
#include "strata/common/kernels/q8_1_finite.hpp"
#include "strata/common/kernels/relu_square.cuh"
#include "strata/common/kernels/s26_tsum.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace strata::kernels {

#if defined(__CUDACC__) && !defined(__HIPCC__)
namespace {

constexpr int kThreads = 256, kWarps = kThreads / 32;
constexpr int kQ81Bytes = sizeof(Q81Image);

/// The word at `p`, which is 2 bytes past a multiple of 4 if `is_odd`.
__device__ __forceinline__ uint32_t load_word(const uint8_t* p, bool is_odd) {
    if (!is_odd)
        return *(const uint32_t*) p;
    return __funnelshift_r(*(const uint32_t*) (p - 2), *(const uint32_t*) (p + 2), 16);
}
__device__ __forceinline__ float load_half(const uint8_t* p) { return __half2float(*(const __half*) p); }
__device__ __forceinline__ float load_q8_scale(const uint8_t* block) { return __low2float(*(const half2*) block); }

/// What a lane reads for one product of a row in format TY: W from the row, X from the activation.  A row has
/// kRowLanes lanes; `lane` is below that, and pass p of a row is its products p * kRowLanes + lane.  `apply` is
/// Fmt<TY>::dot's arithmetic on them.
template<int TY> struct Row;

template<> struct Row<14> {   // Q6_K: 256 values in 210 bytes, a pass each
    static constexpr int kRowLanes = 32, kPassValues = 256, kPassBytes = 210;
    struct W { int v[2]; int scale[2]; float d; };
    struct X { int v[2]; float d[2]; };
    __device__ static W load(const uint8_t* row, int pass, int lane) {
        const uint8_t* const b = row + pass * kPassBytes;
        const bool is_odd = pass & 1;
        const uint32_t low = load_word(b + 4 * lane, is_odd);
        const uint8_t* const high_at = b + 128 + 4 * (8 * (lane >> 4) + (lane & 7));
        const uint32_t high = load_word(high_at, is_odd) >> (2 * ((lane >> 3) & 1));
        const int8_t* const scales = (const int8_t*) b + 192 + 8 * (lane >> 4) + ((lane & 15) >> 2);
        W w;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t vi = ((low >> (4 * i)) & 0x0F0F0F0Fu) | (((high >> (4 * i)) << 4) & 0x30303030u);
            // (each byte minus 32, with its top bit set during the subtraction so that no byte borrows)
            w.v[i] = (int) (((vi | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            w.scale[i] = scales[4 * i];
        }
        w.d = load_half(b + 208);
        return w;
    }
    __device__ static X load_x(const uint8_t* x, int pass, int lane) {
        const uint8_t* const b = x + (8 * pass + 4 * (lane >> 4) + ((lane >> 3) & 1)) * kQ81Bytes;
        X r;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            r.v[i] = *(const int*) (b + 2 * i * kQ81Bytes + 4 + 4 * (lane & 7));
            r.d[i] = load_q8_scale(b + 2 * i * kQ81Bytes);
        }
        return r;
    }
    __device__ static float apply(const W& w, const X& x) {
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i)
            sumf += x.d[i] * (STRATA_DP4A(w.v[i], x.v[i], 0) * w.scale[i]);
        return w.d * sumf;
    }
};

template<> struct Row<8> {   // Q8_0: 32 values in 34 bytes, 8 blocks a pass
    static constexpr int kRowLanes = 32, kPassValues = 256, kPassBytes = 8 * 34;
    struct W { int v[2]; float d; };
    struct X { int v[2]; float d; };
    __device__ static W load(const uint8_t* row, int pass, int lane) {
        const uint8_t* const b = row + pass * kPassBytes + (lane >> 2) * 34;
        const bool is_split = !((lane >> 2) & 1);   // the words of an even block start 2 bytes past a multiple of 4
        const uint32_t* const p = (const uint32_t*) (b + (is_split ? 0 : 2) + 8 * (lane & 3));
        const uint32_t a = p[0], c = p[1], e = is_split ? p[2] : 0u;
        const uint32_t shift = is_split ? 16 : 0;
        W w;
        w.v[0] = (int) __funnelshift_r(a, c, shift);
        w.v[1] = (int) __funnelshift_r(c, e, shift);
        w.d = load_half(b);
        return w;
    }
    __device__ static X load_x(const uint8_t* x, int pass, int lane) {
        const uint8_t* const b = x + (8 * pass + (lane >> 2)) * kQ81Bytes;
        const int* const p = (const int*) (b + 4 + 8 * (lane & 3));
        return {{p[0], p[1]}, load_q8_scale(b)};
    }
    __device__ static float apply(const W& w, const X& x) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i)
            sumi = STRATA_DP4A(w.v[i], x.v[i], sumi);
        return w.d * x.d * ((float) sumi);
    }
};

/// The values of four 4-bit MXFP4 codes, doubled, as bytes (kvalues_mxfp4).
__device__ __forceinline__ uint32_t decode_four_mxfp4(uint32_t codes) {
    const uint32_t positive = __byte_perm(0x03020100u, 0x0C080604u, codes & 0x7777u);
    const uint32_t negative = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, codes & 0x7777u);
    return __byte_perm(positive, negative, 0x3210u | ((codes & 0x8888u) >> 1));
}

/// MXFP4: 32 values in 17 bytes, two lanes a block.  With 16 lanes a row, a warp takes two rows side by side.
template<int ROW_LANES> struct RowMxfp4 {
    static constexpr int kRowLanes = ROW_LANES, kPassValues = 16 * ROW_LANES, kPassBytes = ROW_LANES / 2 * 17;
    struct W { int v[4]; float d; };
    struct X { int v[4]; float d; };
    __device__ static W load(const uint8_t* row, int pass, int lane) {
        const uint8_t* const b = row + pass * kPassBytes + (lane >> 1) * 17;
        const uint8_t* const codes = b + 1 + 8 * (lane & 1);
        const uint32_t past = (uint32_t) (uintptr_t) codes & 3u;
        const uint32_t* const p = (const uint32_t*) (codes - past);
        const uint32_t a = p[0], c = p[1], e = past ? p[2] : 0u;
        W w;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t word = i == 0 ? __funnelshift_r(a, c, 8 * past) : __funnelshift_r(c, e, 8 * past);
            // (its bytes' low codes are 4 successive values, the high ones those 16 further on)
            const uint32_t first = decode_four_mxfp4(word), second = decode_four_mxfp4(word >> 16);
            w.v[2 * i] = (int) __byte_perm(first, second, 0x6420);
            w.v[2 * i + 1] = (int) __byte_perm(first, second, 0x7531);
        }
        // half of e8m0_to_f32(e8), as the values are doubled (255 is NaN: in no valid file)
        const uint32_t e8 = b[0];
        w.d = __uint_as_float(e8 < 2 ? 0x00200000u << e8 : (e8 - 1) << 23);
        return w;
    }
    __device__ static X load_x(const uint8_t* x, int pass, int lane) {
        const uint8_t* const b = x + (kPassValues / 32 * pass + (lane >> 1)) * kQ81Bytes;
        const int* const p = (const int*) (b + 4 + 8 * (lane & 1));
        return {{p[0], p[4], p[1], p[5]}, load_q8_scale(b)};
    }
    __device__ static float apply(const W& w, const X& x) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            sumi = STRATA_DP4A(w.v[i], x.v[i], sumi);
        const float d = w.d * x.d;
        return d * sumi;
    }
};
template<> struct Row<39> : RowMxfp4<32> {};
using HalfRowMxfp4 = RowMxfp4<16>;

/// Starts copying `bytes` (a multiple of 16) to shared memory, spread over `n` threads, of which this is `thread`.
/// `SHARED`: other blocks of the same SM read them too, so they go through its L1 cache.
template<bool SHARED = false>
__device__ __forceinline__ void start_copy(uint8_t* to, const uint8_t* from, int bytes, int thread, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    for (int at = 16 * thread; at < bytes; at += 16 * n) {
        const unsigned to_at = (unsigned) __cvta_generic_to_shared(to + at);
        if constexpr (SHARED)
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(to_at), "l"(from + at));
        else
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(to_at), "l"(from + at));
    }
#endif
}
/// Waits until every thread's copies are there.
__device__ __forceinline__ void finish_copies() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
    __syncthreads();
}

/// Multiplies ROWS rows in shared memory by the NC activations at x (x_bytes each): `store(c, r, value)` runs in one
/// lane for every activation c and row r.  `lane` is below F::kRowLanes.
///
/// With 32 lanes a row the sums are row_dot's.  With 16, a row is three passes: row_dot has the first and the third in
/// its lower 16 lanes and the second in the upper ones, which warp_sum adds first.
template<typename F, int PASSES, int ROWS, int NC, typename Store>
__device__ __forceinline__ void multiply_rows(const uint8_t* rows, int row_bytes, const uint8_t* x, int x_bytes,
                                              int lane, const Store& store) {
    constexpr int P = s26ts::pow2_ceil(ROWS * NC), kLanes = F::kRowLanes;
    constexpr bool kIsHalf = kLanes == 16;
    static_assert(P <= kLanes && (!kIsHalf || PASSES == 3));
    float sum[P];
#pragma unroll
    for (int i = 0; i < P; ++i)
        sum[i] = 0.0f;
#pragma unroll
    for (int i = 0; i < PASSES; ++i) {
        const int pass = kIsHalf && i > 0 ? 3 - i : i;
        typename F::W w[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
            w[r] = F::load(rows + r * row_bytes, pass, lane);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const typename F::X v = F::load_x(x + c * x_bytes, pass, lane);
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                float& s = sum[c * ROWS + r];
                if (kIsHalf && i == 2)
                    s = __fadd_rn(s, F::apply(w[r], v));
                else
                    s += F::apply(w[r], v);
            }
        }
    }
    const float total = s26ts::tsum<P, kLanes / 2>(sum, lane);
    const int mine = s26ts::tsum_token<P>(lane * (32 / kLanes));
    if ((lane & (kLanes / P - 1)) == 0 && mine < ROWS * NC)
        store(mine / ROWS, mine % ROWS, total);
}

/// Runs multiply_rows for n <= MOST activations (3 or 4).
template<typename F, int PASSES, int ROWS, int MOST = 4, typename Store>
__device__ __forceinline__ void multiply_rows_n(const uint8_t* rows, int row_bytes, const uint8_t* x, int x_bytes,
                                                int n, int lane, const Store& store) {
    if (n == 1) multiply_rows<F, PASSES, ROWS, 1>(rows, row_bytes, x, x_bytes, lane, store);
    else if (n == 2) multiply_rows<F, PASSES, ROWS, 2>(rows, row_bytes, x, x_bytes, lane, store);
    else if (n == 3 || MOST == 3) multiply_rows<F, PASSES, ROWS, 3>(rows, row_bytes, x, x_bytes, lane, store);
    else multiply_rows<F, PASSES, ROWS, 4>(rows, row_bytes, x, x_bytes, lane, store);
}

constexpr int kEntries = 4;   // of a group, whose activations are in shared memory at once

/// Starts copying the activations of n <= kEntries entries, WIDTH values each, for the block of threads.
template<int WIDTH>
__device__ __forceinline__ void start_copy_of_activations(uint8_t* x, const Q81Image* xq, const int32_t* tokens, int n,
                                                          int tid) {
    constexpr int kEach = kThreads / kEntries, kBytes = WIDTH / 32 * kQ81Bytes;
    const int slot = tid / kEach;
    if (slot < n)
        start_copy<true>(x + slot * kBytes, (const uint8_t*) (xq + (size_t) tokens[slot] * (WIDTH / 32)), kBytes,
                         tid % kEach, kEach);
}

/// The gate and up rows of experts with n_embd = WIDTH: a warp takes ROWS rows.  Rows y, y + gridDim.y, ... of the
/// groups, as native_gu_kernel.
template<int TY, int WIDTH, int ROWS>
__global__ void __launch_bounds__(kThreads) gate_up_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                           const int32_t* __restrict__ grp_start,
                                                           const int32_t* __restrict__ n_groups,
                                                           const int32_t* __restrict__ ent_tok,
                                                           const Q81Image* __restrict__ xq, int n_ff,
                                                           float* __restrict__ gate, float* __restrict__ up) {
    using F = Row<TY>;
    constexpr int kPasses = WIDTH / F::kPassValues, kRowBytes = kPasses * F::kPassBytes;
    constexpr int kBlockRows = kWarps * ROWS, kXBytes = WIDTH / 32 * kQ81Bytes;
    static_assert(kBlockRows * kRowBytes % 16 == 0 && kXBytes % 16 == 0, "copied 16 bytes at a time");
    __shared__ alignas(16) uint8_t weights[kBlockRows * kRowBytes];
    __shared__ alignas(16) uint8_t x[kEntries * kXBytes];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, ng = *n_groups;
    const int row = blockIdx.x * kBlockRows;   // of the gate's n_ff rows, then the up matrix's
    float* const to = (row < n_ff ? gate : up) + row % n_ff + warp * ROWS;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const int from = grp_start[g], end = grp_start[g + 1];
        if (from == end)
            continue;
        start_copy(weights, (const uint8_t*) grp_ptr[g] + (size_t) row * kRowBytes, sizeof(weights), tid, kThreads);
        for (int e = from; e < end; e += kEntries) {
            const int n = min(kEntries, end - e);
            start_copy_of_activations<WIDTH>(x, xq, ent_tok + e, n, tid);
            finish_copies();
            multiply_rows_n<F, kPasses, ROWS>(weights + warp * ROWS * kRowBytes, kRowBytes, x, kXBytes, n, lane,
                                              [&](int c, int r, float v) { to[(size_t) (e + c) * n_ff + r] = v; });
            __syncthreads();
        }
    }
}

/// The up rows (MXFP4, n_embd 768) of experts without a gate, get_relu_square of the products and its q8_1 blocks: a
/// block of threads takes the 32 rows of a q8_1 block, half a warp two of them.
__global__ void __launch_bounds__(kThreads, 4) up_relu_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                           const int32_t* __restrict__ grp_start,
                                                           const int32_t* __restrict__ n_groups,
                                                           const int32_t* __restrict__ ent_tok,
                                                           const Q81Image* __restrict__ xq, int n_ff, float limit,
                                                           Q81Image* __restrict__ hq) {
    using F = HalfRowMxfp4;
    constexpr int kWidth = 768, kPasses = kWidth / F::kPassValues, kRowBytes = kPasses * F::kPassBytes, kRows = 2;
    constexpr int kXBytes = kWidth / 32 * kQ81Bytes;
    static_assert(32 * kRowBytes % 16 == 0 && kXBytes % 16 == 0, "copied 16 bytes at a time");
    __shared__ alignas(16) uint8_t weights[32 * kRowBytes];
    __shared__ alignas(16) uint8_t x[kEntries * kXBytes];
    __shared__ float products[kEntries][32];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, ng = *n_groups, first = (tid >> 4) * kRows;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const int from = grp_start[g], end = grp_start[g + 1];
        if (from == end)
            continue;
        start_copy(weights, (const uint8_t*) grp_ptr[g] + (size_t) blockIdx.x * sizeof(weights),
                   sizeof(weights), tid, kThreads);
        for (int e = from; e < end; e += kEntries) {
            const int n = min(kEntries, end - e);
            start_copy_of_activations<kWidth>(x, xq, ent_tok + e, n, tid);
            finish_copies();
            multiply_rows_n<F, kPasses, kRows>(weights + first * kRowBytes, kRowBytes, x, kXBytes, n, lane & 15,
                                               [&](int c, int r, float v) { products[c][first + r] = v; });
            __syncthreads();
            if (warp < n)
                q8_1_image_store(hq, (size_t) (e + warp) * n_ff + blockIdx.x * 32 + lane,
                                 get_relu_square(products[warp][lane], limit));
            __syncthreads();
        }
    }
}

/// The down rows of experts with n_ff = INNER, whose activations are the q8_1 blocks at hq: a warp takes ROWS rows.
/// (The least blocks per SM, 3 for Q6_K here and 4 for up_relu_kernel, are what an RTX 3080 ran fastest with:
/// grouped_expert_bench.)
template<int TY, int INNER, int ROWS, int ENTRIES>
__global__ void __launch_bounds__(kThreads, TY == 14 ? 3 : 1) down_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ ent_dst,
    const Q81Image* __restrict__ hq,
    size_t down_off, int n_embd, float* __restrict__ out) {
    using F = Row<TY>;
    constexpr int kPasses = INNER / F::kPassValues, kRowBytes = kPasses * F::kPassBytes;
    constexpr int kBlockRows = kWarps * ROWS, kXBytes = INNER / 32 * kQ81Bytes;
    static_assert(kBlockRows * kRowBytes % 16 == 0 && kXBytes % 16 == 0, "copied 16 bytes at a time");
    __shared__ alignas(16) uint8_t weights[kBlockRows * kRowBytes];
    __shared__ alignas(16) uint8_t x[ENTRIES * kXBytes];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, ng = *n_groups;
    const int row = blockIdx.x * kBlockRows;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const int from = grp_start[g], end = grp_start[g + 1];
        if (from == end)
            continue;
        start_copy(weights, (const uint8_t*) grp_ptr[g] + down_off + (size_t) row * kRowBytes, sizeof(weights),
                   tid, kThreads);
        for (int e = from; e < end; e += ENTRIES) {
            const int n = min(ENTRIES, end - e);
            start_copy<true>(x, (const uint8_t*) (hq + (size_t) e * (INNER / 32)), n * kXBytes, tid, kThreads);
            finish_copies();
            const auto store = [&](int c, int r, float v) {
                out[(size_t) ent_dst[e + c] * n_embd + row + warp * ROWS + r] = v;
            };
            multiply_rows_n<F, kPasses, ROWS, ENTRIES>(weights + warp * ROWS * kRowBytes, kRowBytes, x, kXBytes, n,
                                                       lane, store);
            __syncthreads();
        }
    }
}

template<int TY>
void launch_gate_up(const NativeExpertLayout& L, const WholeRowExpertCall& c) {
    constexpr int kRows = 2;
    const dim3 grid((unsigned) (2 * L.n_ff / (kWarps * kRows)), (unsigned) c.side_by_side);
    gate_up_kernel<TY, 2048, kRows><<<grid, kThreads, 0, (cudaStream_t) c.stream>>>(
        c.grp_ptr, c.grp_start, c.n_groups, c.ent_tok, (const Q81Image*) c.x_q8_1, (int) L.n_ff, c.gate, c.up);
}

template<int TY, int INNER, int ROWS, int ENTRIES = kEntries>
void launch_down(const NativeExpertLayout& L, const WholeRowExpertCall& c) {
    const dim3 grid((unsigned) (L.n_embd / (kWarps * ROWS)), (unsigned) c.side_by_side);
    down_kernel<TY, INNER, ROWS, ENTRIES><<<grid, kThreads, 0, (cudaStream_t) c.stream>>>(
        c.grp_ptr, c.grp_start, c.n_groups, c.ent_dst, (const Q81Image*) c.h_q8_1, L.down_off,
        (int) L.n_embd, c.out);
}

void launch_up_relu(const NativeExpertLayout& L, const WholeRowExpertCall& c) {
    const dim3 grid((unsigned) (L.n_ff / 32), (unsigned) c.side_by_side);
    up_relu_kernel<<<grid, kThreads, 0, (cudaStream_t) c.stream>>>(
        c.grp_ptr, c.grp_start, c.n_groups, c.ent_tok, (const Q81Image*) c.x_q8_1, (int) L.n_ff, L.relu_limit,
        (Q81Image*) c.h_q8_1);
}

/// Whether the current GPU runs code for Ampere, which has cp.async.
bool has_ampere_code() { return get_mma_card().cc >= 80; }

bool is_layout_known(const NativeExpertLayout& L) {
    const auto is_wide = [](int type) { return type == 8 || type == 14; };
    if (L.tail_off != 0 || L.had_block != 0)
        return false;
    if (L.relu_limit > 0.0f)
        return L.gu_type == 39 && L.d_type == 39 && L.n_embd == 768 && L.n_ff == 4096;
    return is_wide(L.gu_type) && is_wide(L.d_type) && L.n_embd == 2048 && L.n_ff == 512;
}

}  // namespace

bool has_whole_row_experts(const NativeExpertLayout& L) { return is_layout_known(L) && has_ampere_code(); }

void run_whole_row_experts_up(const NativeExpertLayout& L, const WholeRowExpertCall& c) {
    if (L.relu_limit > 0.0f)
        launch_up_relu(L, c);
    else if (L.gu_type == 14)
        launch_gate_up<14>(L, c);
    else
        launch_gate_up<8>(L, c);
    check_launch("run_whole_row_experts_up");
}

void run_whole_row_experts_down(const NativeExpertLayout& L, const WholeRowExpertCall& c) {
    if (L.relu_limit > 0.0f)
        launch_down<39, 4096, 1, 3>(L, c);
    else if (L.d_type == 14)
        launch_down<14, 512, 8>(L, c);
    else
        launch_down<8, 512, 8>(L, c);
    check_launch("run_whole_row_experts_down");
}

#else

bool has_whole_row_experts(const NativeExpertLayout&) { return false; }
void run_whole_row_experts_up(const NativeExpertLayout&, const WholeRowExpertCall&) {}
void run_whole_row_experts_down(const NativeExpertLayout&, const WholeRowExpertCall&) {}

#endif

}  // namespace strata::kernels
