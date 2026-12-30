// src/models/qwen38/kernels/cuda/gr_q8_mma.cuh - the planar Q8_0 hyper-connection read (gr_down_q8_planar_kernel,
// gr_up_q8_planar_q32_kernel) on int8 tensor cores, bit for bit.  Part of fused_gr.cu, inside its anonymous namespace.
//
// The planar kernels quantize a 512-column chunk of every token once for each 32 rows of `down`, and every block of
// `up` adds up all tokens' partial sums again: at 8 tokens that work, not reading the weights, takes the time (RTX
// 3080: 21 + 21 us for 4.5 MB).  Here `down` takes 64 rows a block (half of the quantizing), a small kernel of its own
// adds the partial sums up once and quantizes `lo`, and mma.sync takes 16 rows x 8 columns at a time.
//
// Why the bits are the same: the planar kernels' floats are sums over 16-value integer dots, scaled one by one.  The
// dots are exact however they are computed, and each float sum below adds the same terms in the same tree.  Where the
// planar kernel's butterfly adds rounded products, __fmul_rn keeps the compiler from fusing them into the sum.
#pragma once

#if !defined(__HIPCC__)

int g_gr_q8_mma = -1;   // fused_gr_set_q8_mma

/// Whether a read of T tokens takes the tensor cores on the current device.  Without the setting q8-mma: on compute
/// capability 8.x, from the T on where it was faster (4 on an RTX 3080, which has 68 SMs; 6 on an RTX 3060, with 28).
bool is_gr_q8_mma_wanted(int T) {
    static const int setting = strata::settings().tri("q8-mma");
    const int mode = g_gr_q8_mma >= 0 ? g_gr_q8_mma : setting;
    const MmaCard card = get_mma_card();
    if (mode == 0 || card.cc == 0) return false;
    return mode > 0 || (card.cc < 90 && T >= (card.sms >= 48 ? 4 : 6));
}

template <class Shape> struct Q8MmaSizes : Q8PlanarSizes<Shape> {
    using P = Q8PlanarSizes<Shape>;
    static constexpr int kRows = 64;                      // rows of `down` a block takes
    static constexpr int kRowGroups = P::LR / kRows;      // and one more block a chunk for the inject rows
    static constexpr int kPad = 16;                       // bytes after a row in shared memory: no bank conflicts
    static constexpr int kLoBlocks = P::LR / 32;
    static constexpr bool kSupported = P::kSupported && P::HC * Q32_COLS == WARPS * 16;
};

/// `down`: block (row group, chunk) computes 64 rows' partial dots over 512 columns for every token.  The last row
/// group is the inject rows, computed by the planar kernel's block.
template <class Shape, int T, class Sz = Q8MmaSizes<Shape>>
__global__ void __launch_bounds__(THREADS) gr_down_q8_mma_kernel(GrMulti m, float* __restrict__ part,
                                                                 float* __restrict__ ssg) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int D = Sz::D, LR = Sz::LR, PR = Sz::PR, KC = Sz::P_KC, NKC = Sz::P_NKC, ROWS = Sz::kRows;
    constexpr int kBlocks = KC / 32, kMaxT = kFusedGrMaxT;
    __shared__ __align__(16) union {
        uint8_t w[ROWS][KC + Sz::kPad];
        float half_sums[4][2][2][16 * kMaxT];   // [row tile][block parity][half][row * kMaxT + token]
        GrDownPlanarSmem<Shape, T> inject;
    } sm;
    __shared__ __align__(16) uint16_t dw[ROWS][kBlocks + 8];
    __shared__ __align__(16) int8_t xq[kMaxT][KC + Sz::kPad];
    __shared__ float xd[kMaxT][kBlocks + 1];
    __shared__ float red[WARPS][T];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int kc = blockIdx.y, row0 = blockIdx.x * ROWS;
    if (blockIdx.x == Sz::kRowGroups) {
        if (m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr)
            gr_down_q8_planar_block<Shape, T>(m, Sz::P_RG, kc, sm.inject, part, ssg);
        return;
    }
    const uint8_t* codes = m.a[0].q8_down;
    const uint8_t* scales = codes + (size_t) LR * D;
    for (int i = tid; i < ROWS * KC / 16; i += THREADS) {
        const int r = i / (KC / 16), at = i % (KC / 16) * 16;
        cp_async16(&sm.w[r][at], codes + (size_t) (row0 + r) * D + (size_t) kc * KC + at);
    }
    for (int i = tid; i < ROWS * kBlocks / 8; i += THREADS) {
        const int r = i / (kBlocks / 8), at = i % (kBlocks / 8) * 8;
        cp_async16(&dw[r][at], scales + (((size_t) (row0 + r) * D + (size_t) kc * KC) / 32 + at) * 2);
    }
    float v[T][2], ssp[T];
    gr_read_chunk<Shape>(m, kc, v, ssp);
    gr_quantize_chunk(v, xq, xd);
    if (blockIdx.x == 0) gr_store_chunk_squares<Shape>(kc, ssp, red, ssg);
    cp_async_commit();
    cp_async_wait0();
    __syncthreads();

    // The planar kernel's butterfly adds the 16 blocks' two halves h over the lanes 2 b + h: bits 3, 2, 1, 0 of b, then
    // h.  A warp takes the blocks of one parity (bit 0) in the order that adds them up as they come.
    const int tile = warp >> 1, parity = warp & 1;
    float sum[2][4];
#pragma unroll
    for (int b1 = 0; b1 < 2; ++b1) {
        float sum1[2][4];
#pragma unroll
        for (int b2 = 0; b2 < 2; ++b2) {
            float pair[2][2][4];
#pragma unroll
            for (int b3 = 0; b3 < 2; ++b3) {
                const int b = parity + 2 * b1 + 4 * b2 + 8 * b3;
                const uint8_t* rows = &sm.w[tile * 16 + g][32 * b + 4 * t];
                const float dw0 = q8_half(dw[tile * 16 + g][b]), dw1 = q8_half(dw[tile * 16 + g + 8][b]);
                const float dx0 = xd[2 * t][b], dx1 = xd[2 * t + 1][b];
                const float d[4] = {dw0 * dx0, dw0 * dx1, dw1 * dx0, dw1 * dx1};
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    int dot[4];
                    mma_k16(dot, *reinterpret_cast<const uint32_t*>(rows + 16 * h),
                               *reinterpret_cast<const uint32_t*>(rows + 16 * h + 8 * (KC + Sz::kPad)),
                               *reinterpret_cast<const uint32_t*>(&xq[g][32 * b + 16 * h + 4 * t]));
#pragma unroll
                    for (int q = 0; q < 4; ++q) pair[b3][h][q] = __fmul_rn(d[q], (float) dot[q]);
                }
            }
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float s = pair[0][h][q] + pair[1][h][q];
                    sum1[h][q] = b2 == 0 ? s : sum1[h][q] + s;
                }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int q = 0; q < 4; ++q) sum[h][q] = b1 == 0 ? sum1[h][q] : sum[h][q] + sum1[h][q];
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int q = 0; q < 4; ++q)
            sm.half_sums[tile][parity][h][(g + 8 * (q >> 1)) * kMaxT + 2 * t + (q & 1)] = sum[h][q];
    __syncthreads();
    for (int i = tid; i < ROWS * kMaxT; i += THREADS) {
        const int k = i % kMaxT, r = i / kMaxT;
        if (k >= T) continue;
        const auto& s = sm.half_sums[r / 16];
        const int at = i % (16 * kMaxT);
        part[((size_t) k * NKC + kc) * PR + row0 + r] = (s[0][0][at] + s[1][0][at]) + (s[0][1][at] + s[1][1][at]);
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

/// Between `down` and `up`: adds each token's partial sums up as every block of gr_up_q8_planar_q32_kernel does, and
/// leaves rs, inject_out and, in the workspace a.lo, lo as int8 codes [LR] with a scale per 32 [LR / 32].  A block a
/// token, a warp per 32 rows, the last one the inject rows.
template <class Shape, class Sz = Q8MmaSizes<Shape>>
__global__ void __launch_bounds__(32 * (Sz::kLoBlocks + 1)) gr_lo_q8_kernel(GrMulti m, const float* __restrict__ part,
                                                                           const float* __restrict__ ssg) {
    constexpr int N = Sz::N, HC = Sz::HC, LR = Sz::LR, PR = Sz::PR, NKC = Sz::P_NKC, CPS = Sz::P_CPS;
    const int k = blockIdx.x, r = threadIdx.x, lane = r & 31, warp = r >> 5;
    const FusedGrArgs& a = m.a[k];
    if (r >= PR) return;
    float sum = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        float ss = 0.0f, ps = 0.0f;
#pragma unroll
        for (int j = 0; j < CPS; ++j) {
            ss += ssg[k * NKC + c * CPS + j];
            ps += part[((size_t) k * NKC + c * CPS + j) * PR + r];
        }
        const float rs = rsqrtf(ss / (float) N + a.eps);
        if (r == c) a.rs[c] = rs;
        sum = fmaf(rs, ps, sum);
    }
    if (r >= LR) {
        if (a.w_inject != nullptr || a.q8_inject != nullptr) a.inject_out[r - LR] = sum;
        return;
    }
    const float x = sum / (float) HC;
    int8_t* lo_q = reinterpret_cast<int8_t*>(a.lo);
    gr_quant32_warp(x / (1.0f + __expf(-x)), lane, lo_q + 32 * warp, reinterpret_cast<float*>(lo_q + LR) + warp);
}

/// `up`: a block's 32 columns x 4 streams are 128 rows of the weights, 16 a warp.
template <class Shape, class Sz = Q8MmaSizes<Shape>>
__global__ void __launch_bounds__(THREADS) gr_up_q8_mma_kernel(GrMulti m) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int N = Sz::N, HC = Sz::HC, D = Sz::D, LR = Sz::LR, kRows = HC * Q32_COLS, kLoBlocks = Sz::kLoBlocks;
    constexpr int kMaxT = kFusedGrMaxT, kSteps = LR / 64, kStride = LR + Sz::kPad;
    __shared__ __align__(16) union {
        uint8_t w[kRows][kStride];
        float gated[kMaxT][HC][Q32_COLS];
    } sm;
    __shared__ uint16_t dw[kRows][kLoBlocks];
    __shared__ __align__(16) int8_t lo_q[kMaxT][kStride];
    __shared__ float lo_d[kMaxT][kLoBlocks];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int d0 = blockIdx.x * Q32_COLS, T = m.T;
    auto weight_row = [&](int r) { return (size_t) (r / Q32_COLS) * N + d0 + r % Q32_COLS; };
    const uint8_t* codes = m.a[0].q8_up;
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(codes + (size_t) D * LR);
    for (int i = tid; i < kRows * LR / 16; i += THREADS) {
        const int r = i / (LR / 16), at = i % (LR / 16) * 16;
        cp_async16(&sm.w[r][at], codes + weight_row(r) * LR + at);
    }
    for (int i = tid; i < T * LR / 16; i += THREADS) {
        const int k = i / (LR / 16), at = i % (LR / 16) * 16;
        cp_async16(&lo_q[k][at], reinterpret_cast<const int8_t*>(m.a[k].lo) + at);
    }
    // the residual's values of this lane's outputs, loaded beside the weights
    const int c = warp >> 1, row16 = (warp & 1) * 16 + g;   // rows (c, row16) and (c, row16 + 8)
    float rv[4], rs[4], wn[2];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int k = 2 * t + (q & 1), d = d0 + row16 + 8 * (q >> 1);
        if (k >= T) continue;
        const FusedGrArgs& a = m.a[k];
        rv[q] = a.R[c * N + d];
        rs[q] = a.rs[c];
        if (a.apply) rv[q] = fmaf(a.bo_prev[d], 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC), rv[q]);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) wn[h] = m.a[0].w_norm[c * N + d0 + row16 + 8 * h];
    for (int i = tid; i < kRows * kLoBlocks; i += THREADS) {
        const int r = i / kLoBlocks, b = i % kLoBlocks;
        dw[r][b] = __ldg(scales + weight_row(r) * kLoBlocks + b);
    }
    for (int i = tid; i < T * kLoBlocks; i += THREADS) {
        const int k = i / kLoBlocks, b = i % kLoBlocks;
        lo_d[k][b] = reinterpret_cast<const float*>(reinterpret_cast<const int8_t*>(m.a[k].lo) + LR)[b];
    }
    cp_async_commit();
    cp_async_wait0();
    __syncthreads();

    // The planar kernel gives a row to four lanes: lane p adds the 16-value groups 4 s + p in order; then the lanes are
    // added as (0 + 1) + (2 + 3).
    float acc[4][4];
#pragma unroll
    for (int p = 0; p < 4; ++p)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[p][q] = 0.0f;
#pragma unroll
    for (int b = 0; b < 2 * kSteps; ++b) {
        const uint8_t* rows = &sm.w[warp * 16 + g][32 * b + 4 * t];
        const float dw0 = q8_half(dw[warp * 16 + g][b]), dw1 = q8_half(dw[warp * 16 + g + 8][b]);
        const float dx0 = lo_d[2 * t][b], dx1 = lo_d[2 * t + 1][b];
        const float d[4] = {dw0 * dx0, dw0 * dx1, dw1 * dx0, dw1 * dx1};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int dot[4];
            mma_k16(dot, *reinterpret_cast<const uint32_t*>(rows + 16 * h),
                       *reinterpret_cast<const uint32_t*>(rows + 16 * h + 8 * kStride),
                       *reinterpret_cast<const uint32_t*>(&lo_q[g][32 * b + 16 * h + 4 * t]));
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                float& s = acc[2 * (b & 1) + h][q];
                s = fmaf(d[q], (float) dot[q], s);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int k = 2 * t + (q & 1), dd = row16 + 8 * (q >> 1);
        if (k >= T) continue;
        const FusedGrArgs& a = m.a[k];
        const float dot = (acc[0][q] + acc[1][q]) + (acc[2][q] + acc[3][q]);
        if (a.apply) a.R_out[c * N + d0 + dd] = rv[q];
        const float x = rv[q] * wn[q >> 1] * rs[q];
        sm.gated[k][c][dd] = x * sigmoidf_(dot);
    }
    __syncthreads();
    gr_store_mixed<Shape>(m, T, d0, sm.gated);
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

template <class Shape, int T, class Sz = Q8MmaSizes<Shape>>
void launch_q8_mma(const GrMulti& m, float* part, float* ssg, cudaStream_t st, unsigned long long* stamp_buf,
                   int stamp_i0) {
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
    gr_down_q8_mma_kernel<Shape, T><<<dim3(Sz::kRowGroups + 1, Sz::P_NKC), THREADS, 0, st>>>(m, part, ssg);
    gr_lo_q8_kernel<Shape><<<T, 32 * (Sz::kLoBlocks + 1), 0, st>>>(m, part, ssg);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    gr_up_q8_mma_kernel<Shape><<<Sz::Q32_BLOCKS, THREADS, 0, st>>>(m);
}

#endif
