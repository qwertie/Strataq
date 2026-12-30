// src/common/kernels/cuda/native_q8_0_mma.cu - see native_q8_0_mma.hpp and mma_card.hpp.  Built with --use_fast_math,
// as native_mmvq.cu is.
//
// One mma.sync takes 16 rows x 8 columns at a time.  native_mmvq.cu's exact layout (its multi-column kernel) reads
// every column's activations again for every weight row, so from about five columns on the arithmetic, not the memory,
// sets its speed (RTX 3080, 8 columns: 330 of the 700 GB/s one column reaches).
//
// Why the bits are the same: in the exact layout thread 32 y + L of a row's four warps (y) adds, in ascending order,
// the terms (d_w * d_x) * float(dot) of the blocks b = 8 y + L / 4 (mod 32), each dot over the 8 values 8 (L % 4)..;
// then warp 0 adds the other warps' sums in order, then the butterfly over the lanes L (distances 16, 8, 4, 2, 1).
// Integer dots are exact however they are computed, so an mma whose B operand is zero outside one 8-value quarter of a
// block gives 16 x 8 of them.  Here warp w takes the blocks b with b % 8 == w: for y = 0..3 in turn it adds the terms
// in the exact layout's order, then adds up the four sums in warp order, and the block replays the butterfly.
//
// The masked mma and the replayed butterfly are Basalt-Ampere's (native_mmvq_q80_mma.cuh, MIT).  Changed here: up to
// four columns share one mma between two or four quarters of each column (the B operand is masked, not A), 16 columns
// run in one pass, and a block walks many 16-row tiles with its weight copies running ahead across them, so the
// copies' latency is paid once a launch.
#include "native_q8_0_mma.hpp"

#include "strata/base/gpu/emulate.hpp"
#include "strata/base/settings.hpp"
#include "strata/common/kernels/int8_mma.cuh"
#include "strata/common/kernels/l1_prefetch.cuh"
#include "strata/common/kernels/mma_card.hpp"
#include "strata/common/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mutex>

#if defined(__HIPCC__)
namespace strata::kernels {

MmaCard get_mma_card() { return {}; }

namespace detail {
bool is_q8_0_mma_wanted(const void*, int, int, int) { return false; }
void launch_q8_0_mma(const void*, const void*, float*, int, int, int, void*, const void*, float*) {}
}  // namespace detail

}  // namespace strata::kernels
#else
namespace strata::kernels {
namespace detail {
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

constexpr int kTileRows = 16;
constexpr int kStepBlocks = 8;                                      // blocks of a row a step takes, one a warp
constexpr int kStepBytes = kStepBlocks * (int) sizeof(Q80Block);    // 272: 17 copies of 16 bytes
constexpr int kInFlight = 2;                                        // steps whose copies are running
constexpr int kSlots = kInFlight + 1;                               // one more, so that a step needs one barrier
constexpr int kPhaseOutputs = 64;                                   // 8 rows x 8 columns, finished together
/// A tile must take kInFlight steps: only then have the copies into `part` landed before the first tile's sums go in.
constexpr int kLeastInputs = kInFlight * kStepBlocks * 32;

/// One or two matrices of one shape on the same columns: tiles past the first matrix's are the second's.  (No arrays:
/// an index known only at run time would put the kernel's argument on the stack.)
struct Product {
    const Q80Block *w1, *w2;
    float *y1, *y2;
    const Q81Block* x;
    int n_in, n_out, ncols;
    int tiles;        // of one matrix
    int all_tiles;    // of both
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void copy16_async(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src)
                 : "memory");
}
__device__ __forceinline__ void commit_copies() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wait_copies() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

/// The 32-bit word at p, which is 2-byte aligned, or 4-byte aligned when `aligned4`.
__device__ __forceinline__ uint32_t load_word(const uint8_t* p, bool aligned4) {
    if (aligned4) return *reinterpret_cast<const uint32_t*>(p);
    const auto* h = reinterpret_cast<const uint16_t*>(p);
    return uint32_t(h[0]) | (uint32_t(h[1]) << 16);
}

/// The butterfly of native_mmvq's warp_sum as lane 0 sees it, over 32 partial sums `stride` apart.
__device__ __forceinline__ float replay_warp_sum(const float* p, int stride) {
    float a[16], b[8], c[4];
#pragma unroll
    for (int L = 0; L < 16; ++L) a[L] = p[L * stride] + p[(L + 16) * stride];
#pragma unroll
    for (int L = 0; L < 8; ++L) b[L] = a[L] + a[L + 8];
#pragma unroll
    for (int L = 0; L < 4; ++L) c[L] = b[L] + b[L + 4];
    const float even = c[0] + c[2], odd = c[1] + c[3];
    return even + odd;
}
#endif

/// The products of 16-row tiles, each block walking every gridDim.x-th tile.
/// QN: how many quarters of a column lie side by side in one mma's 8 columns (4 for up to 2 columns, 2 for up to 4, 1
/// for up to 8).  NT: groups of 8 columns.
template <int QN, int NT>
__global__ void __launch_bounds__(256) q8_0_mma_kernel(Product p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int M = 4 / QN;   // mmas a block, so that every quarter has its own dot
    __shared__ __align__(16) uint8_t ring[kSlots][kTileRows][kStepBytes];
    __shared__ __align__(16) float part[32][kPhaseOutputs];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int nb = p.n_in / 32, steps = nb / kStepBlocks;
    const int stride = gridDim.x, first_tile = blockIdx.x;
    const int total = (p.all_tiles - first_tile + stride - 1) / stride * steps;

    // The copies of the steps, in the order the loops below use them: for y = 0..3 the blocks 8 y.., 8 y + 32.., ...
    int copy_tile = first_tile, copy_y = 0, copy_k0 = 0;
    const int copy_row = tid >> 4, copy_part = (tid & 15) * 16;
    auto copy_step = [&](int step) {
        const bool second = copy_tile >= p.tiles;
        const int row = min((second ? copy_tile - p.tiles : copy_tile) * kTileRows + copy_row, p.n_out - 1);
        const uint8_t* src = reinterpret_cast<const uint8_t*>((second ? p.w2 : p.w1) + (size_t) row * nb + copy_k0);
        uint8_t* dst = ring[step % kSlots][copy_row];
        copy16_async(dst + copy_part, src + copy_part);
        if (copy_part == 0) copy16_async(dst + 256, src + 256);
        copy_k0 += 32;
        while (copy_k0 >= nb) {
            copy_k0 = 8 * ++copy_y;
            if (copy_y == 4) {
                copy_y = copy_k0 = 0;
                copy_tile += stride;
            }
        }
    };
#pragma unroll
    for (int s = 0; s < kInFlight; ++s) {
        if (s < total) copy_step(s);
        if (s < kInFlight - 1) commit_copies();
    }
    pdl_trigger();
    pdl_wait();
    // Fetch the columns once.  The copies land in `part`, which gets no sums before they are done (kLeastInputs).
    prefetch_l1(p.x, (size_t) p.ncols * nb * sizeof(Q81Block), &part[0][4 * tid], tid, 256);
    commit_copies();

    auto column = [&](int c) { return p.x + (size_t) min(c, p.ncols - 1) * nb; };
    int step = 0;
    for (int tile = first_tile; tile < p.all_tiles; tile += stride) {
        float v[NT][M][4];   // [mma][row g or g + 8, column 2 t or 2 t + 1 of the mma]
#pragma unroll 1
        for (int y = 0; y < 4; ++y) {
            float acc[NT][M][4];
#pragma unroll
            for (int n = 0; n < NT; ++n)
#pragma unroll
                for (int m = 0; m < M; ++m)
#pragma unroll
                    for (int q = 0; q < 4; ++q) acc[n][m][q] = 0.0f;
            for (int k0 = 8 * y; k0 < nb; k0 += 32, ++step) {
                wait_copies<kInFlight - 1>();
                __syncthreads();   // every warp's copies of `step` have landed, and no warp still reads the step before
                if (step + kInFlight < total) copy_step(step + kInFlight);
                commit_copies();
                const int b = k0 + warp;
                const uint8_t* rows[2];
                rows[0] = ring[step % kSlots][g] + warp * sizeof(Q80Block);
                rows[1] = rows[0] + 8 * kStepBytes;
                uint32_t a[4];
                float dw[2];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    a[h] = load_word(rows[h] + 2 + 4 * t, warp & 1);
                    a[2 + h] = load_word(rows[h] + 18 + 4 * t, warp & 1);
                    dw[h] = __half2float(*reinterpret_cast<const half*>(rows[h]));
                }
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const auto* xw = reinterpret_cast<const uint32_t*>(column(8 * n + g / QN)[b].qs);
                    const uint32_t b0 = xw[t], b1 = xw[4 + t];
                    const float dx0 = __low2float(column(8 * n + 2 * t / QN)[b].ds);
                    const float dx1 = QN == 4 ? dx0 : __low2float(column(8 * n + (2 * t + 1) / QN)[b].ds);
                    const float d[4] = {dw[0] * dx0, dw[0] * dx1, dw[1] * dx0, dw[1] * dx1};
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        const int in_half = t >> 1;   // this lane's values: quarter in_half (b0) and 2 + in_half (b1)
                        int dot[4];
                        if constexpr (QN == 4)
                            mma_k32(dot, a, in_half == g % 4 ? b0 : 0u, 2 + in_half == g % 4 ? b1 : 0u);
                        else if constexpr (QN == 2)
                            mma_k16(dot, a[2 * m], a[2 * m + 1], in_half == g % 2 ? (m ? b1 : b0) : 0u);
                        else
                            mma_k16(dot, a[m & 2], a[(m & 2) + 1], in_half == (m & 1) ? ((m & 2) ? b1 : b0) : 0u);
#pragma unroll
                        for (int q = 0; q < 4; ++q) acc[n][m][q] += d[q] * float(dot[q]);
                    }
                }
            }
#pragma unroll
            for (int n = 0; n < NT; ++n)
#pragma unroll
                for (int m = 0; m < M; ++m)
#pragma unroll
                    for (int q = 0; q < 4; ++q) v[n][m][q] = y == 0 ? acc[n][m][q] : v[n][m][q] + acc[n][m][q];
        }
        const bool second = tile >= p.tiles;
        const int row0 = (second ? tile - p.tiles : tile) * kTileRows;
        float* const y = second ? p.y2 : p.y1;
        // 8 rows x 8 columns a phase: every warp writes its lanes L of the butterfly, two warps finish the outputs
#pragma unroll
        for (int phase = 0; phase < 2 * NT; ++phase) {
            const int n = phase >> 1, h = phase & 1;
            if (phase > 0) __syncthreads();
#pragma unroll
            for (int m = 0; m < M; ++m)
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int j = 2 * t + i, c = j / QN, L = 4 * warp + QN * m + j % QN;
                    part[L][(c & 1) * 32 + 4 * g + (c >> 1)] = v[n][m][2 * h + i];
                }
            __syncthreads();
            if (tid < kPhaseOutputs) {
                const int row = row0 + 8 * h + g, c = 8 * n + 2 * t + warp;
                if (c < p.ncols && row < p.n_out)
                    y[(size_t) c * p.n_out + row] = replay_warp_sum(&part[0][tid], kPhaseOutputs);
            }
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

/// Gets the blocks of a launch: at most as many as the card holds at once, three an SM.  Where that leaves only a few
/// tiles for the blocks' second round, two blocks an SM share the tiles more evenly.
int get_block_count(int tiles, int ncols, int sms) {
    const int full = 3 * sms;
    const bool uneven = tiles > full && tiles < full + full / 3;
    return std::min(tiles, ncols > 8 || uneven ? 2 * sms : full);
}

}  // namespace

bool is_q8_0_mma_wanted(const void* weights, int n_in, int n_out, int ncols) {
    static const int mode = strata::settings().tri("q8-mma");
    if (mode == 0 || ncols < 1 || ncols > kQ80MmaMaxCols || n_in < kLeastInputs || n_in % (kStepBlocks * 32) != 0 ||
        reinterpret_cast<std::uintptr_t>(weights) % 16 != 0)
        return false;
    const int cc = get_mma_card().cc;
    if (cc == 0) return false;
    if (mode > 0) return true;
    if (cc >= 90) return false;   // not measured there
    // where an RTX 3080 was faster than with the exact layout (2 columns: never)
    if (ncols >= 9) return true;
    if (ncols >= 5) return n_out >= 1024;
    return ncols >= 3 && (n_out >= 65536 || (n_in <= 2048 && n_out >= 8192) || (n_in < 2048 && n_out >= 2048));
}

void launch_q8_0_mma(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream,
                     const void* w2, float* y2) {
    Product p{};
    p.w1 = static_cast<const Q80Block*>(weights);
    p.w2 = static_cast<const Q80Block*>(w2);
    p.y1 = y;
    p.y2 = y2;
    p.x = static_cast<const Q81Block*>(x_q8_1);
    p.n_in = n_in;
    p.n_out = n_out;
    p.ncols = ncols;
    p.tiles = (n_out + kTileRows - 1) / kTileRows;
    p.all_tiles = w2 ? 2 * p.tiles : p.tiles;
    auto* const kernel = ncols <= 2   ? q8_0_mma_kernel<4, 1>
                         : ncols <= 4 ? q8_0_mma_kernel<2, 1>
                         : ncols <= 8 ? q8_0_mma_kernel<1, 1>
                                      : q8_0_mma_kernel<1, 2>;
    launch_pdl(kernel, dim3(unsigned(get_block_count(p.all_tiles, ncols, get_mma_card().sms))), dim3(256), 0,
               static_cast<cudaStream_t>(stream), p);
}

}  // namespace detail

MmaCard get_mma_card() {
    static std::once_flag asked[64];
    static MmaCard cards[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return {};
    std::call_once(asked[dev], [dev] {
        int major = 0, minor = 0, sms = 0;
        cudaFuncAttributes code{};
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
            cudaFuncGetAttributes(&code, detail::q8_0_mma_kernel<1, 1>) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        const int cc = 10 * strata::cc_major_of(major) + strata::cc_minor_of(minor);
        if (cc >= 80 && code.ptxVersion >= 80) cards[dev] = {cc, sms};
    });
    return cards[dev];
}

}  // namespace strata::kernels
#endif
