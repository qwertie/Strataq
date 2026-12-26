// src/common/kernels/prefill/moe_f16_relu.cu - see include/strata/common/kernels/prefill/moe_f16_relu.hpp.  The
// products go through K as moe_f16_kq.cu's do, which are adapted from gufo (its license is in moe_f16_common.cuh).
#include "strata/common/kernels/prefill/moe_f16_relu.hpp"

#include "strata/base/gpu/gfx_arch.hpp"
#include "strata/common/kernels/launch_check.hpp"
#include "strata/common/kernels/relu_square.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#if defined(__HIPCC__)
#include "moe_f16_common.cuh"
#include "table16.cuh"
#endif

namespace strata::prefill {

using kernels::ExpertGroups, kernels::ExpertTile, kernels::NativeExpertLayout;

#if defined(__HIPCC__)
namespace {

namespace f16 = fused::f16;

constexpr int kMxfp4 = 39;                                            // ggml's type id
constexpr int kBlockValues = 32, kBlockBytes = 17;                    // its scale's exponent, then 32 4-bit codes
constexpr int kRows = f16::ROWS, kEntries = ExpertTile::kEntries;     // of a block's output: weight rows, entries
constexpr int kStageValues = 2 * kBlockValues;                        // of each row, loaded together

/// The product of one matrix of every expert with the inputs of the expert's entries.
struct Product {
    ExpertGroups groups;
    size_t offset, row_bytes;   // the matrix in an expert's weights, and its rows
    int n_in, n_out;
    const uint16_t* x;          // rows of n_in
    const int32_t* x_row;       // per place: its row of x; null: the place itself
    float limit;                // relu_square's, for `inner`
    uint16_t* inner;            // where the activated output goes, a row a place, or null
    float* out;                 // where the output goes otherwise, a row an entry
};

/// The inputs of a tile's entries, a stage at a time in shared memory as mma_tiles reads them: [8 values][entry].
struct InputStage {
    static constexpr int kStride = f16::ActStage<kEntries>::STRIDE, kChunks = kStageValues / 8;
    static constexpr int kBytes = kChunks * kStride * (int) sizeof(uint4), kEach = kEntries * kChunks / f16::THREADS;
    const uint16_t* from[kEach];
    uint4 values[kEach];
    int to[kEach];

    __device__ __forceinline__ InputStage(const Product& p, int first, int entries) {
#pragma unroll
        for (int i = 0; i < kEach; ++i) {
            const int at = threadIdx.x + i * f16::THREADS, entry = at / kChunks, chunk = at % kChunks;
            const int place = first + entry;
            from[i] = nullptr;
            if (entry < entries)
                from[i] = p.x + (size_t) (p.x_row ? p.x_row[place] : place) * p.n_in + 8 * chunk;
            to[i] = chunk * kStride + entry;
        }
    }
    __device__ __forceinline__ void load(int stage) {
#pragma unroll
        for (int i = 0; i < kEach; ++i)
            values[i] = from[i] ? *reinterpret_cast<const uint4*>(from[i] + stage * kStageValues) : uint4{};
    }
    __device__ __forceinline__ void share(uint4* shared) const {
#pragma unroll
        for (int i = 0; i < kEach; ++i)
            shared[to[i]] = values[i];
    }
};

/// Gets the 16 weights of the codes in the low (or the `high`) half of each byte.
__device__ __forceinline__ f16::v16h get_weights(const uint4& codes, bool high, __half2 scale) {
    f16::v16h weights{};
#if STRATA_F16_DEVICE
    // the high bytes of the codes' values as FP16, whose low bytes are 0: 0, 1, 2, 3, 4, 6, 8, 12 and their negatives
    const uint32_t table[4] = {0x42403C00u, 0x4A484644u, 0xC2C0BC80u, 0xCAC8C6C4u};
    const uint32_t words[4] = {codes.x, codes.y, codes.z, codes.w};
    __half2 pairs[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t bytes = fused::table16_one(high ? words[i] >> 4 : words[i], table);
        pairs[2 * i] = __hmul2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(bytes, 0u, 0x05000400u)), scale);
        pairs[2 * i + 1] = __hmul2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(bytes, 0u, 0x07000600u)), scale);
    }
    __builtin_memcpy(&weights, pairs, sizeof weights);
#endif
    return weights;
}

/// Block (i, t) computes outputs kRows i .. of tile t's entries.  Two threads load each weight row's stage; then each
/// warp multiplies 16 of the rows with all entries.
template <bool HAS_INNER> __global__ void __launch_bounds__(f16::THREADS) multiply_kernel(const Product p) {
#if STRATA_F16_DEVICE
    if ((int) blockIdx.y >= *p.groups.tile_count)
        return;
    const ExpertTile tile = p.groups.tile[blockIdx.y];
    const int entries = min(kEntries, p.groups.start[tile.group + 1] - tile.first), live_tiles = (entries + 15) / 16;
    const int thread = threadIdx.x, warp = thread / 32, lane = thread % 32, column = lane % 16;
    constexpr int kCodeBytes = 2 * kRows * (int) sizeof(uint4), kScaleBytes = 2 * kRows * (int) sizeof(__half2);
    __shared__ __align__(16) uint8_t shared[kCodeBytes + kScaleBytes + InputStage::kBytes];
    uint4* const shared_codes = reinterpret_cast<uint4*>(shared);
    __half2* const shared_scales = reinterpret_cast<__half2*>(shared + kCodeBytes);
    uint4* const shared_x = reinterpret_cast<uint4*>(shared + kCodeBytes + kScaleBytes);

    const int first_row = (int) blockIdx.x * kRows, half = thread % 2, row = first_row + thread / 2;
    const uint8_t* const weights = reinterpret_cast<const uint8_t*>(p.groups.expert[tile.group]) + p.offset +
                                   (size_t) row * p.row_bytes + half * kBlockBytes;
    uint8_t exponent;
    uint4 codes;
    InputStage x(p, tile.first, entries);
    const auto load = [&](int stage) {
        const uint8_t* const block = weights + stage * 2 * kBlockBytes;
        exponent = block[0];
        __builtin_memcpy(&codes, block + 1, sizeof codes);
        x.load(stage);
    };
    const auto share = [&] {
        const uint32_t half_scale = exponent > 1 ? exponent - 1 : 0;   // the table has the values doubled
        const float scale = __uint_as_float(half_scale << 23);
        shared_codes[thread] = codes;
        shared_scales[thread] = __floats2half2_rn(scale, scale);
        x.share(shared_x);
    };

    f16::v8f sums[kEntries / 16] = {};
    const int own = 2 * (warp * 16 + column);
    load(0);
    for (int stage = 0; stage < p.n_in / kStageValues; ++stage) {
        share();
        __syncthreads();
        if ((stage + 1) * kStageValues < p.n_in)
            load(stage + 1);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const uint4 own_codes = shared_codes[own + b];
            const __half2 scale = shared_scales[own + b];
            f16::mma_tiles<kEntries>(sums, get_weights(own_codes, false, scale), get_weights(own_codes, true, scale),
                                     shared_x, b, column, live_tiles);
        }
        __syncthreads();
    }

    // a lane holds 8 outputs of 16 rows for one entry; through shared memory it gets 8 neighbours to write at once
    float* const turned = reinterpret_cast<float*>(shared) + warp * 256;
    static_assert(8 * 256 * sizeof(float) <= sizeof shared);
#pragma unroll
    for (int j = 0; j < kEntries / 16; ++j) {
        if (j >= live_tiles)
            break;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            turned[column * 16 + 2 * i + lane / 16] = sums[j][i];
        __builtin_amdgcn_wave_barrier();
        const int entry = j * 16 + lane / 2, place = tile.first + entry, at = first_row + warp * 16 + lane % 2 * 8;
        const float* const v = turned + lane * 8;
        if (entry < entries) {
            if constexpr (HAS_INNER) {
                __half2 pairs[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    pairs[i] = __floats2half2_rn(kernels::get_relu_square(v[2 * i], p.limit),
                                                 kernels::get_relu_square(v[2 * i + 1], p.limit));
                __builtin_memcpy(p.inner + (size_t) place * p.n_out + at, pairs, sizeof pairs);
            } else {
                __builtin_memcpy(p.out + (size_t) p.groups.entry[place] * p.n_out + at, v, 8 * sizeof(float));
            }
        }
        __builtin_amdgcn_wave_barrier();
    }
#endif
}

}  // namespace

bool has_relu_expert_kernels(const NativeExpertLayout& l) {
    cudaDeviceProp card;
    int device = 0;
    return l.relu_limit > 0 && l.gu_type == kMxfp4 && l.d_type == kMxfp4 && l.n_embd % kRows == 0 &&
           l.n_ff % kRows == 0 && cudaGetDevice(&device) == cudaSuccess &&
           cudaGetDeviceProperties(&card, device) == cudaSuccess && kernels::gfx_arch_is_gfx11_wmma(card.gcnArchName);
}

void run_relu_experts(const NativeExpertLayout& l, const ExpertGroups& groups, int n, int n_expert, const uint16_t* x,
                      uint16_t* inner, float* out, void* stream) {
    kernels::check_arguments(groups.expert && groups.start && groups.entry && groups.token && groups.tile &&
                                 groups.tile_count && n > 0 && x && inner && out, "run_relu_experts");
    const unsigned tiles = (unsigned) kernels::count_most_tiles(n, n_expert);
    const int width = (int) l.n_embd, inner_width = (int) l.n_ff;
    const Product up{groups, l.up_off, l.gu_row, width, inner_width, x, groups.token, l.relu_limit, inner, nullptr},
        down{groups, l.down_off, l.d_row, inner_width, width, inner, nullptr, 0.0f, nullptr, out};
    const cudaStream_t s = (cudaStream_t) stream;
    multiply_kernel<true><<<dim3((unsigned) inner_width / kRows, tiles), f16::THREADS, 0, s>>>(up);
    multiply_kernel<false><<<dim3((unsigned) width / kRows, tiles), f16::THREADS, 0, s>>>(down);
    kernels::check_launch("run_relu_experts");
}

#else

bool has_relu_expert_kernels(const NativeExpertLayout&) { return false; }
void run_relu_experts(const NativeExpertLayout&, const ExpertGroups&, int, int, const uint16_t*, uint16_t*, float*,
                      void*) {
    kernels::check_arguments(false, "run_relu_experts");
}

#endif

}  // namespace strata::prefill
