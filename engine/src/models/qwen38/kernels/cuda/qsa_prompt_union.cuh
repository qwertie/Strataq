// src/models/qwen38/kernels/cuda/qsa_prompt_union.cuh - part of qsa_prompt_attn.cu: prompt attention that reads the
// K/V cells of eight neighbouring queries once (CUDA, sm_80 and newer, int8 or FP16 K/V, eight query heads per KV
// head).
//
// Neighbouring tokens select mostly the same cells, and the kernels in qsa_prompt_attn.cu read them again for every
// query.  Here eight queries share a block per KV head.  It walks the union of their selected 4-cell blocks once;
// each block carries a bit per cell and query that tells which queries selected the cell, and a query's scores of the
// other cells become -infinity.
//
// Adapted from Basalt-Ampere (MIT, third_party/basalt-ampere/NOTICE.md): the union, its file qsa_prompt_union.cu, which
// adapts ninfer's block_union.cu (Apache-2.0, third_party/ninfer/NOTICE.md), and the walk over int8 K/V,
// qsa_prompt_union_ada.cuh.  Changed here: the walk takes FP16 K/V too, it reads the page pool's units (kv_units.hpp),
// whose unit is one 4-cell block, and queries whose union is too wide go to the kernels that take one query at a time.
//
// How it rounds, against the FP32 reference:
//   - q.k, int8: a query row becomes 15-bit integers under one scale, in two int8 halves (128 hi + lo).  The sums over
//     the stored codes are exact, and the key's four scales are applied in FP32;
//   - q.k, FP16: the query is split into two FP16 parts (22 bits), and the products are summed in FP32;
//   - p.v: V is FP16 (int8 codes times their scale round to it) and so are the probabilities; the products are summed
//     in FP32.  (Basalt-Ampere sums the 64 keys of a stage in FP16 for int8 K/V, as the RTX 30 series' tensor cores are
//     twice as fast then.  That was no faster here, and its errors were 2 to 10 times as large.)
namespace block_union {

constexpr int kQueries = 8;         // that share a block, one warp each
constexpr int kHeads = 8;           // query heads per KV head: the matrix product's columns
constexpr int kWindow = 32768;      // 4-cell blocks per bitmap window
constexpr int kWords = kWindow / 32;
constexpr int kMaxBlocks = 2048;    // of a tile's union; a wider one is walked mostly for cells few queries selected
constexpr int kTooWide = -1;        // Tile::count then
constexpr int kThreads = 256;

struct Block {
    int id;
    unsigned members;   // bit 8 * (cell % 4) + query: the query selected the cell
};
struct Tile {
    int count;       // of `blocks`
    unsigned live;   // bit q: query q has cells
    Block blocks[kMaxBlocks];
};

/// Tells whether query `q` is left to the kernel that takes one query at a time (`tiles` null: every query).
__device__ __forceinline__ bool is_left_out(const Tile* tiles, int q) {
    return tiles == nullptr || tiles[q / kQueries].count == kTooWide;
}

/// A stage of the walk, `kKeys` cells, and what the walk over K/V of the format reads for it.
template <bool INT8> struct Smem;
template <> struct Smem<true> {
    static constexpr int kKeys = 64;
    struct Stage {
        alignas(16) int8_t k[kKeys * HD];   // codes, 16-byte pieces at `swizzle(row, byte)`
        alignas(16) int8_t v[kKeys * HD];
        alignas(16) uint16_t ks[kKeys * 4];   // a scale per 64 codes
        alignas(16) uint16_t vs[kKeys * 4];
    };
    alignas(16) uint16_t v16[kKeys * HD];   // a stage's V as FP16
    union {
        Stage stage[2];
        alignas(16) int8_t queries[2][kQueries * kHeads * HD];   // before the walk: the high and the low halves
    };
    alignas(16) Block blocks[4][kKeys / 4];   // the union's entries, up to four stages ahead
    union {
        long long place[2][kKeys / 4];   // where their K/V are: a unit's base, or a page (`find_places`)
        float qmax[kQueries * kHeads];   // before the walk
    };
};
template <> struct Smem<false> {
    static constexpr int kKeys = 32;
    struct Stage {
        alignas(16) uint16_t k[kKeys * HD];   // 16-byte pieces at `swizzle16(row, col)`
        alignas(16) uint16_t v[kKeys * HD];
    };
    union {
        Stage stage[2];
        alignas(16) uint16_t queries[2][kQueries * kHeads * HD];   // before the walk: the high and the low parts
    };
    alignas(16) Block blocks[4][kKeys / 4];
    long long place[2][kKeys / 4];
};
static_assert(sizeof(Smem<true>) <= 101376, "more than a processor's shared memory");

__device__ __forceinline__ int swizzle(int row, int byte) { return row * HD + (byte ^ ((row & 7) << 4)); }
__device__ __forceinline__ int swizzle16(int row, int col) { return row * HD + (col ^ ((row & 7) << 3)); }
__device__ __forceinline__ unsigned shared_address(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }

#if STRATA_PA_SM80
template <int BYTES> __device__ __forceinline__ void copy_ahead(void* dst, const void* src) {
    if constexpr (BYTES == 16)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(shared_address(dst)), "l"(src));
    else
        asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n" ::"r"(shared_address(dst)), "l"(src), "n"(BYTES));
}
__device__ __forceinline__ void commit_copies() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void wait_for_copies() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void load_x2(unsigned& a, unsigned& b, const void* from) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(a), "=r"(b) : "r"(shared_address(from)));
}
__device__ __forceinline__ void load_x4(unsigned* r, const void* from) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(shared_address(from)));
}
__device__ __forceinline__ void load_x4_transposed(unsigned* r, const void* from) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(shared_address(from)));
}
#else   // (the launcher refuses such a device)
template <int BYTES> __device__ __forceinline__ void copy_ahead(void*, const void*) { __trap(); }
__device__ __forceinline__ void commit_copies() { __trap(); }
__device__ __forceinline__ void wait_for_copies() { __trap(); }
__device__ __forceinline__ void load_x2(unsigned&, unsigned&, const void*) { __trap(); }
__device__ __forceinline__ void load_x4(unsigned*, const void*) { __trap(); }
__device__ __forceinline__ void load_x4_transposed(unsigned*, const void*) { __trap(); }
#endif

__device__ __forceinline__ float exp2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}
/// Gets the largest `x` of a warp.
__device__ __forceinline__ unsigned get_warp_max(unsigned x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        x = max(x, __shfl_xor_sync(0xffffffffu, x, o));
    return x;
}
__device__ __forceinline__ __half2 as_half2(unsigned x) { return *reinterpret_cast<const __half2*>(&x); }
__device__ __forceinline__ unsigned as_bits(__half2 h) { return *reinterpret_cast<const unsigned*>(&h); }
/// A scale of a group that was saved before writes were clamped can be infinite; it reads as 0.
__device__ __forceinline__ __half get_finite_scale(uint16_t bits) {
    return (bits & 0x7c00u) == 0x7c00u ? __ushort_as_half(0) : __ushort_as_half(bits);
}

/// Puts stage `from`'s V codes times their scale, as FP16, into v16 (thread t's part; a code
/// is exact there: 1024 + (code + 128) - 1152)
__device__ __forceinline__ void expand_v(Smem<true>& s, const Smem<true>::Stage& from, int t) {
    constexpr int kKeys = Smem<true>::kKeys;
    for (int i = t; i < kKeys * 16; i += kThreads) {
        const int row = i / 16, c = (i % 16) * 16;
        const uint4 codes = *reinterpret_cast<const uint4*>(from.v + swizzle(row, c));
        const __half scale = get_finite_scale(from.vs[row * 4 + c / 64]);
        const unsigned word[4] = {codes.x, codes.y, codes.z, codes.w};
        unsigned out[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned b = __byte_perm(word[j / 2] ^ 0x80808080u, 0x64646464u, (j & 1) ? 0x4342 : 0x4140);
            out[j] = as_bits(__hmul2(__hsub2(as_half2(b), as_half2(0x64806480u)), __halves2half2(scale, scale)));
        }
        *reinterpret_cast<uint4*>(s.v16 + swizzle16(row, c)) = make_uint4(out[0], out[1], out[2], out[3]);
        *reinterpret_cast<uint4*>(s.v16 + swizzle16(row, c + 8)) = make_uint4(out[4], out[5], out[6], out[7]);
    }
}

/// Fills in each tile: the blocks its queries selected, ascending, with who selected which cell.  A query's selection
/// is ascending.
__global__ void __launch_bounds__(kThreads) find_union_kernel(const int32_t* __restrict__ ids,
                                                              const int32_t* __restrict__ steps, int n_q, int cap,
                                                              Tile* __restrict__ tiles) {
    __shared__ unsigned bits[kWords];
    __shared__ int before[kWords];   // the blocks of the window in the words before this one, and in earlier windows
    __shared__ int warp_sum[8], warp_max[8];
    constexpr int kWordsPerThread = kWords / kThreads;
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int q = blockIdx.x * kQueries + w;
    const int n = q < n_q ? __ldg(steps + (size_t) q * kStepCount + kStepWidth) : 0;
    const int32_t* mine = ids + (size_t) q * cap;
    Tile& tile = tiles[blockIdx.x];
    if (lane == 0)
        warp_max[w] = n > 0 ? __ldg(mine + n - 1) >> 2 : -1;
    __syncthreads();
    int last = -1;
#pragma unroll
    for (int i = 0; i < 8; ++i)
        last = max(last, warp_max[i]);
    int base = 0;
    for (int b0 = 0; b0 <= last; b0 += kWindow) {
        const int words = min(kWords, ((last - b0) >> 5) + 1);
        for (int i = t; i < words; i += kThreads)
            bits[i] = 0u;
        __syncthreads();
        for (int i = lane; i < n; i += 32) {
            const int b = (__ldg(mine + i) >> 2) - b0;
            if (b >= 0 && b < kWindow)
                atomicOr(&bits[b >> 5], 1u << (b & 31));
        }
        __syncthreads();
        // `before`: a running sum of the words' bit counts
        int count[kWordsPerThread], own = 0;
#pragma unroll
        for (int j = 0; j < kWordsPerThread; ++j) {
            const int i = t * kWordsPerThread + j;
            count[j] = i < words ? __popc(bits[i]) : 0;
            own += count[j];
        }
        int upto = own;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, upto, o);
            if (lane >= o)
                upto += v;
        }
        if (lane == 31)
            warp_sum[w] = upto;
        __syncthreads();
        int warps_before = 0, total = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            warps_before += i < w ? warp_sum[i] : 0;
            total += warp_sum[i];
        }
        if (base + total > kMaxBlocks) {   // (the same on every thread)
            if (t == 0) {
                tile.count = kTooWide;
                tile.live = 0u;
            }
            return;
        }
        int at = base + warps_before + upto - own;
#pragma unroll
        for (int j = 0; j < kWordsPerThread; ++j) {
            const int i = t * kWordsPerThread + j;
            if (i < words) {
                before[i] = at;
                int r = at;
                for (unsigned left = bits[i]; left != 0u; left &= left - 1)
                    tile.blocks[r++] = Block{b0 + i * 32 + __ffs(left) - 1, 0u};
            }
            at += count[j];
        }
        __syncthreads();   // the entries are there before their members
        for (int i = lane; i < n; i += 32) {
            const int cell = __ldg(mine + i), b = (cell >> 2) - b0;
            if (b >= 0 && b < kWindow) {
                const int r = before[b >> 5] + __popc(bits[b >> 5] & ((1u << (b & 31)) - 1u));
                atomicOr(&tile.blocks[r].members, 1u << (8 * (cell & 3) + w));
            }
        }
        base += total;
        __syncthreads();
    }
    if (lane == 0)
        warp_sum[w] = n > 0;
    __syncthreads();
    if (t == 0) {
        unsigned live = 0;
        for (int i = 0; i < 8; ++i)
            live |= (unsigned) warp_sum[i] << i;
        tile.count = base;
        tile.live = live;
    }
}

/// One tile's queries (a warp each) against one KV head.
template <bool INT8>
__global__ void __launch_bounds__(kThreads, 1) walk_union_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                 const Tile* __restrict__ tiles, int n_q,
                                                                 int n_kv_heads, float* __restrict__ attn) {
    using S = Smem<INT8>;
    constexpr int kKeys = S::kKeys, kStageBlocks = kKeys / 4;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    S& s = *reinterpret_cast<S*>(smem_raw);
    // (the last tiles have the widest unions: they start first)
    const int group = (int) gridDim.x - 1 - (int) blockIdx.x, head = blockIdx.y;
    const Tile& tile = tiles[group];
    const int count = tile.count;
    if (count == kTooWide)
        return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int qi = group * kQueries + warp;
    const bool live = qi < n_q && ((tile.live >> warp) & 1u);
    const size_t row0 = (size_t) qi * n_kv_heads * kHeads + head * kHeads;   // the query's first head of this KV head

    // the warp's eight head rows, then as matrix columns in registers: as integers under one scale a row, or as FP16
    float qscale[2] = {1.0f, 1.0f};
    constexpr int kQuerySteps = INT8 ? 8 : 16;   // of 32 or 16 dimensions
    unsigned q_hi[kQuerySteps][2], q_lo[kQuerySteps][2];
    for (int h = 0; h < kHeads; ++h) {
        float v[8] = {};   // a thread's values of the row
        if (qi < n_q) {
            const float4* from = reinterpret_cast<const float4*>(q + (row0 + h) * HD + lane * 8);
            const float4 a = __ldg(from), b = __ldg(from + 1);
            v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
        }
        if constexpr (!INT8) {
            __half2 hi[4], lo[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                hi[i] = __floats2half2_rn(v[2 * i], v[2 * i + 1]);
                const float2 back = __half22float2(hi[i]);
                lo[i] = __floats2half2_rn(v[2 * i] - back.x, v[2 * i + 1] - back.y);
            }
            const int at = swizzle16(warp * kHeads + h, lane * 8);
            *reinterpret_cast<uint4*>(s.queries[0] + at) =
                make_uint4(as_bits(hi[0]), as_bits(hi[1]), as_bits(hi[2]), as_bits(hi[3]));
            *reinterpret_cast<uint4*>(s.queries[1] + at) =
                make_uint4(as_bits(lo[0]), as_bits(lo[1]), as_bits(lo[2]), as_bits(lo[3]));
        } else {
            // compared as bits, so that a NaN, larger than every number there, reaches the scale and the output
            unsigned bits = 0u;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                bits = max(bits, __float_as_uint(v[i]) & 0x7fffffffu);
            const float top = __uint_as_float(get_warp_max(bits));
            constexpr float kTop = 127.0f * 128.0f;
            const float inv = top > 1e-30f ? kTop / top : 0.0f;
            if (lane == 0)
                s.qmax[warp * kHeads + h] = top * (1.0f / kTop);
            unsigned hi[2] = {0u, 0u}, lo[2] = {0u, 0u};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int n = __float2int_rn(v[i] * inv), nh = (n + 64) >> 7, nl = n - (nh << 7);
                hi[i >> 2] |= (unsigned) (nh & 0xff) << (8 * (i & 3));
                lo[i >> 2] |= (unsigned) (nl & 0xff) << (8 * (i & 3));
            }
            const int at = swizzle(warp * kHeads + h, lane * 8);
            *reinterpret_cast<uint2*>(s.queries[0] + at) = make_uint2(hi[0], hi[1]);
            *reinterpret_cast<uint2*>(s.queries[1] + at) = make_uint2(lo[0], lo[1]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < kQuerySteps; ++k) {
        const int row = warp * kHeads + (lane & 7), half = (lane >> 3) & 1;
        const int at = INT8 ? swizzle(row, k * 32 + half * 16) : swizzle16(row, k * 16 + half * 8);
        load_x2(q_hi[k][0], q_hi[k][1], s.queries[0] + at);
        load_x2(q_lo[k][0], q_lo[k][1], s.queries[1] + at);
    }
    if constexpr (INT8) {
        qscale[0] = s.qmax[warp * kHeads + 2 * tig];
        qscale[1] = s.qmax[warp * kHeads + 2 * tig + 1];
    }
    __syncthreads();

    // What a stage reads is found in three steps that depend on each other: the union's entries, where those blocks'
    // K/V are, and the K/V.  Each step runs a stage or more before the next, so that no thread waits for memory alone.
    const int stages = (count + kStageBlocks - 1) / kStageBlocks;
    const auto fetch_blocks = [&](int i) {
        if (t >= kStageBlocks)
            return;
        Block& to = s.blocks[i & 3][t];
        if (i * kStageBlocks + t < count)
            copy_ahead<8>(&to, &tile.blocks[i * kStageBlocks + t]);
        else
            to = Block{0, 0u};
    };
    const auto find_places = [&](int i) {
        if (t >= kStageBlocks)
            return;
        const Block b = s.blocks[i & 3][t];
        long long& to = s.place[i & 1][t];
        if (p.units) {
            copy_ahead<8>(&to, p.units + b.id);
        } else {
            to = 0;
            copy_ahead<4>(&to, p.page_table + b.id);
        }
    };
    // Gets array `a`'s row of `row_elems` elements for cell `row` of stage i, or null where no query selected the cell
    const auto get_row = [&](const auto* a, int i, int row, int row_elems) -> decltype(a) {
        if (((s.blocks[i & 3][row / 4].members >> (8 * (row & 3))) & 0xffu) == 0u)
            return nullptr;
        const long long place = s.place[i & 1][row / 4];
        const long long unit_row = (long long) head * 4 + (row & 3);
        return p.units ? kv_at(a, place) + unit_row * row_elems : a + (place * n_kv_heads * 4 + unit_row) * row_elems;
    };
    const auto load = [&](int i) {
        if (i >= stages)
            return;
        typename S::Stage& to = s.stage[i & 1];
        // K's and V's rows, in 16-byte pieces
        const auto load_rows = [&](const auto* k_pool, const auto* v_pool, const auto& get_place) {
            constexpr int kPiece = 16 / sizeof(*k_pool), kPieces = HD / kPiece;   // elements a piece, pieces a row
            for (int c = t; c < kKeys * kPieces; c += kThreads) {
                const int row = c / kPieces, col = c % kPieces * kPiece, at = get_place(row, col);
                if (const auto* k = get_row(k_pool, i, row, HD)) {
                    copy_ahead<16>(to.k + at, k + col);
                    copy_ahead<16>(to.v + at, get_row(v_pool, i, row, HD) + col);
                } else {
                    *reinterpret_cast<uint4*>(to.k + at) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(to.v + at) = make_uint4(0, 0, 0, 0);
                }
            }
        };
        if constexpr (!INT8) {
            load_rows(p.k_pool, p.v_pool, [](int row, int col) { return swizzle16(row, col); });
        } else {
            load_rows(p.k_q, p.v_q, [](int row, int col) { return swizzle(row, col); });
            if (t < 2 * kKeys) {
                const int row = t % kKeys;
                uint16_t* scales = (t < kKeys ? to.ks : to.vs) + row * 4;
                if (const uint16_t* from = get_row(t < kKeys ? p.k_scale : p.v_scale, i, row, 4))
                    copy_ahead<8>(scales, from);
                else
                    *reinterpret_cast<uint2*>(scales) = make_uint2(0, 0);
            }
        }
    };
    float acc[16][4] = {};
    float best[2] = {-INFINITY, -INFINITY}, top[2] = {0.0f, 0.0f}, sum[2] = {0.0f, 0.0f};
    constexpr float kScale = 1.4426950408889634f / 16.0f;   // log2(e) / sqrt(256)
    static_assert(HD == 256);

    if (stages > 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            fetch_blocks(i);
        commit_copies();
        wait_for_copies();
        __syncthreads();
        find_places(0);
        find_places(1);
        commit_copies();
        wait_for_copies();
        __syncthreads();
        load(0);
        commit_copies();
    }
    for (int i = 0; i < stages; ++i) {
        wait_for_copies();
        __syncthreads();
        const typename S::Stage& now = s.stage[i & 1];
        load(i + 1);
        commit_copies();
        if constexpr (INT8)
            expand_v(s, now, t);
        // (a stage without a cell of this warp's query leaves its sums as they are)
        const bool mine = __any_sync(0xffffffffu, lane < kStageBlocks &&
                                                      (s.blocks[i & 3][lane].members & (0x01010101u << warp)));
        float score[kKeys / 16][4];
#pragma unroll
        for (int n = 0; mine && n < kKeys / 16; ++n) {
            score[n][0] = score[n][1] = score[n][2] = score[n][3] = 0.0f;
            const int row = n * 16 + (lane & 15), r0 = n * 16 + gid;
            if constexpr (INT8) {
                float ks[2][4];
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int g = 0; g < 4; ++g)
                        ks[h][g] = __half2float(get_finite_scale(now.ks[(r0 + 8 * h) * 4 + g]));
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    int hi[4] = {0, 0, 0, 0}, lo[4] = {0, 0, 0, 0};
#pragma unroll
                    for (int k = 2 * g; k < 2 * g + 2; ++k) {
                        unsigned kf[4];
                        load_x4(kf, now.k + swizzle(row, k * 32 + (lane >> 4) * 16));
                        imma16832(hi, kf, q_hi[k]);
                        imma16832(lo, kf, q_lo[k]);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        score[n][j] = __fmaf_rn((float) (hi[j] * 128 + lo[j]), ks[j / 2][g], score[n][j]);
                }
            } else {
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    unsigned kf[4];
                    load_x4(kf, now.k + swizzle16(row, k * 16 + (lane >> 4) * 8));
                    mma16816(score[n], kf, q_hi[k]);
                    mma16816(score[n], kf, q_lo[k]);
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = r0 + (j / 2) * 8;
                const bool selected = s.blocks[i & 3][r / 4].members & (1u << (8 * (r % 4) + warp));
                // (rounded before the maximum is taken, so that no score lies above it)
                score[n][j] = selected ? __fmul_rn(score[n][j], qscale[j % 2]) : -INFINITY;
            }
        }
        __syncthreads();   // this stage's entries are read, V is expanded and the next stage's load has used its places
        find_places(i + 2);
        fetch_blocks(i + 4);
        commit_copies();
        if (!mine)
            continue;
        // the running softmax over the stage (in log2); columns are heads 2 tig and 2 tig + 1
        float stage_best[2] = {-INFINITY, -INFINITY}, alpha[2];
#pragma unroll
        for (int n = 0; n < kKeys / 16; ++n)
#pragma unroll
            for (int j = 0; j < 4; ++j)
                stage_best[j % 2] = fmaxf(stage_best[j % 2], score[n][j]);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1)
                stage_best[h] = fmaxf(stage_best[h], __shfl_xor_sync(0xffffffffu, stage_best[h], o));
            const float previous = best[h];
            best[h] = fmaxf(best[h], stage_best[h]);
            top[h] = best[h] == -INFINITY ? 0.0f : best[h];
            alpha[h] = exp2_approx((previous - top[h]) * kScale);   // (scaled after, so no probability passes 1)
        }
        unsigned pf[kKeys / 16][2];   // the probabilities, as matrix columns
        float stage_sum[2] = {0.0f, 0.0f};
#pragma unroll
        for (int n = 0; n < kKeys / 16; ++n) {
            float pr[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                pr[j] = exp2_approx((score[n][j] - top[j % 2]) * kScale);
                stage_sum[j % 2] += pr[j];
            }
            const int from = tig * 8 + gid / 2;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const unsigned pair = as_bits(__floats2half2_rn(pr[2 * j], pr[2 * j + 1]));
                const unsigned lo = __shfl_sync(0xffffffffu, pair, from), hi = __shfl_sync(0xffffffffu, pair, from + 4);
                pf[n][j] = __byte_perm(lo, hi, (gid & 1) ? 0x7632 : 0x5410);
            }
        }
        sum[0] = __fmaf_rn(sum[0], alpha[0], stage_sum[0]);
        sum[1] = __fmaf_rn(sum[1], alpha[1], stage_sum[1]);
#pragma unroll
        for (int n = 0; n < 16; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
                acc[n][j] *= alpha[j % 2];
#pragma unroll
            for (int k = 0; k < kKeys / 16; ++k) {
                unsigned vf[4];
                const int row = k * 16 + (lane & 7) + (lane >> 4) * 8, dim = n * 16 + ((lane >> 3) & 1) * 8;
                const uint16_t* v;
                if constexpr (INT8)
                    v = s.v16;
                else
                    v = now.v;
                load_x4_transposed(vf, v + swizzle16(row, dim));
                mma16816(acc[n], vf, pf[k]);
            }
        }
    }
    wait_for_copies();
    if (!live)
        return;
    float inv[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float l = sum[h];
#pragma unroll
        for (int o = 4; o <= 16; o <<= 1)
            l += __shfl_xor_sync(0xffffffffu, l, o);
        inv[h] = l > 0.0f ? 1.0f / l : 0.0f;
    }
    // acc[n][j] is dimension 16 n + gid + 8 (j / 2) of head 2 tig + j % 2; the even gids write two dimensions at once
#pragma unroll
    for (int n = 0; n < 16; ++n)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x = acc[n][j] * inv[j % 2], y = __shfl_xor_sync(0xffffffffu, x, 4);
            if (!(gid & 1)) {
                const size_t at = (row0 + 2 * tig + j % 2) * HD + n * 16 + gid + (j / 2) * 8;
                *reinterpret_cast<float2*>(attn + at) = make_float2(x, y);
            }
        }
}

/// Gets the scratch bytes for `n_q` queries.
inline uint64_t get_scratch_bytes(int64_t n_q) {
    return (uint64_t) ((n_q + kQueries - 1) / kQueries) * sizeof(Tile) + 16;
}

/// Computes the queries whose tile's union is not too wide, and gets the tiles, which tell which those are
/// (is_left_out); null, with nothing launched, where the kernels do not take the call.  INT8: the pools hold int8 K/V,
/// else FP16.
template <bool INT8>
inline const Tile* launch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                          int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* scratch,
                          uint64_t scratch_bytes, cudaStream_t st) {
    if (s.n_head != (int64_t) kHeads * s.n_head_kv || s.page_size != 4 || ids == nullptr || scratch == nullptr ||
        scratch_bytes < get_scratch_bytes(n_q))
        return nullptr;
    static bool ready[64] = {};   // the shared-memory opt-in is per device
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64)
        return nullptr;
    if (!ready[dev]) {
        if (cudaFuncSetAttribute(walk_union_kernel<INT8>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) sizeof(Smem<INT8>)) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        ready[dev] = true;
    }
    Tile* tiles = reinterpret_cast<Tile*>(((uintptr_t) scratch + 15) & ~(uintptr_t) 15);
    const unsigned groups = (unsigned) ((n_q + kQueries - 1) / kQueries);
    find_union_kernel<<<groups, kThreads, 0, st>>>(ids, steps, (int) n_q, (int) cap, tiles);
    walk_union_kernel<INT8><<<dim3(groups, (unsigned) s.n_head_kv), kThreads, sizeof(Smem<INT8>), st>>>(
        q, pools, tiles, (int) n_q, (int) s.n_head_kv, attn);
    return tiles;
}

}  // namespace block_union
