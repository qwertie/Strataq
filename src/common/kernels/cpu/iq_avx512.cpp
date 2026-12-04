// src/common/kernels/cpu/iq_avx512.cpp - the expert rows in 512-bit lanes, several tokens at once: the Q8F rows
// (q8f.hpp) of the i-quants and K-quants, and the Q5_0 down rows.
//
// ggml-cpu's x86 dot products for these formats are AVX2 and single-token: every token re-decodes the weights
// and a sign is applied with five instructions per 32 values.  Here 64 values are decoded once (8 or 16 grid
// lookups, one 64-bit sign mask, one vector of scales) and every token applies them with a masked subtract, a
// `maddubs` and a `madd`.
//
// Q8F formats: IQ2_XXS (16), IQ2_XS (17), IQ1_S (19), IQ3_XXS (18), IQ4_NL (20), IQ3_S (21), IQ2_S (22), IQ4_XS (23),
// IQ1_M (29) and the K-quants Q2_K .. Q6_K (10-14, kq_q8f.inl).
#include "strata/base/settings.hpp"
#include "strata/common/kernels/cpu/iq_avx512.hpp"
#include "strata/common/kernels/cpu/expert_layout.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

namespace strata::kernels::cpu {
namespace {

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }
inline uint32_t u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint64_t u64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

// E-2: the IQ3 grids by one AVX-512 gather (the same words, the same results) - measured 3-5% SLOWER than the scalar
// lookups on a Ryzen 5 7600 (Zen 4 gathers are microcoded), so opt-in: STRATA_IQ_GATHER=1
// 0.2.5: DEFAULT on where gathers are fast (Intel server and HEDT cores with AVX-512: cpu_gather_fast), off on Zen 4 (microcoded);
// STRATA_IQ_GATHER=1 / 0 force it either way.  The same words are loaded, so the results are bit for bit the scalar decode's.
const bool gather = strata::settings().is_on("iq-gather", cpu_gather_fast());
// the grid lookups by one 64-bit gather of eight entries (IQ2_XXS / IQ2_XS / IQ2_S): `idx` = eight 32-bit indices
inline __m512i gather64(__m256i idx, const void* grid) { return _mm512_i32gather_epi64(idx, grid, 8); }
// E-2: software prefetch distance in bytes (STRATA_IQ_PREFETCH; 0 = off): -2-3% gate/up time on IQ3_S decode
// (the rows are read at ~30 GB/s by 6 cores, near what DDR5 with 4 KB pages gives: the pool is memory-bound)
const int prefetch_ahead = strata::settings().int_or("iq-prefetch", 2048);

// lanes 0-7 -> s0, 8-15 -> s1, 16-23 -> s2, 24-31 -> s3 (int16 lanes of a maddubs result: two values each)
inline __m512i scales4(int s0, int s1, int s2, int s3) {
    const __m512i idx = _mm512_set_epi16(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1,
                                         0, 0, 0, 0, 0, 0, 0, 0);
    const uint64_t packed = (uint64_t) (uint16_t) s0 | ((uint64_t) (uint16_t) s1 << 16) |
                            ((uint64_t) (uint16_t) s2 << 32) | ((uint64_t) (uint16_t) s3 << 48);
    return _mm512_permutexvar_epi16(idx, _mm512_set1_epi64((long long) packed));
}

// The sign masks of IQ2_XXS / IQ2_XS / IQ3_XXS come from a 7-bit index whose 8th bit is the parity of the other seven (ksigns_iq2xs[i] =
// i | parity(i) << 7).  The table needs a load and a few shifts and ors a group of eight values; popcount does it for all eight groups
// of 64 values in one vector: measured on Zen 5, one-token IQ2_XXS rows 33 -> 45-50 GB/s (16 threads, DRAM-sized), cache-resident 16.8 -> 13.4 ns a block.
// (AVX512_VPOPCNTDQ + VL: Zen 4, Zen 5, Ice Lake and later; iq512_q8f_ok() asks for it.)
inline __mmask64 sign_mask_from_idx(__m256i si) {
    const __m256i par = _mm256_slli_epi32(_mm256_and_si256(_mm256_popcnt_epi32(si), _mm256_set1_epi32(1)), 7);
    return _cvtu64_mask64((uint64_t) _mm_cvtsi128_si64(_mm256_cvtepi32_epi8(_mm256_or_si256(si, par))));
}
inline __m256i sign_idx_xxs(uint32_t lo4, uint32_t hi4) {   // four 7-bit fields of each of two words -> eight dwords
    const __m256i w = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi32((int) lo4)), _mm_set1_epi32((int) hi4), 1);
    return _mm256_and_si256(_mm256_srlv_epi32(w, _mm256_setr_epi32(0, 7, 14, 21, 0, 7, 14, 21)), _mm256_set1_epi32(127));
}

// ---- per format: 64 values (chunk j of a 256-value block) -> grid magnitudes, sign mask, scales
template <int TY> struct Fmt;

template <> struct Fmt<16> {   // IQ2_XXS: d, qs[32] u16
    static constexpr int bytes = 66;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        const uint32_t a0 = u32(q), a1 = u32(q + 4), b0 = u32(q + 8), b1 = u32(q + 12);
        g = gather ? gather64(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long) ((uint64_t) a0 | ((uint64_t) b0 << 32)))), iq2xxs_grid)
                   : _mm512_set_epi64((long long) iq2xxs_grid[b0 >> 24], (long long) iq2xxs_grid[(b0 >> 16) & 255],
                             (long long) iq2xxs_grid[(b0 >> 8) & 255], (long long) iq2xxs_grid[b0 & 255],
                             (long long) iq2xxs_grid[a0 >> 24], (long long) iq2xxs_grid[(a0 >> 16) & 255],
                             (long long) iq2xxs_grid[(a0 >> 8) & 255], (long long) iq2xxs_grid[a0 & 255]);
        m = sign_mask_from_idx(sign_idx_xxs(a1, b1));
        const int sa = 2 * (int) (a1 >> 28) + 1, sb = 2 * (int) (b1 >> 28) + 1;
        sc = scales4(sa, sa, sb, sb);
    }
};

template <> struct Fmt<17> {   // IQ2_XS: d, qs[32] u16 (9-bit grid index + 7-bit sign index), scales[8]
    static constexpr int bytes = 74;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        uint16_t v[8];
        std::memcpy(v, q, 16);
        g = gather ? gather64(_mm256_and_si256(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) q)), _mm256_set1_epi32(511)), iq2xs_grid)
                   : _mm512_set_epi64((long long) iq2xs_grid[v[7] & 511], (long long) iq2xs_grid[v[6] & 511],
                             (long long) iq2xs_grid[v[5] & 511], (long long) iq2xs_grid[v[4] & 511],
                             (long long) iq2xs_grid[v[3] & 511], (long long) iq2xs_grid[v[2] & 511],
                             (long long) iq2xs_grid[v[1] & 511], (long long) iq2xs_grid[v[0] & 511]);
        m = sign_mask_from_idx(_mm256_srli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) q)), 9));
        const uint8_t s0 = b[66 + 2 * j], s1 = b[66 + 2 * j + 1];
        sc = scales4(2 * (s0 & 15) + 1, 2 * (s0 >> 4) + 1, 2 * (s1 & 15) + 1, 2 * (s1 >> 4) + 1);
    }
};

template <> struct Fmt<22> {   // IQ2_S: d, qs[64] (32 grid bytes, 32 sign bytes), qh[8], scales[8]
    static constexpr int bytes = 82;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* qs = b + 2 + 8 * j;
        const uint8_t h0 = b[66 + 2 * j], h1 = b[66 + 2 * j + 1];
        if (gather) {   // the 10-bit indices: the byte plus two high bits from qh (h0 for lanes 0-3, h1 for 4-7), one 64-bit gather
            const __m256i hi = _mm256_and_si256(_mm256_sllv_epi32(_mm256_setr_epi32(h0, h0, h0, h0, h1, h1, h1, h1),
                                                                   _mm256_setr_epi32(8, 6, 4, 2, 8, 6, 4, 2)), _mm256_set1_epi32(0x300));
            g = gather64(_mm256_or_si256(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) qs)), hi), iq2s_grid);
        } else
        g = _mm512_set_epi64((long long) iq2s_grid[qs[7] | ((h1 << 2) & 0x300)], (long long) iq2s_grid[qs[6] | ((h1 << 4) & 0x300)],
                             (long long) iq2s_grid[qs[5] | ((h1 << 6) & 0x300)], (long long) iq2s_grid[qs[4] | ((h1 << 8) & 0x300)],
                             (long long) iq2s_grid[qs[3] | ((h0 << 2) & 0x300)], (long long) iq2s_grid[qs[2] | ((h0 << 4) & 0x300)],
                             (long long) iq2s_grid[qs[1] | ((h0 << 6) & 0x300)], (long long) iq2s_grid[qs[0] | ((h0 << 8) & 0x300)]);
        m = _cvtu64_mask64(u64(b + 2 + 32 + 8 * j));
        const uint8_t s0 = b[74 + 2 * j], s1 = b[74 + 2 * j + 1];
        sc = scales4(2 * (s0 & 15) + 1, 2 * (s0 >> 4) + 1, 2 * (s1 & 15) + 1, 2 * (s1 >> 4) + 1);
    }
};

template <> struct Fmt<18> {   // IQ3_XXS: d, qs[64] grid bytes, 8 x u32 (4 x 7-bit sign index + 4-bit scale)
    static constexpr int bytes = 98;
    static constexpr float K = 0.25f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        g = gather ? _mm512_i32gather_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) q)), iq3xxs_grid, 4)
                   : _mm512_set_epi32((int) iq3xxs_grid[q[15]], (int) iq3xxs_grid[q[14]], (int) iq3xxs_grid[q[13]], (int) iq3xxs_grid[q[12]],
                             (int) iq3xxs_grid[q[11]], (int) iq3xxs_grid[q[10]], (int) iq3xxs_grid[q[9]], (int) iq3xxs_grid[q[8]],
                             (int) iq3xxs_grid[q[7]], (int) iq3xxs_grid[q[6]], (int) iq3xxs_grid[q[5]], (int) iq3xxs_grid[q[4]],
                             (int) iq3xxs_grid[q[3]], (int) iq3xxs_grid[q[2]], (int) iq3xxs_grid[q[1]], (int) iq3xxs_grid[q[0]]);
        const uint32_t a = u32(b + 2 + 64 + 8 * j), c = u32(b + 2 + 64 + 8 * j + 4);
        m = sign_mask_from_idx(sign_idx_xxs(a, c));
        const int sa = 2 * (int) (a >> 28) + 1, sb = 2 * (int) (c >> 28) + 1;
        sc = scales4(sa, sa, sb, sb);
    }
};

template <> struct Fmt<21> {   // IQ3_S: d, qs[64], qh[8], signs[32], scales[4]
    static constexpr int bytes = 110;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        const uint32_t h0 = b[66 + 2 * j], h1 = b[66 + 2 * j + 1];
        if (gather) {   // E-2: the 9-bit indices (the high bit from qh under a mask), one gather
            __m512i idx = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) q));
            idx = _mm512_mask_add_epi32(idx, (__mmask16) (h0 | (h1 << 8)), idx, _mm512_set1_epi32(256));
            g = _mm512_i32gather_epi32(idx, iq3s_grid, 4);
        } else {
#define G3(k, h, kk) (int) iq3s_grid[q[k] | (((h >> kk) & 1) << 8)]
        g = _mm512_set_epi32(G3(15, h1, 7), G3(14, h1, 6), G3(13, h1, 5), G3(12, h1, 4),
                             G3(11, h1, 3), G3(10, h1, 2), G3(9, h1, 1), G3(8, h1, 0),
                             G3(7, h0, 7), G3(6, h0, 6), G3(5, h0, 5), G3(4, h0, 4),
                             G3(3, h0, 3), G3(2, h0, 2), G3(1, h0, 1), G3(0, h0, 0));
#undef G3
        }
        m = _cvtu64_mask64(u64(b + 74 + 8 * j));
        const uint8_t s = b[106 + j];
        const int sa = 2 * (s & 15) + 1, sb = 2 * (s >> 4) + 1;
        sc = scales4(sa, sa, sb, sb);
    }
};

// IQ4_XS (23): d, scales_h (u16), scales_l[4], qs[128].  Chunk j = the 64 values of two 32-value sub-blocks (2j, 2j+1): the
// table lookup of the nibbles is one vpshufb in 512-bit lanes (kvalues_iq4nl broadcast to every lane), laid out as ggml's AVX2 dot lays
// out its two 256-bit halves (low nibbles of 16 bytes, then the high nibbles), so the integer lanes line up with that dot's.
// The decode of the nibble planes follows the layout of PR #5243 (bsorensen110); only this format's part is taken.
template <> struct Fmt<23> {
    static constexpr int bytes = 136;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const __m128i b0 = _mm_loadu_si128((const __m128i*) (b + 8 + 32 * j));
        const __m128i b1 = _mm_loadu_si128((const __m128i*) (b + 24 + 32 * j));
        const __m128i m4 = _mm_set1_epi8(0x0f);
        const __m256i n0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(b0, m4)),
                                                   _mm_and_si128(_mm_srli_epi16(b0, 4), m4), 1);
        const __m256i n1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(b1, m4)),
                                                   _mm_and_si128(_mm_srli_epi16(b1, 4), m4), 1);
        const __m512i nib = _mm512_inserti64x4(_mm512_castsi256_si512(n0), n1, 1);
        const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) kvalues_iq4nl));
        const __m512i q4 = _mm512_shuffle_epi8(lut, nib);
        g = _mm512_abs_epi8(q4);
        m = _mm512_movepi8_mask(q4);
        const uint8_t sl = b[4 + j];
        const uint16_t sh = (uint16_t) (u16(b + 2) >> (4 * j));
        const int ls0 = ((sl & 0x0f) | ((sh << 4) & 0x30)) - 32;
        const int ls1 = ((sl >> 4) | ((sh << 2) & 0x30)) - 32;
        sc = scales4(ls0, ls0, ls1, ls1);
    }
};

// ---- the formats only the Q8F rows take (q8f.hpp): IQ4_NL, IQ1_S and IQ1_M, as signed codes (g = |code|, m: the
// negative ones)
template <> struct Fmt<20> {   // IQ4_NL: eight 32-value blocks {d, qs[16]} as one 144-byte group
    static constexpr int bytes = 144;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const __m128i b0 = _mm_loadu_si128((const __m128i*) (b + 36 * j + 2));
        const __m128i b1 = _mm_loadu_si128((const __m128i*) (b + 36 * j + 20));
        const __m128i m4 = _mm_set1_epi8(0x0f);
        const __m256i n0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(b0, m4)),
                                                   _mm_and_si128(_mm_srli_epi16(b0, 4), m4), 1);
        const __m256i n1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(b1, m4)),
                                                   _mm_and_si128(_mm_srli_epi16(b1, 4), m4), 1);
        const __m512i q4 = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) kvalues_iq4nl)),
                                               _mm512_inserti64x4(_mm512_castsi256_si512(n0), n1, 1));
        g = _mm512_abs_epi8(q4);
        m = _mm512_movepi8_mask(q4);
        sc = _mm512_set1_epi16(1);
    }
};
// IQ1_S / IQ1_M weights: ggml's (grid value + delta) times 8, from eight grid entries (bytes -1, 0, 1) and the groups
// whose delta is negative (bit k: group k)
inline void iq1_codes(__m512i grid, unsigned dneg, __m512i& g, __mmask64& m) {
    const __m512i x8 = _mm512_shuffle_epi8(_mm512_set4_epi32((int) 0xf8000000u, 0, 0, 0x0800),
                                           _mm512_and_si512(grid, _mm512_set1_epi8(15)));
    const __mmask64 neg = _cvtu64_mask64(_pdep_u64(dneg, 0x0101010101010101ull) * 0xff);
    const __m512i codes = _mm512_add_epi8(x8, _mm512_mask_blend_epi8(neg, _mm512_set1_epi8(1), _mm512_set1_epi8(-1)));
    g = _mm512_abs_epi8(codes);
    m = _mm512_movepi8_mask(codes);
}
template <> struct Fmt<19> {   // IQ1_S: d, qs[32], qh[8] u16 (3 high index bits a group, 3-bit scale, delta sign)
    static constexpr int bytes = 50;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* qs = b + 2 + 8 * j;
        const uint32_t ha = u16(b + 34 + 4 * j), hb = u16(b + 36 + 4 * j);
#define G1(k, h) (long long) iq1s_grid[qs[k] | ((((h) >> (3 * ((k) & 3))) & 7) << 8)]
        const __m512i grid =
            _mm512_set_epi64(G1(7, hb), G1(6, hb), G1(5, hb), G1(4, hb), G1(3, ha), G1(2, ha), G1(1, ha), G1(0, ha));
#undef G1
        iq1_codes(grid, (ha >> 15) * 0x0f | (hb >> 15) * 0xf0, g, m);
        const int sa = 2 * (int) ((ha >> 12) & 7) + 1, sb = 2 * (int) ((hb >> 12) & 7) + 1;
        sc = scales4(sa, sa, sb, sb);
    }
};
template <> struct Fmt<29> {   // IQ1_M: qs[32], qh[16], scales[8] (3-bit scales; the f16 d in the top nibbles)
    static constexpr int bytes = 56;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* qs = b + 8 * j;
        const uint8_t* qh = b + 32 + 4 * j;
#define G1(k) (long long) iq1s_grid[qs[k] | ((qh[(k) >> 1] << ((k) & 1 ? 4 : 8)) & 0x700)]
        const __m512i grid = _mm512_set_epi64(G1(7), G1(6), G1(5), G1(4), G1(3), G1(2), G1(1), G1(0));
#undef G1
        iq1_codes(grid, _pext_u32(u32(qh), 0x88888888u), g, m);
        const int s = u16(b + 48 + 2 * j);
        sc = scales4(2 * (s & 7) + 1, 2 * ((s >> 3) & 7) + 1, 2 * ((s >> 6) & 7) + 1, 2 * ((s >> 9) & 7) + 1);
    }
    static inline uint16_t d16(const uint8_t* b) {
        return (uint16_t) ((u16(b + 48) >> 12) | ((u16(b + 50) >> 8) & 0x00f0) | ((u16(b + 52) >> 4) & 0x0f00) |
                           (u16(b + 54) & 0xf000));
    }
};


// Sums eight float lanes in the order of ggml's AVX2 hsum.
inline float hsum8_ggml(__m256 x) {
    __m128 s = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

#include "kq_q8f.inl"

// ---- the Q8F rows (q8f.hpp), up to 8 tokens a pass: a 64-value chunk's lanes (the even half in lanes 0-7, the odd
// one in 8-15) times their halves' scales into one accumulator, q8f.cpp's order
// Gets the F32 weight scale of each of a group's eight halves, the format's constant included.
template <int TY> inline __m256 half_d(const uint8_t* b) {
    if constexpr (TY == 20) {
        return _mm256_cvtph_ps(_mm_setr_epi16((short) u16(b), (short) u16(b + 18), (short) u16(b + 36),
                                              (short) u16(b + 54), (short) u16(b + 72), (short) u16(b + 90),
                                              (short) u16(b + 108), (short) u16(b + 126)));
    } else if constexpr (TY == 29) {
        return _mm256_set1_ps(h2f(Fmt<29>::d16(b)) * 0.125f);
    } else {
        return _mm256_set1_ps(h2f(u16(b)) * Fmt<TY>::K);
    }
}
/// An i-quant group (Fmt) as q8f_rows reads a group: KqDec's members.
template <int TY> struct IqDec {
    static constexpr int bytes = Fmt<TY>::bytes;
    static constexpr bool has_min = false;
    const uint8_t* b;
    explicit IqDec(const uint8_t* blk) : b(blk) {}
    __m256 half_d() const { return strata::kernels::cpu::half_d<TY>(b); }
    /// Gets chunk j's weight magnitudes, the mask of its negative weights and the scales of the lanes.
    void decode(int j, __m512i& g, __mmask64& m, __m512i& sc) const { Fmt<TY>::decode(b, j, g, m, sc); }
};
/// A K-quant group as q8f_rows reads a group (unsigned codes: m is left unset and unused).
template <int TY> struct KqDec : KqGroup<TY> {
    using KqGroup<TY>::KqGroup;
    __m256 half_d() const { return _mm256_set1_ps(this->d); }
    void decode(int j, __m512i& g, __mmask64& m, __m512i& sc) const {
        const __m512i q = _mm512_inserti64x4(_mm512_castsi256_si512(this->codes(2 * j)), this->codes(2 * j + 1), 1);
        if constexpr (KqGroup<TY>::has_min) {
            g = q;
        } else {
            g = _mm512_abs_epi8(q);
            m = _mm512_movepi8_mask(q);
        }
        sc = scales4(this->s[4 * j], this->s[4 * j + 1], this->s[4 * j + 2], this->s[4 * j + 3]);
    }
};
template <int TY, int NT>
void q8f_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    using G = std::conditional_t<is_kq(TY), KqDec<TY>, IqDec<TY>>;
    const float* ad[NT];
    const int8_t* aq[NT];
    const int16_t* sums[NT] = {};
    for (int t = 0; t < NT; ++t) {
        ad[t] = (const float*) act[t];
        aq[t] = (const int8_t*) act[t] + n / 8;
    }
    if constexpr (G::has_min)
        kq_sums16<NT>(act, n, sums);
    const __m512i zero = _mm512_setzero_si512();
    __m512i pick[4];   // chunk j: the scales of halves 2j and 2j + 1
    for (int j = 0; j < 4; ++j)
        pick[j] = _mm512_inserti64x4(_mm512_set1_epi32(2 * j), _mm256_set1_epi32(2 * j + 1), 1);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * row_bytes;
        __m512 acc[NT];
        __m256 accm[NT];
        for (int t = 0; t < NT; ++t) {
            acc[t] = _mm512_setzero_ps();
            accm[t] = _mm256_setzero_ps();
        }
        for (int i = 0; i < n / 256; ++i) {
            const uint8_t* blk = row + (size_t) i * G::bytes;
            if (prefetch_ahead > 0) {
                _mm_prefetch((const char*) blk + prefetch_ahead, _MM_HINT_T0);
                _mm_prefetch((const char*) blk + prefetch_ahead + 64, _MM_HINT_T0);
            }
            const G grp(blk);
            const __m256 dv = grp.half_d();
            __m512 s[NT];
            for (int t = 0; t < NT; ++t)
                s[t] = _mm512_castps256_ps512(_mm256_mul_ps(dv, _mm256_loadu_ps(ad[t] + 8 * i)));
            if constexpr (G::has_min)
                for (int t = 0; t < NT; ++t)
                    accm[t] = kq_min_term(grp, ad[t], sums[t], i, accm[t]);
            for (int j = 0; j < 4; ++j) {
                __m512i g, sc;
                __mmask64 m;
                grp.decode(j, g, m, sc);
                for (int t = 0; t < NT; ++t) {
                    __m512i y = _mm512_loadu_si512((const void*) (aq[t] + 256 * i + 64 * j));
                    if constexpr (!G::has_min)
                        y = _mm512_mask_sub_epi8(y, m, zero, y);
                    const __m512i lanes = _mm512_madd_epi16(_mm512_maddubs_epi16(g, y), sc);
                    acc[t] = _mm512_fmadd_ps(_mm512_permutexvar_ps(pick[j], s[t]), _mm512_cvtepi32_ps(lanes), acc[t]);
                }
            }
        }
        for (int t = 0; t < NT; ++t) {
            const __m256 sum = _mm256_add_ps(_mm512_castps512_ps256(acc[t]), _mm512_extractf32x8_ps(acc[t], 1));
            out[t][r] = hsum8_ggml(G::has_min ? _mm256_sub_ps(sum, accm[t]) : sum);
        }
    }
}
template <int TY>
void q8f_rows_nt(int nt, const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0,
                 int r1) {
    for (int t0 = 0; t0 < nt; t0 += 8) {
        switch (nt - t0) {
            case 1: q8f_rows<TY, 1>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 2: q8f_rows<TY, 2>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 3: q8f_rows<TY, 3>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 4: q8f_rows<TY, 4>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 5: q8f_rows<TY, 5>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 6: q8f_rows<TY, 6>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 7: q8f_rows<TY, 7>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            default: q8f_rows<TY, 8>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
        }
    }
}

}  // namespace

static bool has_vpopcnt() {
    static const bool ok = [] {
#if defined(_MSC_VER)
        int r[4];
        __cpuidex(r, 7, 0);
        return ((r[2] >> 14) & 1) != 0;   // AVX512_VPOPCNTDQ
#else
        unsigned a, b, c, d;
        __cpuid_count(7, 0, a, b, c, d);
        return ((c >> 14) & 1u) != 0;
#endif
    }();
    return ok;
}

bool iq512_q8f_ok() noexcept { return has_vpopcnt(); }

void iq512_q8f_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                    float* const* out, int r0, int r1) {
    void (*rows)(int, const uint8_t*, size_t, int, const void* const*, float* const*, int, int) = nullptr;
    switch (type) {
        case 10: rows = q8f_rows_nt<10>; break;
        case 11: rows = q8f_rows_nt<11>; break;
        case 12: rows = q8f_rows_nt<12>; break;
        case 13: rows = q8f_rows_nt<13>; break;
        case 14: rows = q8f_rows_nt<14>; break;
        case 16: rows = q8f_rows_nt<16>; break;
        case 17: rows = q8f_rows_nt<17>; break;
        case 18: rows = q8f_rows_nt<18>; break;
        case 19: rows = q8f_rows_nt<19>; break;
        case 20: rows = q8f_rows_nt<20>; break;
        case 21: rows = q8f_rows_nt<21>; break;
        case 22: rows = q8f_rows_nt<22>; break;
        case 23: rows = q8f_rows_nt<23>; break;
        case 29: rows = q8f_rows_nt<29>; break;
        default: return;
    }
    rows(nt, w, row_bytes, n, act, out, r0, r1);
}

// ---- Q5_0 (6) down rows in 512-bit lanes: two 32-value blocks a vector, the weights of a block pair decoded once for
// every token.  The arithmetic is ggml-cpu's AVX2 dot, order for order: per block the 8 integer lanes (values 4l .. 4l+3 of the
// block, one vpdpbusd lane each), converted, scaled by f16(dx) * f16(dy) and fused into ONE eight-lane float accumulator in block order,
// hsum last: a token's row is ggml-cpu's dot bit for bit.  An odd block count ends on a 256-bit block.  (An IQ4_NL version of the same
// shape measured 5-11% SLOWER than iq4nl256_down_rows on Zen 4 at 2-4 tokens and was dropped.)
namespace {

inline __m512i pair_q8_0(const block_q8_0* a, const block_q8_0* b) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) a->qs)),
                              _mm256_loadu_si256((const __m256i*) b->qs), 1);
}

// 32 signed weights of a Q5_0 block: the nibble (low plane, then high plane) minus 16 where the fifth bit is clear
inline __m256i q50_weights(const block_q5_0* x) {
    const __m128i bits = _mm_loadu_si128((const __m128i*) x->qs);
    const __m128i m4 = _mm_set1_epi8(0x0f);
    const __m256i nib = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(bits, m4)), _mm_and_si128(_mm_srli_epi16(bits, 4), m4), 1);
    uint32_t qh;
    std::memcpy(&qh, x->qh, 4);
    return _mm256_mask_sub_epi8(nib, (__mmask32) ~qh, nib, _mm256_set1_epi8(16));
}

template <int NT>
void qd_rows(const uint8_t* w, size_t row_bytes, int n, const block_q8_0* const* y, float* const* out, int r0, int r1) {
    constexpr size_t kBlk = sizeof(block_q5_0);
    const int nb = n / 32;
    const int pf = prefetch_ahead;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * row_bytes;
        __m256 acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
        int ib = 0;
        for (; ib + 1 < nb; ib += 2) {
            const uint8_t* b0 = row + (size_t) ib * kBlk;
            if (pf > 0) { _mm_prefetch((const char*) b0 + pf, _MM_HINT_T0); _mm_prefetch((const char*) b0 + pf + 64, _MM_HINT_T0); }
            const __m512i wq = _mm512_inserti64x4(_mm512_castsi256_si512(q50_weights((const block_q5_0*) b0)), q50_weights((const block_q5_0*) (b0 + kBlk)), 1);
            const float d0 = h2f(((const block_q5_0*) b0)->d);
            const float d1 = h2f(((const block_q5_0*) (b0 + kBlk))->d);
            const __m512i aw = _mm512_abs_epi8(wq);
            const __mmask64 neg = _mm512_movepi8_mask(wq);
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = pair_q8_0(&y[t][ib], &y[t][ib + 1]);
                const __m512i p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), aw, _mm512_mask_sub_epi8(yv, neg, _mm512_setzero_si512(), yv));
                const __m256 lo = _mm256_cvtepi32_ps(_mm512_castsi512_si256(p));
                const __m256 hi = _mm256_cvtepi32_ps(_mm512_extracti64x4_epi64(p, 1));
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * h2f(y[t][ib].d)), lo, acc[t]);
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d1 * h2f(y[t][ib + 1].d)), hi, acc[t]);
            }
        }
        if (ib < nb) {
            const uint8_t* b0 = row + (size_t) ib * kBlk;
            const __m256i wq = q50_weights((const block_q5_0*) b0);
            const float d0 = h2f(((const block_q5_0*) b0)->d);
            for (int t = 0; t < NT; ++t) {
                const __m256i yv = _mm256_loadu_si256((const __m256i*) y[t][ib].qs);
                const __m256i p = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_abs_epi8(wq), _mm256_sign_epi8(yv, wq));
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * h2f(y[t][ib].d)), _mm256_cvtepi32_ps(p), acc[t]);
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r] = hsum8_ggml(acc[t]);
    }
}

void qd_rows_nt(int nt, const uint8_t* w, size_t row_bytes, int n, const void* const* hq, float* const* out, int r0, int r1) {
    const block_q8_0* y[8];
    for (int t = 0; t < nt; ++t) y[t] = (const block_q8_0*) hq[t];
    switch (nt) {
        case 1: qd_rows<1>(w, row_bytes, n, y, out, r0, r1); break;
        case 2: qd_rows<2>(w, row_bytes, n, y, out, r0, r1); break;
        case 3: qd_rows<3>(w, row_bytes, n, y, out, r0, r1); break;
        case 4: qd_rows<4>(w, row_bytes, n, y, out, r0, r1); break;
        default:
            for (int t0 = 0; t0 < nt; t0 += 4) {
                const int k = nt - t0 < 4 ? nt - t0 : 4;
                qd_rows_nt(k, w, row_bytes, n, hq + t0, out + t0, r0, r1);
            }
    }
}

}  // namespace

void q50_512_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt, float* const* out, int r0, int r1) {
    qd_rows_nt(nt, w, row_bytes, n, hq, out, r0, r1);
}

}  // namespace strata::kernels::cpu
