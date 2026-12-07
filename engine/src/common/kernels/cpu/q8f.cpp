// src/common/kernels/cpu/q8f.cpp - the Q8F activation and the expert rows' scalar form and dispatch (q8f.hpp).  The
// vector forms are in iq_avx2.cpp and iq_avx512.cpp.
//
// Every form sums in the same order, so they give the same bits: a 32-value half's integer weights times its int8
// activations, four products a lane (eight lanes, each times the scale of its 16 values), times (the half's weight
// scale x its activation scale) into one of 16 F32 accumulators (lane, even or odd half) by FMA, block after block.
// The K-quants with a min (Q2_K, Q4_K, Q5_K) add the min term of each half into a third set of eight accumulators,
// lane = half: (dmin x the activation scale) times (the mins times the sums of the activation's int8 values of their
// 16 values) by FMA.  Then the two halves' lanes are added, the min lanes subtracted and the eight lanes summed as
// ggml's AVX2 hsum does.
#include "strata/common/kernels/cpu/q8f.hpp"

#include "strata/common/kernels/cpu/expert_layout.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include "strata/common/kernels/cpu/iq_avx2.hpp"
#include "strata/common/kernels/cpu/iq_avx512.hpp"
#define Q8F_X86 1
#endif

namespace strata::kernels::cpu {
namespace {

uint16_t u16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}
uint32_t u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
float h2f(uint16_t h) {   // exact, subnormals included
    const int e = (h >> 10) & 31, m = h & 1023;
    const float f = e == 0 ? std::ldexp((float) m, -24) : std::ldexp((float) (1024 + m), e - 25);
    return h >> 15 ? -f : f;
}

/// Bytes of a 256-value group of a type's blocks (IQ4_NL: eight 32-value blocks).
size_t group_bytes(int type) {
    switch (type) {
        case 10: return 84;
        case 11: return 110;
        case 12: return 144;
        case 13: return 176;
        case 14: return 210;
        case 16: return 66;
        case 17: return 74;
        case 18: return 98;
        case 19: return 50;
        case 20: return 144;
        case 21: return 110;
        case 22: return 82;
        case 23: return 136;
        case 29: return 56;
        default: return 0;
    }
}

/// Whether a type's weights subtract a min (Q2_K, Q4_K, Q5_K).
bool has_min(int type) { return type == 10 || type == 12 || type == 13; }

/// A 32-value half of a group as signed integer weights; weight v's value is w[v] times s0 (v < 16) or s1 (v >= 16)
/// times the half's F32 scale d, minus dmin times m0 (v < 16) or m1 (v >= 16) where has_min(type).  ggml's
/// dequantize_row_* with the scales kept apart.
struct Half {
    int8_t w[32];
    int s0, s1;
    float d;
    int m0 = 0, m1 = 0;
    float dmin = 0.0f;
};
/// Gets the 6-bit scale and min of 32-value sub-block j of a Q4_K / Q5_K group (ggml's get_scale_min_k4).
void scale_min_k4(const uint8_t* q, int j, int& sc, int& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}
/// Gets 16-value scale k of a Q3_K group from its 12 scale bytes q: a signed 6-bit value.
int scale_q3k(const uint8_t* q, int k) {
    return ((k < 8 ? q[k] & 15 : q[k - 8] >> 4) | (((q[8 + (k & 3)] >> (2 * (k >> 2))) & 3) << 4)) - 32;
}
void decode_half(int type, const uint8_t* b, int h, Half& o) {
    const auto signed_grid = [&](const uint8_t* g, int at, int n, uint8_t signs) {   // n grid bytes, signs from bit 0
        for (int j = 0; j < n; ++j)
            o.w[at + j] = (int8_t) ((signs >> j) & 1 ? -g[j] : g[j]);
    };
    const auto iq1_codes = [&](uint32_t index, int at, int delta) {   // ggml's (grid + delta) x 8
        const int8_t* g = (const int8_t*) &iq1s_grid[index];
        for (int j = 0; j < 8; ++j)
            o.w[at + j] = (int8_t) (8 * g[j] + delta);
    };
    const auto nl_codes = [&](const uint8_t* qs) {
        for (int j = 0; j < 16; ++j) {
            o.w[j] = kvalues_iq4nl[qs[j] & 15];
            o.w[j + 16] = kvalues_iq4nl[qs[j] >> 4];
        }
    };
    switch (type) {
        case 16: {   // IQ2_XXS: d, qs[32] u16
            const uint32_t a0 = u32(b + 2 + 8 * h), a1 = u32(b + 6 + 8 * h);
            for (int l = 0; l < 4; ++l)
                signed_grid((const uint8_t*) &iq2xxs_grid[(a0 >> (8 * l)) & 255], 8 * l, 8,
                            ksigns_iq2xs[(a1 >> (7 * l)) & 127]);
            o.s0 = o.s1 = 2 * (int) (a1 >> 28) + 1;
            o.d = h2f(u16(b)) * 0.125f;
            break;
        }
        case 17: {   // IQ2_XS: d, qs[32] u16 (9-bit grid index, 7-bit sign index), scales[8]
            for (int l = 0; l < 4; ++l) {
                const uint16_t v = u16(b + 2 + 8 * h + 2 * l);
                signed_grid((const uint8_t*) &iq2xs_grid[v & 511], 8 * l, 8, ksigns_iq2xs[v >> 9]);
            }
            o.s0 = 2 * (b[66 + h] & 15) + 1;
            o.s1 = 2 * (b[66 + h] >> 4) + 1;
            o.d = h2f(u16(b)) * 0.125f;
            break;
        }
        case 22: {   // IQ2_S: d, qs[32] grid bytes, signs[32], qh[8], scales[8]
            for (int l = 0; l < 4; ++l)
                signed_grid((const uint8_t*) &iq2s_grid[b[2 + 4 * h + l] | ((b[66 + h] << (8 - 2 * l)) & 0x300)],
                            8 * l, 8, b[34 + 4 * h + l]);
            o.s0 = 2 * (b[74 + h] & 15) + 1;
            o.s1 = 2 * (b[74 + h] >> 4) + 1;
            o.d = h2f(u16(b)) * 0.125f;
            break;
        }
        case 18: {   // IQ3_XXS: d, qs[64] grid bytes, 8 x u32 (4 x 7-bit sign index, 4-bit scale)
            const uint8_t* q = b + 2 + 8 * h;
            const uint32_t aux = u32(b + 66 + 4 * h);
            for (int l = 0; l < 4; ++l) {
                const uint8_t sg = ksigns_iq2xs[(aux >> (7 * l)) & 127];
                signed_grid((const uint8_t*) &iq3xxs_grid[q[2 * l]], 8 * l, 4, sg);
                signed_grid((const uint8_t*) &iq3xxs_grid[q[2 * l + 1]], 8 * l + 4, 4, (uint8_t) (sg >> 4));
            }
            o.s0 = o.s1 = 2 * (int) (aux >> 28) + 1;
            o.d = h2f(u16(b)) * 0.25f;
            break;
        }
        case 21: {   // IQ3_S: d, qs[64], qh[8], signs[32], scales[4]
            const uint8_t* q = b + 2 + 8 * h;
            const int qh = b[66 + h];
            for (int l = 0; l < 4; ++l) {
                const uint8_t sg = b[74 + 4 * h + l];
                signed_grid((const uint8_t*) &iq3s_grid[q[2 * l] | ((qh << (8 - 2 * l)) & 256)], 8 * l, 4, sg);
                signed_grid((const uint8_t*) &iq3s_grid[q[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)], 8 * l + 4, 4,
                            (uint8_t) (sg >> 4));
            }
            o.s0 = o.s1 = 2 * ((b[106 + h / 2] >> (4 * (h & 1))) & 15) + 1;
            o.d = h2f(u16(b));
            break;
        }
        case 23: {   // IQ4_XS: d, scales_h u16, scales_l[4], qs[128]: a signed 6-bit scale a half
            nl_codes(b + 8 + 16 * h);
            o.s0 = o.s1 = (((b[4 + h / 2] >> (4 * (h & 1))) & 15) | (((u16(b + 2) >> (2 * h)) & 3) << 4)) - 32;
            o.d = h2f(u16(b));
            break;
        }
        case 20:   // IQ4_NL: blocks of 32 values {d, qs[16]}
            nl_codes(b + 18 * h + 2);
            o.s0 = o.s1 = 1;
            o.d = h2f(u16(b + 18 * h));
            break;
        case 19: {   // IQ1_S: d, qs[32], qh[8] u16 (3 high index bits a group, 3-bit scale, the delta's sign)
            const uint16_t qh = u16(b + 34 + 2 * h);
            for (int l = 0; l < 4; ++l)
                iq1_codes(b[2 + 4 * h + l] | (((qh >> (3 * l)) & 7u) << 8), 8 * l, qh & 0x8000 ? -1 : 1);
            o.s0 = o.s1 = 2 * ((qh >> 12) & 7) + 1;
            o.d = h2f(u16(b)) * 0.125f;
            break;
        }
        case 29: {   // IQ1_M: qs[32], qh[16], scales[8] (3-bit scales; the F16 d in the top nibbles of its four u16)
            const uint8_t* qs = b + 4 * h;
            const int qh0 = b[32 + 2 * h], qh1 = b[33 + 2 * h];
            iq1_codes(qs[0] | ((qh0 << 8) & 0x700), 0, qh0 & 0x08 ? -1 : 1);
            iq1_codes(qs[1] | ((qh0 << 4) & 0x700), 8, qh0 & 0x80 ? -1 : 1);
            iq1_codes(qs[2] | ((qh1 << 8) & 0x700), 16, qh1 & 0x08 ? -1 : 1);
            iq1_codes(qs[3] | ((qh1 << 4) & 0x700), 24, qh1 & 0x80 ? -1 : 1);
            const int sc = u16(b + 48 + 2 * (h / 2)), sh = 6 * (h & 1);
            o.s0 = 2 * ((sc >> sh) & 7) + 1;
            o.s1 = 2 * ((sc >> (sh + 3)) & 7) + 1;
            const uint16_t d16 = (uint16_t) ((u16(b + 48) >> 12) | ((u16(b + 50) >> 8) & 0x00f0) |
                                             ((u16(b + 52) >> 4) & 0x0f00) | (u16(b + 54) & 0xf000));
            o.d = h2f(d16) * 0.125f;
            break;
        }
        case 12:     // Q4_K: d, dmin, scales[12], qs[128]: half h the low (even h) or high nibbles of qs[32 (h / 2) ..]
        case 13: {   // Q5_K: d, dmin, scales[12], qh[32], qs[128]: the same nibbles plus bit h of qh[v] as 16
            const uint8_t* qs = b + (type == 12 ? 16 : 48) + 32 * (h / 2);
            for (int v = 0; v < 32; ++v)
                o.w[v] = (int8_t) (((qs[v] >> (4 * (h & 1))) & 15) | (type == 13 ? ((b[16 + v] >> h) & 1) << 4 : 0));
            scale_min_k4(b + 4, h, o.s0, o.m0);
            o.s1 = o.s0;
            o.m1 = o.m0;
            o.d = h2f(u16(b));
            o.dmin = h2f(u16(b + 2));
            break;
        }
        case 14: {   // Q6_K: ql[128], qh[64], scales int8[16], d: half 4n + k = 6-bit codes - 32 (ql at 64n, qh 32n)
            const int n = h / 4, k = h & 3;
            for (int v = 0; v < 32; ++v)
                o.w[v] = (int8_t) ((((b[64 * n + 32 * (k & 1) + v] >> (4 * (k >> 1))) & 15) |
                                    (((b[128 + 32 * n + v] >> (2 * k)) & 3) << 4)) - 32);
            o.s0 = (int8_t) b[192 + 2 * h];
            o.s1 = (int8_t) b[193 + 2 * h];
            o.d = h2f(u16(b + 208));
            break;
        }
        case 10:     // Q2_K: scales[16] (scale | min << 4), qs[64], d, dmin: half 4n + k = bits 2k of qs[16 + 32n ..]
        case 11: {   // Q3_K: hmask[32], qs[64], scales[12], d: the same 2 bits, minus 4 where hmask[v] bit 4n + k is 0
            const int n = h / 4, k = h & 3;
            const uint8_t* qs = b + (type == 10 ? 16 : 32) + 32 * n;
            for (int v = 0; v < 32; ++v)
                o.w[v] = (int8_t) (((qs[v] >> (2 * k)) & 3) - (type == 11 && !((b[v] >> (4 * n + k)) & 1) ? 4 : 0));
            if (type == 10) {
                o.s0 = b[2 * h] & 15;
                o.s1 = b[2 * h + 1] & 15;
                o.m0 = b[2 * h] >> 4;
                o.m1 = b[2 * h + 1] >> 4;
                o.d = h2f(u16(b + 80));
                o.dmin = h2f(u16(b + 82));
            } else {
                o.s0 = scale_q3k(b + 96, 2 * h);
                o.s1 = scale_q3k(b + 96, 2 * h + 1);
                o.d = h2f(u16(b + 108));
            }
            break;
        }
        default: break;
    }
}

void rows_scalar(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                 float* const* out, int r0, int r1) {
    const size_t gb = group_bytes(type);
    const bool mins = has_min(type);
    for (int r = r0; r < r1; ++r)
        for (int t = 0; t < nt; ++t) {
            const float* ad = (const float*) act[t];
            const int8_t* aq = (const int8_t*) act[t] + n / 8;
            float acc[2][8] = {}, accm[8] = {};
            for (int i = 0; i < n / 256; ++i)
                for (int h = 0; h < 8; ++h) {
                    Half hv;
                    decode_half(type, w + (size_t) r * row_bytes + (size_t) i * gb, h, hv);
                    const float s = hv.d * ad[8 * i + h];
                    const int8_t* q = aq + 256 * i + 32 * h;
                    for (int m = 0; m < 8; ++m) {
                        int lane = 0;
                        for (int v = 4 * m; v < 4 * m + 4; ++v)
                            lane += hv.w[v] * q[v];
                        acc[h & 1][m] = std::fma(s, (float) (lane * (m < 4 ? hv.s0 : hv.s1)), acc[h & 1][m]);
                    }
                    if (mins) {
                        int y0 = 0, y1 = 0;
                        for (int v = 0; v < 16; ++v) {
                            y0 += q[v];
                            y1 += q[v + 16];
                        }
                        accm[h] = std::fma(hv.dmin * ad[8 * i + h], (float) (hv.m0 * y0 + hv.m1 * y1), accm[h]);
                    }
                }
            float s8[8];
            for (int m = 0; m < 8; ++m)
                s8[m] = mins ? (acc[0][m] + acc[1][m]) - accm[m] : acc[0][m] + acc[1][m];
            float s4[4];
            for (int m = 0; m < 4; ++m)
                s4[m] = s8[m] + s8[m + 4];
            out[t][r] = (s4[0] + s4[2]) + (s4[1] + s4[3]);
        }
}

}  // namespace

void q8f_quant(const float* x, int n, void* act) {
#if defined(Q8F_X86)
    if (cpu_avx2_ok())
        return q8f_quant_avx2(x, n, act);
#endif
    float* d = (float*) act;
    int8_t* q = (int8_t*) act + n / 8;
    for (int b = 0; b < n / 32; ++b)
        d[b] = q8f_round32(x + 32 * b, q + 32 * b);
}

void q8f_quant_q8_1(const float* x, int n, void* act) {
#if defined(Q8F_X86)
    if (cpu_avx2_ok())
        return q8f_quant_q8_1_avx2(x, n, act);
#endif
    float* d = (float*) act;
    int8_t* q = (int8_t*) act + n / 8;
    for (int b = 0; b < n / 32; ++b)
        d[b] = q8f_round32_q8_1(x + 32 * b, q + 32 * b);
}

float q8f_round32_q8_1(const float* x, int8_t* q) {
    float am = 0.0f;
    for (int j = 0; j < 32; ++j)
        am = std::max(am, std::fabs(x[j]));
    const float sc = std::min(am / 127.0f, 65504.0f);
    for (int j = 0; j < 32; ++j)
        q[j] = sc > 0.0f ? (int8_t) std::clamp(std::round(x[j] / sc), -127.0f, 127.0f) : (int8_t) 0;
    return ggml_fp16_to_fp32(ggml_fp32_to_fp16(sc));
}

bool q8f_supported(int type) noexcept { return group_bytes(type) != 0; }

bool q8f_isa_ok(Q8fIsa isa) noexcept {
    switch (isa) {
        case Q8fIsa::scalar: return true;
#if defined(Q8F_X86)
        case Q8fIsa::avx2: return cpu_avx2_ok();
        case Q8fIsa::avx512: return cpu_avx512_ok() && iq512_q8f_ok();
#endif
        default: return false;
    }
}

void q8f_rows_isa(Q8fIsa isa, int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                  float* const* out, int r0, int r1) {
    switch (isa) {
#if defined(Q8F_X86)
        case Q8fIsa::avx512: return iq512_q8f_rows(type, w, row_bytes, n, act, nt, out, r0, r1);
        case Q8fIsa::avx2: return iq256_q8f_rows(type, w, row_bytes, n, act, nt, out, r0, r1);
#endif
        default: return rows_scalar(type, w, row_bytes, n, act, nt, out, r0, r1);
    }
}

void q8f_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
              float* const* out, int r0, int r1) {
    static const Q8fIsa isa = q8f_isa_ok(Q8fIsa::avx512) ? Q8fIsa::avx512
                              : q8f_isa_ok(Q8fIsa::avx2) ? Q8fIsa::avx2
                                                         : Q8fIsa::scalar;
    // IQ2_XXS takes the AVX2 rows (the same bits): on a Ryzen AI Max+ 395 (Zen 5, clang) they read DeepSeek V4.1's
    // experts (5120 x 2304) from RAM 20-30% faster than the AVX-512 rows at 1-2 tokens and 8 or 15 threads.  Other
    // CPUs and more tokens are unmeasured.
    static const Q8fIsa iq2xxs_isa = isa == Q8fIsa::avx512 && q8f_isa_ok(Q8fIsa::avx2) ? Q8fIsa::avx2 : isa;
    q8f_rows_isa(type == 16 ? iq2xxs_isa : isa, type, w, row_bytes, n, act, nt, out, r0, r1);
}

}  // namespace strata::kernels::cpu
