// src/common/kernels/cpu/iq_q8f.cpp - the Q8F activation and the i-quant rows' scalar form and dispatch
// (iq_q8f.hpp).  The vector forms are in iq_avx2.cpp and iq_avx512.cpp.
//
// Every form sums in the same order, so they give the same bits: a 32-value half's integer weights times its int8
// activations, four products a lane (eight lanes, each times the scale of its 16 values), times (the half's weight
// scale x its activation scale) into one of 16 F32 accumulators (lane, even or odd half) by FMA, block after block;
// then the two halves' lanes added and the eight lanes summed as ggml's AVX2 hsum does.
#include "strata/common/kernels/cpu/iq_q8f.hpp"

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

/// A 32-value half of a group as signed integer weights; weight v's value is w[v] times s0 (v < 16) or s1 (v >= 16)
/// times the half's F32 scale d.  ggml's dequantize_row_* with the scales kept apart.
struct Half {
    int8_t w[32];
    int s0, s1;
    float d;
};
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
        default: break;
    }
}

void rows_scalar(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                 float* const* out, int r0, int r1) {
    const size_t gb = group_bytes(type);
    for (int r = r0; r < r1; ++r)
        for (int t = 0; t < nt; ++t) {
            const float* ad = (const float*) act[t];
            const int8_t* aq = (const int8_t*) act[t] + n / 8;
            float acc[2][8] = {};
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
                }
            float s8[8];
            for (int m = 0; m < 8; ++m)
                s8[m] = acc[0][m] + acc[1][m];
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
    float* d = (float*) act;
    int8_t* q = (int8_t*) act + n / 8;
    for (int b = 0; b < n / 32; ++b, x += 32) {
        float am = 0.0f;
        for (int j = 0; j < 32; ++j)
            am = std::max(am, std::fabs(x[j]));
        const float sc = std::min(am / 127.0f, 65504.0f);
        for (int j = 0; j < 32; ++j)
            q[32 * b + j] = am == 0.0f ? (int8_t) 0
                                      : (int8_t) std::clamp(std::round(x[j] / sc), -127.0f, 127.0f);
        d[b] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(sc));
    }
}

bool iq_q8f_supported(int type) noexcept { return group_bytes(type) != 0; }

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

void iq_q8f_rows_isa(Q8fIsa isa, int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                     float* const* out, int r0, int r1) {
    switch (isa) {
#if defined(Q8F_X86)
        case Q8fIsa::avx512: return iq512_q8f_rows(type, w, row_bytes, n, act, nt, out, r0, r1);
        case Q8fIsa::avx2: return iq256_q8f_rows(type, w, row_bytes, n, act, nt, out, r0, r1);
#endif
        default: return rows_scalar(type, w, row_bytes, n, act, nt, out, r0, r1);
    }
}

void iq_q8f_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                 float* const* out, int r0, int r1) {
    static const Q8fIsa isa = q8f_isa_ok(Q8fIsa::avx512) ? Q8fIsa::avx512
                              : q8f_isa_ok(Q8fIsa::avx2) ? Q8fIsa::avx2
                                                         : Q8fIsa::scalar;
    iq_q8f_rows_isa(isa, type, w, row_bytes, n, act, nt, out, r0, r1);
}

}  // namespace strata::kernels::cpu
