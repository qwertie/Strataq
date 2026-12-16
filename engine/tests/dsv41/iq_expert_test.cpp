// Strata. The i-quant routed experts of the DeepSeek-V4.1 path (ds4_iq.cu on the device, ds4_iq_cpu.cpp on the CPU lane)
// against ggml's own decode of the same bytes plus a double reference: the token path (gate/up, down), the window path
// (grouped entries), the prompt sets (gate/up and down), and the CPU lane on the same experts.  Random legal blocks: any
// bit pattern with a sane F16 scale is one.  This is the H2 gate for a new type (IQ2_XS first): the kernel's integer sums
// must equal ggml's weights times the same activations.
//   iq_expert_test [--type 16,17,18,21,22,23,29] [--down T] [--shape n_embd,n_ff] [--seed N] [--bench]
//       (--down: the down experts' type for every --type, which then is gate / up's; default: the same)
//   iq_expert_test [--as T] --real <pack folder> <layer> <expert,expert,..> [x.f32]   a pack's experts (requantized
//       to ggml type T) against a float reference
#include "../../src/models/deepseekv41/ds4_gguf_cpu.hpp"
#include "../../src/models/deepseekv41/ds4_iq.cuh"

#include "strata/models/deepseekv41/hip_or_cuda.h"   // HIP names on a HIP build, the CUDA runtime otherwise

#include "strata/common/artifact/tensor_directory.hpp"

#include "ggml-cpu.h"   // ggml_get_type_traits_cpu(type)->vec_dot_type: the activation type of ggml's dot
#include "ggml.h"   // ggml_get_type_traits(type)->to_float: ggml's decode of the same blocks

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace iq = strata::ds4::gguf::iq;
namespace gg = strata::ds4::gguf;
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("HIP error %s at %d\n", hipGetErrorString(e_), __LINE__); std::exit(2); } } while (0)

template <typename T> static T* up(const std::vector<T>& v) {
    T* d; CK(hipMalloc(&d, std::max<size_t>(1, v.size() * sizeof(T)))); CK(hipMemcpy(d, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice)); return d;
}
template <typename T> static std::vector<T> down_(const T* d, size_t n) {
    std::vector<T> v(n); CK(hipMemcpy(v.data(), d, n * sizeof(T), hipMemcpyDeviceToHost)); return v;
}
static float h2f(uint16_t h) {   // exact, subnormals, infinities and NaN included
    const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    float f = e == 0 ? std::ldexp((float) m, -24) : std::ldexp(1.0f + m / 1024.0f, e - 15);
    if (e == 31)
        f = m ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    return s ? -f : f;
}
static uint16_t f2h(float f) {   // round to nearest even, normal range
    uint32_t u; std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u; int e = (int) ((u >> 23) & 0xff) - 127 + 15; uint32_t m = u & 0x7fffffu;
    uint32_t hm = m >> 13; const uint32_t rem = m & 0x1fffu;
    uint32_t v = ((uint32_t) e << 10) | hm;
    if (rem > 0x1000u || (rem == 0x1000u && (v & 1))) ++v;
    return (uint16_t) (s | v);
}

struct Q8 { std::vector<int8_t> q; std::vector<float> d; std::vector<float> xhat; };
// the engine's q8_quant: sc = max|x| / 127 per 32, q = round-half-even(x / sc)
static Q8 quant(const float* x, int k) {
    Q8 r; r.q.resize(k); r.d.resize(k / 32); r.xhat.resize(k);
    for (int b = 0; b < k / 32; ++b) {
        float am = 0; for (int j = 0; j < 32; ++j) am = std::max(am, std::fabs(x[b * 32 + j]));
        const float sc = am / 127.0f; r.d[b] = sc;
        for (int j = 0; j < 32; ++j) { const int q = am > 0 ? (int) std::nearbyint(x[b * 32 + j] / sc) : 0; r.q[b * 32 + j] = (int8_t) q; r.xhat[b * 32 + j] = (float) q * sc; }
    }
    return r;
}
static double swiglu(double g, double u, double lim) {
    if (lim > 0) { g = std::min(g, lim); u = std::min(std::max(u, -lim), lim); }
    return g / (1.0 + std::exp(-g)) * u;
}
static double dotd(const float* w, const float* x, int k, double* sabs = nullptr) {
    double s = 0, sa = 0; for (int i = 0; i < k; ++i) { const double t = (double) w[i] * x[i]; s += t; sa += std::fabs(t); } if (sabs) *sabs = sa; return s;
}
// an activation buffer of the CPU lane (Q8F, or a ggml type: Q8_K for the K-quant rows) decoded
static std::vector<float> act_values(int type, const void* act, int k) {
    std::vector<float> v((size_t) k);
    if (type == gg::kActQ8F) {   // k / 32 F32 scales, then k int8
        const float* d = (const float*) act;
        const int8_t* q = (const int8_t*) act + k / 8;
        for (int i = 0; i < k; ++i) v[(size_t) i] = d[i / 32] * (float) q[i];
        return v;
    }
    if (type == 15) {   // Q8_K: float d, int8 qs[256], int16 bsums[16] - no to_float (an intermediate type)
        const int nb = k / 256;
        const size_t bs = ggml_row_size((ggml_type) type, k) / (size_t) nb;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = (const uint8_t*) act + (size_t) b * bs;
            float d; std::memcpy(&d, p, 4);
            const int8_t* qs = (const int8_t*) (p + 4);
            for (int j = 0; j < 256; ++j) v[(size_t) b * 256 + j] = d * (float) qs[j];
        }
        return v;
    }
    const ggml_type_traits* t = ggml_get_type_traits((ggml_type) type);
    if (t == nullptr || t->to_float == nullptr) { std::printf("no to_float for activation type %d\n", type); std::exit(2); }
    t->to_float(act, v.data(), k);
    return v;
}

struct Mat { std::vector<uint8_t> bytes; std::vector<float> w; int rows = 0, k = 0; };
// Where a block keeps its F16 scales (ggml-common.h): d first for most types (and the min after it for Q4_K and Q5_K),
// but Q2_K ends with d and dmin, and Q3_K and Q6_K end with d.  Random bytes there would make NaN or huge weights.
static std::vector<int> get_f16_scale_offsets(int type, int bb) {
    switch (type) {
        case 10: return {bb - 4, bb - 2};   // Q2_K: scales[16], qs[64], d, dmin
        case 11: case 14: return {bb - 2};  // Q3_K: hmask, qs, scales[12], d; Q6_K: ql, qh, scales[16], d
        case 12: case 13: return {0, 2};    // Q4_K, Q5_K: d, dmin, ...
        default: return {0};
    }
}
// An MXFP4 block's scale byte (E8M0, 2^(e - 127)) from a random F16 scale d: 2^-7 .. 2^-3, weights up to 0.75 (its
// codes are the E2M1 values, up to 6).  Random bytes there would make huge weights or zeros.
static uint8_t get_mxfp4_scale(uint16_t d) { return (uint8_t) (120 + d % 5); }
// Puts the F16 scale d into block p of a type that keeps no F16 d at the block's start (IQ1_M: the top nibbles of its
// four u16 scales; MXFP4: an E8M0 byte).  False for any other type, whose d the caller places.
static bool try_put_odd_scale(int type, uint8_t* p, uint16_t d) {
    if (type == 29) {
        p[49] = (uint8_t) ((p[49] & 0x0f) | ((d & 0x000f) << 4));
        p[51] = (uint8_t) ((p[51] & 0x0f) | (d & 0x00f0));
        p[53] = (uint8_t) ((p[53] & 0x0f) | ((d & 0x0f00) >> 4));
        p[55] = (uint8_t) ((p[55] & 0x0f) | ((d & 0xf000) >> 8));
        return true;
    }
    if (type == iq::kMXFP4) {
        p[0] = get_mxfp4_scale(d);
        return true;
    }
    return false;
}
// worst = max(worst, v), but a NaN (in a result or the reference) stays: std::max would drop it, and a check pass
static void keep_worst(double& worst, double v) {
    if (std::isnan(worst))
        return;
    if (!(v <= worst))
        worst = v;
}
// random legal blocks of `type` for a rows x k matrix, decoded by ggml itself
static Mat make_mat(std::mt19937_64& rng, int type, int rows, int k) {
    Mat m; m.rows = rows; m.k = k;
    const int bv = iq::block_values(type), bb = iq::block_bytes(type);
    const size_t nblk = (size_t) rows * (k / bv);
    m.bytes.resize(nblk * (size_t) bb);
    for (auto& b : m.bytes) b = (uint8_t) rng();
    for (size_t b = 0; b < nblk; ++b) {   // sane F16 scales where the type keeps them (get_f16_scale_offsets)
        const uint16_t d = f2h(0.02f + 0.0002f * (float) (rng() % 600));
        uint8_t* p = &m.bytes[b * (size_t) bb];
        if (!try_put_odd_scale(type, p, d)) {
            for (const int at : get_f16_scale_offsets(type, bb)) {
                const uint16_t v = at == 0 ? d : f2h(0.02f + 0.0002f * (float) (rng() % 600));
                std::memcpy(p + at, &v, 2);
            }
        }
    }
    m.w.resize((size_t) rows * k);
    const ggml_type_traits* tr = ggml_get_type_traits((ggml_type) type);
    if (tr == nullptr || tr->to_float == nullptr) { std::printf("ggml has no to_float for type %d\n", type); std::exit(2); }
    const size_t rb = (size_t) (k / bv) * (size_t) bb;
    for (int r = 0; r < rows; ++r) tr->to_float(&m.bytes[(size_t) r * rb], &m.w[(size_t) r * k], k);
    return m;
}

// one decode token of the DeepSeek shape (n_embd 5120, n_ff 2304, top-6 experts): gate/up + down launches, per-layer time
static void bench(int type) {
    const int E = 5120, FF = 2304, NE = 6;
    const size_t rb_g = iq::row_bytes(type, E), rb_d = iq::row_bytes(type, FF);
    auto al = [](size_t n) { return (n + 255) / 256 * 256; };
    const size_t off[3] = {0, al(FF * rb_g), al(FF * rb_g) * 2}, blob = off[2] + al((size_t) E * rb_d);
    std::mt19937_64 rng(5);
    std::vector<uint8_t> one(blob);
    for (auto& b : one) b = (uint8_t) rng();
    std::vector<unsigned long long> plan(NE);
    for (int e = 0; e < NE; ++e) { uint8_t* d; CK(hipMalloc(&d, blob)); CK(hipMemcpy(d, one.data(), blob, hipMemcpyHostToDevice)); plan[e] = (unsigned long long) d; }
    std::vector<int8_t> xq(E, 3), hq((size_t) NE * FF, 3); std::vector<float> xd(E / 32, 0.01f), hd((size_t) NE * FF / 32, 0.01f);
    iq::Args a{};
    a.plan_ptr = up(plan); a.n_embd = E; a.n_ff = FF; a.limit = 10.0f; a.xq = up(xq); a.xd = up(xd); a.hq = up(hq); a.hd = up(hd); a.tg = a.td = type;
    for (int r = 0; r < 3; ++r) a.tr[r] = off[r];
    float *dh, *dp; CK(hipMalloc(&dh, (size_t) NE * FF * 4)); CK(hipMalloc(&dp, (size_t) NE * E * 4)); a.h = dh; a.part = dp;
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    for (int rep = 0; rep < 5; ++rep) { iq::gate_up(a, NE, 1, 0); iq::down(a, NE, 1, 0); }
    CK(hipDeviceSynchronize());
    float ms_gu = 0, ms_dn = 0;
    for (int part = 0; part < 2; ++part) {
        hipEventRecord(e0);
        for (int rep = 0; rep < 100; ++rep) { if (part == 0) iq::gate_up(a, NE, 1, 0); else iq::down(a, NE, 1, 0); }
        hipEventRecord(e1); hipEventSynchronize(e1);
        float ms; hipEventElapsedTime(&ms, e0, e1);
        (part == 0 ? ms_gu : ms_dn) = ms / 100;
    }
    const double bytes = (double) NE * blob;
    std::printf("bench %-7s 6 experts x 40 layers: gate/up %.0f us, down %.0f us, layer %.0f us -> %.0f GB/s, %.2f Tw/s, 40 layers %.1f ms/token\n",
                iq::name(type), ms_gu * 1e3, ms_dn * 1e3, (ms_gu + ms_dn) * 1e3,
                bytes / ((ms_gu + ms_dn) * 1e-3) / 1e9,
                (double) NE * 3 * FF * E / ((ms_gu + ms_dn) * 1e-3) / 1e12, 40.0 * (ms_gu + ms_dn));
}


// the experts' widths of the checks: a small shape by default; DeepSeek V4.1's is 5120,2304 (--shape)
static int g_shape[2] = {512, 256};
static unsigned long long g_seed = 11;

// --dump F / --cmp F: every device output of a run as raw bits, to a file / against one (a kernel change that keeps the sums
// exact and the float order must leave all of them identical)
static FILE* g_dump = nullptr; static FILE* g_cmp = nullptr; static long g_cmp_bad = 0, g_cmp_n = 0;
static void bits(const char* what, int type, const void* p, size_t bytes) {
    if (!g_dump && !g_cmp) return;
    if (g_dump) { std::fwrite(p, 1, bytes, g_dump); return; }
    std::vector<uint8_t> ref(bytes);
    if (std::fread(ref.data(), 1, bytes, g_cmp) != bytes) { std::printf("cmp: golden file too short at %s %s\n", iq::name(type), what); ++g_cmp_bad; return; }
    ++g_cmp_n;
    if (std::memcmp(ref.data(), p, bytes) != 0) {
        size_t bad = 0, first = 0; for (size_t i = 0; i < bytes; ++i) if (ref[i] != ((const uint8_t*) p)[i]) { if (!bad) first = i; ++bad; }
        std::printf("%-7s %-22s BITS DIFFER: %zu of %zu bytes (first at %zu)\n", iq::name(type), what, bad, bytes, first);
        ++g_cmp_bad;
    }
}
// the real shapes (n_embd 5120, n_ff 2304): the plan path (6 groups of one entry) and the grouped path (windows of 3 and 2)
static void real_shape_bits(int type, int dtype) {
    std::mt19937_64 rng(1000 + type);   // (its own stream: the main loop's random experts are the same with or without this)
    const int E = 5120, FF = 2304, NG = 2, NEnt = 12;
    const size_t rb_g = iq::row_bytes(type, E), rb_d = iq::row_bytes(dtype, FF);
    auto al = [](size_t n) { return (n + 255) / 256 * 256; };
    const size_t off[3] = {0, al(FF * rb_g), al(FF * rb_g) * 2}, blob = off[2] + al((size_t) E * rb_d);
    std::vector<uint8_t> hb((size_t) NG * blob);
    for (auto& b : hb) b = (uint8_t) rng();
    auto put_scales = [&](int t, uint8_t* at, size_t bytes) {   // sane scales (the same placement as make_mat)
        for (size_t b = 0; b < bytes / (size_t) iq::block_bytes(t); ++b) {
            const uint16_t d = f2h(0.02f + 0.0002f * (float) (rng() % 600));
            uint8_t* p = at + b * (size_t) iq::block_bytes(t);
            if (!try_put_odd_scale(t, p, d))
                std::memcpy(p, &d, 2);
        }
    };
    if (dtype == type) {
        put_scales(type, hb.data(), hb.size());   // (one type: the bytes as before, so an older --dump still compares)
    } else {
        for (int g = 0; g < NG; ++g) {
            put_scales(type, &hb[(size_t) g * blob], off[2]);
            put_scales(dtype, &hb[(size_t) g * blob + off[2]], blob - off[2]);
        }
    }
    uint8_t* dblob = up(hb);
    std::vector<int8_t> xq(2 * E), hq((size_t) NEnt * FF); std::vector<float> xd(2 * E / 32), hd((size_t) NEnt * FF / 32);
    for (auto& v : xq) v = (int8_t) ((int) (rng() % 255) - 127);
    for (auto& v : hq) v = (int8_t) ((int) (rng() % 255) - 127);
    for (auto& v : xd) v = 0.002f + 0.0001f * (float) (rng() % 100);
    for (auto& v : hd) v = 0.002f + 0.0001f * (float) (rng() % 100);
    iq::Args a{};
    a.n_embd = E; a.n_ff = FF; a.limit = 10.0f; a.xq = up(xq); a.xd = up(xd); a.hq = up(hq); a.hd = up(hd); a.tg = type; a.td = dtype;
    for (int r = 0; r < 3; ++r) a.tr[r] = off[r];
    float *dh, *dp; CK(hipMalloc(&dh, (size_t) NEnt * FF * 4)); CK(hipMalloc(&dp, (size_t) NEnt * E * 4)); a.h = dh; a.part = dp;
    std::vector<unsigned long long> plan = {(unsigned long long) dblob, (unsigned long long) (dblob + blob), 0ull, (unsigned long long) dblob};
    a.plan_ptr = up(plan);
    CK(hipMemset(dh, 0, (size_t) NEnt * FF * 4)); CK(hipMemset(dp, 0, (size_t) NEnt * E * 4));
    if (!iq::gate_up(a, 4, 1, 0) || !iq::down(a, 4, 1, 0)) { std::printf("real shape: refused\n"); return; }
    CK(hipDeviceSynchronize());
    { auto h = down_(dh, (size_t) NEnt * FF); bits("real plan h", type, h.data(), h.size() * 4); auto p = down_(dp, (size_t) NEnt * E); bits("real plan part", type, p.data(), p.size() * 4); }
    std::vector<unsigned long long> gp = {(unsigned long long) dblob, (unsigned long long) (dblob + blob)};
    std::vector<int> gs = {0, 3, 5}, ge = {0, 1, 2, 3, 4}, ng = {NG};
    a.plan_ptr = nullptr; a.grp_ptr = up(gp); a.grp_start = up(gs); a.grp_ent = up(ge); a.n_groups = up(ng);
    CK(hipMemset(dh, 0, (size_t) NEnt * FF * 4)); CK(hipMemset(dp, 0, (size_t) NEnt * E * 4));
    if (!iq::gate_up(a, NG, 3, 0) || !iq::down(a, NG, 3, 0)) { std::printf("real shape grouped: refused\n"); return; }
    CK(hipDeviceSynchronize());
    { auto h = down_(dh, (size_t) NEnt * FF); bits("real grp h", type, h.data(), h.size() * 4); auto p = down_(dp, (size_t) NEnt * E); bits("real grp part", type, p.data(), p.size() * 4); }
    // more windows: a bound of 7 groups with 3 live (dynamic count), 5/1/3 entries (ne_max 5: the 8-entry kernels), then 9 groups of
    // one entry with 4 live; entries index the h/hq rows, their input row is entry >> 3
    {
        std::vector<unsigned long long> gp2 = {(unsigned long long) dblob, (unsigned long long) (dblob + blob), (unsigned long long) dblob, 0ull, 0ull, 0ull, 0ull, 0ull, 0ull};
        std::vector<int> gs2 = {0, 5, 6, 9, 9, 9, 9, 9, 9, 9}, ge2 = {3, 1, 4, 0, 2, 7, 5, 6, 8, 11, 10, 9}, ng2 = {3};
        a.grp_ptr = up(gp2); a.grp_start = up(gs2); a.grp_ent = up(ge2); a.n_groups = up(ng2);
        CK(hipMemset(dh, 0, (size_t) NEnt * FF * 4)); CK(hipMemset(dp, 0, (size_t) NEnt * E * 4));
        if (!iq::gate_up(a, 7, 5, 0) || !iq::down(a, 7, 5, 0)) { std::printf("real shape window 2: refused\n"); return; }
        CK(hipDeviceSynchronize());
        { auto h = down_(dh, (size_t) NEnt * FF); bits("real win2 h", type, h.data(), h.size() * 4); auto p = down_(dp, (size_t) NEnt * E); bits("real win2 part", type, p.data(), p.size() * 4); }
        std::vector<int> gs3 = {0, 1, 2, 3, 4, 4, 4, 4, 4, 4}, ng3 = {4};
        std::vector<unsigned long long> gp3 = {(unsigned long long) (dblob + blob), (unsigned long long) dblob, (unsigned long long) (dblob + blob), (unsigned long long) dblob, 0ull, 0ull, 0ull, 0ull, 0ull};
        a.grp_ptr = up(gp3); a.grp_start = up(gs3); a.n_groups = up(ng3);
        CK(hipMemset(dh, 0, (size_t) NEnt * FF * 4)); CK(hipMemset(dp, 0, (size_t) NEnt * E * 4));
        if (!iq::gate_up(a, 9, 1, 0) || !iq::down(a, 9, 1, 0)) { std::printf("real shape window 3: refused\n"); return; }
        CK(hipDeviceSynchronize());
        { auto h = down_(dh, (size_t) NEnt * FF); bits("real win3 h", type, h.data(), h.size() * 4); auto p = down_(dp, (size_t) NEnt * E); bits("real win3 part", type, p.data(), p.size() * 4); }
    }
    CK(hipFree(dblob));
}

// the same DeepSeek decode token over a working set far past L2 (>= 640 MiB of distinct expert blobs, rotated launch by launch),
// so the rate is DRAM's, not L2's: gate/up and down timed apart; ne = entries a group (1: the decode token)
static void bench_big(int type, int mib) {
    const int E = 5120, FF = 2304, NE = 6;
    const size_t rb_g = iq::row_bytes(type, E), rb_d = iq::row_bytes(type, FF);
    auto al = [](size_t n) { return (n + 255) / 256 * 256; };
    const size_t off[3] = {0, al(FF * rb_g), al(FF * rb_g) * 2}, blob = off[2] + al((size_t) E * rb_d);
    const int L = std::max(2, (int) (((size_t) mib << 20) / (NE * blob)) + 1);   // layers rotated
    std::mt19937_64 rng(5);
    std::vector<uint8_t> one(blob);
    for (auto& b : one) b = (uint8_t) rng();
    std::vector<unsigned long long> plan((size_t) L * NE);
    for (auto& p : plan) { uint8_t* d; CK(hipMalloc(&d, blob)); CK(hipMemcpy(d, one.data(), blob, hipMemcpyHostToDevice)); p = (unsigned long long) d; }
    const int NW = std::getenv("STRATA_DS4_BENCH_WIN") ? std::max(1, std::min(16, std::atoi(std::getenv("STRATA_DS4_BENCH_WIN")))) : 0;   // window path: NW entries a group
    const int NEN = std::max(1, NW) * NE;   // entries
    std::vector<int8_t> xq((size_t) 8 * E, 3), hq((size_t) NEN * FF, 3); std::vector<float> xd((size_t) 8 * E / 32, 0.01f), hd((size_t) NEN * FF / 32, 0.01f);
    for (size_t i = 0; i < xq.size(); ++i) xq[i] = (int8_t) ((int) (rng() % 255) - 127);
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = (int8_t) ((int) (rng() % 255) - 127);
    if (const char* e = std::getenv("STRATA_DS4_BENCH_ACTIVE")) { const int na = std::atoi(e); for (int l = 0; l < L; ++l) for (int k = na; k < NE; ++k) plan[(size_t) l * NE + k] = 0; }   // (empty plan entries)
    unsigned long long* dplan = up(plan);
    iq::Args a{};
    a.n_embd = E; a.n_ff = FF; a.limit = 10.0f; a.xq = up(xq); a.xd = up(xd); a.hq = up(hq); a.hd = up(hd); a.tg = a.td = type;
    for (int r = 0; r < 3; ++r) a.tr[r] = off[r];
    float *dh, *dp; CK(hipMalloc(&dh, (size_t) NEN * FF * 4)); CK(hipMalloc(&dp, (size_t) NEN * E * 4)); a.h = dh; a.part = dp;
    std::vector<int> gstart(NE + 1), gent(NEN), ngrp(1, NE);
    for (int g = 0; g <= NE; ++g) gstart[g] = g * std::max(1, NW);
    for (int i = 0; i < NEN; ++i) gent[i] = i;
    a.grp_start = up(gstart); a.grp_ent = up(gent); a.n_groups = up(ngrp);
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    double us[2] = {0, 0};
    for (int part = 0; part < 2; ++part) {
        auto run = [&](int reps) {
            hipEventRecord(e0);
            for (int rep = 0; rep < reps; ++rep) {
                if (NW) a.grp_ptr = dplan + (size_t) (rep % L) * NE; else a.plan_ptr = dplan + (size_t) (rep % L) * NE;
                if (part == 0) iq::gate_up(a, NE, std::max(1, NW), 0); else iq::down(a, NE, std::max(1, NW), 0);
            }
            hipEventRecord(e1); hipEventSynchronize(e1);
            float ms; hipEventElapsedTime(&ms, e0, e1);
            return (double) ms;
        };
        double ms = 0; int reps = 2 * L;
        while (ms < 300.0) { ms = run(reps); reps *= 2; }   // warm-up: clocks ramp, ~300 ms
        const int n = std::max(L, (int) (reps / 2 * 40.0 / ms));   // ~40 ms a window
        double best = 1e30;
        for (int w = 0; w < 7; ++w) best = std::min(best, run(n) * 1e3 / n);   // the best of 7 windows (clocks/thermals wander)
        us[part] = best;
    }
    const double bg = (double) NE * (off[2]) , bd = (double) NE * al((size_t) E * rb_d);   // bytes read a launch
    std::printf("big %-7s ws %4.0f MiB: gate/up %6.1f us (%5.0f GB/s)  down %6.1f us (%5.0f GB/s)  layer %6.1f us -> %5.0f GB/s, %.2f Tw/s\n",
                iq::name(type), (double) L * NE * blob / 1048576.0, us[0], bg / us[0] * 1e-3, us[1], bd / us[1] * 1e-3, us[0] + us[1],
                (bg + bd) / (us[0] + us[1]) * 1e-3, (double) NE * 3 * FF * E / ((us[0] + us[1]) * 1e-6) / 1e12);
    for (auto p : plan) if (p) hipFree((void*) p);
}

// the light sets (experts of <= 16 rows: DSpark verify windows, short prompts): n_exp experts of `rows` rows each, gate/up and down
static void bench_light(int type, int nexp, int rows, bool tiles = false) {
    const int E = 5120, FF = 2304;
    const size_t rb_g = iq::row_bytes(type, E), rb_d = iq::row_bytes(type, FF);
    auto al = [](size_t n) { return (n + 255) / 256 * 256; };
    const size_t off[3] = {0, al(FF * rb_g), al(FF * rb_g) * 2}, blob = off[2] + al((size_t) E * rb_d);
    std::mt19937_64 rng(7);
    std::vector<uint8_t> one(blob);
    for (auto& b : one) b = (uint8_t) rng();
    uint8_t* w; CK(hipMalloc(&w, blob * nexp));
    for (int e = 0; e < nexp; ++e) CK(hipMemcpy(w + (size_t) e * blob, one.data(), blob, hipMemcpyHostToDevice));
    const int NR = nexp * rows, T = 8;
    if (tiles && rows <= 16) { std::printf("tiles: rows > 16 only\n"); return; }
    std::vector<int> bounds(nexp + 1), idx(NR);
    for (int e = 0; e <= nexp; ++e) bounds[e] = e * rows;
    for (int i = 0; i < NR; ++i) idx[i] = i % T;
    std::vector<float> x((size_t) T * E);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);
    std::vector<uint16_t> h((size_t) NR * FF, 0x3c00);
    iq::SetArgs q{};
    q.wbase = w; q.stride = blob; for (int r = 0; r < 3; ++r) q.tr[r] = off[r];
    q.bounds = up(bounds); q.row0 = 0; q.max_rows = rows; q.skip_le = 0; q.n_exp = nexp; q.n_embd = E; q.n_ff = FF; q.limit = 7.0f;
    q.tg = q.td = type; q.xf = up(x); q.idx = up(idx); q.ldx = E;
    uint16_t* dh; CK(hipMalloc(&dh, (size_t) NR * FF * 2)); q.h = dh; q.ldo = FF;
    q.xh = up(h);
    float* dy; CK(hipMalloc(&dy, (size_t) NR * E * 4));
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    double us[2] = {0, 0};
    for (int part = 0; part < 2; ++part) {
        auto run = [&](int reps) {
            hipEventRecord(e0);
            for (int rep = 0; rep < reps; ++rep) {
                if (part == 0) { q.h = dh; q.ldo = FF; if (tiles) iq::set_gate_up(q, 0); else iq::light_gate_up(q, 0); }
                else { q.y = dy; q.ldo = E; q.ldx = FF; if (tiles) iq::set_down(q, 0); else iq::light_down(q, 0); }
            }
            hipEventRecord(e1); hipEventSynchronize(e1);
            float ms; hipEventElapsedTime(&ms, e0, e1);
            return (double) ms;
        };
        double ms = 0; int reps = 4;
        while (ms < 200.0) { ms = run(reps); reps *= 2; }
        const int n = std::max(2, (int) (reps / 2 * 40.0 / ms));
        double best = 1e30;
        for (int wnd = 0; wnd < 5; ++wnd) best = std::min(best, run(n) * 1e3 / n);
        us[part] = best;
    }
    const double bytes = (double) nexp * (off[2] + al((size_t) E * rb_d));
    std::printf("%s %-7s %3d experts x %2d rows: gate/up %7.1f us  down %7.1f us  -> %6.0f GB/s of weights, %.2f Tw/s, %.1f TMAC/s\n", tiles ? "tiles" : "light", iq::name(type), nexp, rows,
                us[0], us[1], bytes / ((us[0] + us[1]) * 1e-6) / 1e9, (double) nexp * 3 * FF * E / ((us[0] + us[1]) * 1e-6) / 1e12, (double) NR * 3 * FF * E / ((us[0] + us[1]) * 1e-6) / 1e12);
    hipFree(w);
}

// Checks a pack's experts for --real, as native_expert_parity measures Qwen3.8's: (a) a float
// reference (ggml's decode of the weights, double sums, the activations unrounded), (b) the CPU lane (Q8F where the
// CPU has AVX2: the device's rounding), (c) the device kernels with the activations rounded as the engine's default
// does (per 32), (d) the device fed ggml's Q8_K rounding (one scale per 256 values) and (e) the CPU
// lane's rows on ggml's activations (ggml-cpu's dot over Q8_K, as on a CPU without AVX2).  as_type >= 0 first
// requantizes the experts to that ggml type with ggml's quantizer (no importance matrix): K-quant experts of real
// weights where no pack has them.  Prints each expert's relative L1 error of the down output ("-": the device has no
// expert kernels for the type).
static int check_real_weights(const std::string& pack, int layer, const std::vector<int>& experts, const char* xfile,
                              int as_type) {
    const int E = 5120, FF = 2304, NT = 3;
    const float lim = 10.0f;   // This mode uses DeepSeek V4.1's fixed geometry and SwiGLU clamp.
    std::string model_dir;
    {
        std::ifstream in(pack + "/ds4.txt");
        for (std::string key, rest; in >> key;) {
            if (key == "model_dir")
                in >> std::ws;
            std::getline(in, key == "model_dir" ? model_dir : rest);
        }
    }
    if (!model_dir.empty() && model_dir.back() == '\r')
        model_dir.pop_back();
    strata::artifact::TensorDirectory directory;
    std::string err;
    if (model_dir.empty() || !directory.load(pack + "/tensors.txt", err)) {
        std::printf("cannot load pack: %s\n", model_dir.empty() ? "missing model_dir in ds4.txt" : err.c_str());
        return 2;
    }
    std::vector<float> x((size_t) NT * E);
    if (xfile) {
        std::ifstream in(xfile, std::ios::binary);
        if (!in.read((char*) x.data(), (std::streamsize) (x.size() * 4))) {
            std::printf("cannot read %d x %d floats from %s\n", NT, E, xfile);
            return 2;
        }
    } else {
        std::mt19937_64 rng(11);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& v : x)
            v = nd(rng);
    }
    auto rel = [](const std::vector<float>& a, const std::vector<float>& b) {
        double n = 0, d = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            n += std::fabs((double) a[i] - b[i]);
            d += std::fabs((double) b[i]);
        }
        return n / (d + 1e-30);
    };
    std::printf("layer %d, %s activations, %d tokens%s%s: relative L1 error of the expert's output\n", layer,
                xfile ? xfile : "N(0,1)", NT, as_type >= 0 ? ", requantized to " : "",
                as_type >= 0 ? ggml_type_name((ggml_type) as_type) : "");
    std::printf("expert gate/up  down     cpu-ref   gpu-ref   cpu-gpu   gpuq8k-ref cpu-gpuq8k ggml-ref\n");
    int fails = 0;
    for (size_t ei = 0; ei < experts.size(); ++ei) {
        const strata::artifact::TensorEntry* t[3] = {};
        int types[3] = {-1, -1, -1};
        const int roles[3] = {1, 3, 2};
        const std::string pre = "layers." + std::to_string(layer) + ".ffn.experts." +
                                std::to_string(experts[ei]) + ".w";
        for (int r = 0; r < 3; ++r) {
            const auto it = directory.tensors.find(pre + std::to_string(roles[r]) + ".weight");
            if (it == directory.tensors.end())
                continue;
            t[r] = &it->second;
            std::string type = t[r]->dtype;
            for (char& c : type)
                c = (char) std::tolower((unsigned char) c);
            for (int c = 0; c < GGML_TYPE_COUNT; ++c) {
                const char* name = ggml_type_name((ggml_type) c);
                if (name && type == name)
                    types[r] = c;
            }
        }
        if (!iq::supported(types[0]) || types[1] != types[0] || !iq::supported(types[2])) {
            std::printf("%6d: no i-quant gate, up and down of one gate/up type found\n", experts[ei]);
            ++fails;
            continue;
        }
        std::vector<uint8_t> raw[3];
        for (int r = 0; r < 3; ++r) {
            const int k = r == 2 ? FF : E, rows = r == 2 ? E : FF;
            const std::vector<int64_t> shape = r == 2 ? std::vector<int64_t>{E, FF} :
                                                       std::vector<int64_t>{FF, E};
            if (t[r]->file < 0 || (size_t) t[r]->file >= directory.files.size() ||
                directory.files[t[r]->file].empty() || t[r]->shape != shape ||
                t[r]->bytes != rows * iq::row_bytes(types[r], k)) {
                std::printf("%6d: invalid file, shape or byte count for w%d\n", experts[ei], roles[r]);
                return 2;
            }
            raw[r].resize(t[r]->bytes);
            const std::string path = model_dir + "/" + directory.files[t[r]->file];
            std::ifstream in(path, std::ios::binary);
            if (!in.seekg((std::streamoff) t[r]->off).read((char*) raw[r].data(), (std::streamsize) t[r]->bytes)) {
                std::printf("cannot read %s\n", path.c_str());
                return 2;
            }
            if (as_type >= 0) {   // ggml's decode, then its quantizer
                std::vector<float> f((size_t) rows * k);
                ggml_get_type_traits((ggml_type) types[r])->to_float(raw[r].data(), f.data(), (int64_t) f.size());
                raw[r].assign(rows * ggml_row_size((ggml_type) as_type, k), 0);
                ggml_quantize_chunk((ggml_type) as_type, f.data(), raw[r].data(), 0, rows, k, nullptr);
                types[r] = as_type;
            }
        }
        const int tg = types[0], td = types[2];
        const auto* gate_traits = ggml_get_type_traits((ggml_type) tg);
        const auto* down_traits = ggml_get_type_traits((ggml_type) td);
        if (!gate_traits || !gate_traits->to_float || !down_traits || !down_traits->to_float) {
            std::printf("%6d: no ggml float decoder for gate/up or down\n", experts[ei]);
            ++fails;
            continue;
        }
        const size_t rg = iq::row_bytes(tg, E), rd = iq::row_bytes(td, FF);
        auto al = [](size_t n) { return (n + 255) / 256 * 256; };
        const size_t off[3] = {0, al(raw[0].size()), al(raw[0].size()) + al(raw[1].size())};
        std::vector<uint8_t> blob(off[2] + al(raw[2].size()));
        for (int r = 0; r < 3; ++r)
            std::copy(raw[r].begin(), raw[r].end(), blob.begin() + (std::ptrdiff_t) off[r]);
        // (a) the float reference
        std::vector<float> G((size_t) FF * E), U((size_t) FF * E), D((size_t) E * FF);
        for (int r = 0; r < FF; ++r) {
            gate_traits->to_float(&blob[off[0] + r * rg], &G[(size_t) r * E], E);
            gate_traits->to_float(&blob[off[1] + r * rg], &U[(size_t) r * E], E);
        }
        for (int r = 0; r < E; ++r)
            down_traits->to_float(&blob[off[2] + r * rd], &D[(size_t) r * FF], FF);
        std::vector<float> ref((size_t) NT * E), cpu((size_t) NT * E), gpu((size_t) NT * E), gq8k((size_t) NT * E),
            cq8k((size_t) NT * E);
        for (int k = 0; k < NT; ++k) {
            const float* xk = &x[(size_t) k * E];
            std::vector<float> h(FF);
            for (int r = 0; r < FF; ++r)
                h[r] = (float) swiglu(dotd(&G[(size_t) r * E], xk, E), dotd(&U[(size_t) r * E], xk, E), lim);
            for (int r = 0; r < E; ++r)
                ref[(size_t) k * E + r] = (float) dotd(&D[(size_t) r * FF], h.data(), FF);
        }
        // (b) the CPU lane, (e) its rows on ggml's activation types
        gg::IqCpu fm;
        if (!gg::iq_cpu_fmt(tg, td, E, FF, fm, err)) {
            std::printf("cpu lane: %s\n", err.c_str());
            return 2;
        }
        gg::IqCpu fq = fm;
        fq.gu_act = (int) ggml_get_type_traits_cpu((ggml_type) tg)->vec_dot_type;
        fq.d_act = (int) ggml_get_type_traits_cpu((ggml_type) td)->vec_dot_type;
        fq.act_bytes = ggml_row_size((ggml_type) fq.gu_act, E);
        fq.h_bytes = ggml_row_size((ggml_type) fq.d_act, FF);
        for (auto [f, y] : {std::pair<const gg::IqCpu*, float*>{&fm, cpu.data()}, {&fq, cq8k.data()}})
            for (int k = 0; k < NT; ++k) {
                std::vector<float> h(FF);
                std::vector<uint8_t> xa(f->act_bytes), ha(f->h_bytes);
                float* hp[1] = {h.data()};
                float* yp[1] = {y + (size_t) k * E};
                const void* ap[1] = {xa.data()};
                const void* hap[1] = {ha.data()};
                gg::iq_cpu_quant(f->gu_act, &x[(size_t) k * E], E, xa.data());
                gg::iq_cpu_gate_up(*f, &blob[off[0]], &blob[off[1]], ap, 1, hp, 0, FF, lim);
                gg::iq_cpu_quant(f->d_act, h.data(), FF, ha.data());
                gg::iq_cpu_down(*f, &blob[off[2]], hap, 1, yp, 0, E);
            }
        // (c), (d) the device, given int8 values and a scale per 32 (Q8_K's one scale repeated over its eight 32s)
        uint8_t* dblob = up(blob);
        std::vector<unsigned long long> plan = {(unsigned long long) dblob};
        float *dh, *dp;
        CK(hipMalloc(&dh, FF * 4));
        CK(hipMalloc(&dp, E * 4));
        iq::Args a{};
        a.plan_ptr = up(plan); a.n_embd = E; a.n_ff = FF; a.limit = lim; a.tg = tg; a.td = td; a.h = dh; a.part = dp;
        for (int r = 0; r < 3; ++r)
            a.tr[r] = off[r];
        auto round_for_device = [](bool q8k, const float* v, int k, const int8_t*& dq, const float*& dd) {
            Q8 r = quant(v, k);
            if (q8k) {
                std::vector<uint8_t> b(ggml_row_size(GGML_TYPE_Q8_K, k));
                gg::iq_cpu_quant(GGML_TYPE_Q8_K, v, k, b.data());
                const size_t bs = b.size() / (size_t) (k / 256);   // {float d; int8 qs[256]; int16 bsums[16]}
                for (int i = 0; i < k / 32; ++i)
                    std::memcpy(&r.d[i], &b[(size_t) (i / 8) * bs], 4);
                for (int i = 0; i < k; ++i)
                    r.q[i] = (int8_t) b[(size_t) (i / 256) * bs + 4 + i % 256];
            }
            dq = up(r.q);
            dd = up(r.d);
        };
        bool device = true;   // false: the device has no expert kernels for these types (Q5_K, Q6_K)
        for (bool q8k : {false, true})
            for (int k = 0; k < NT && device; ++k) {
                round_for_device(q8k, &x[(size_t) k * E], E, a.xq, a.xd);
                device = iq::gate_up(a, 1, 1, 0);
                CK(hipDeviceSynchronize());
                if (device) {
                    round_for_device(q8k, down_(dh, FF).data(), FF, a.hq, a.hd);
                    device = iq::down(a, 1, 1, 0);
                    CK(hipDeviceSynchronize());
                    const std::vector<float> y = down_(dp, E);
                    std::copy(y.begin(), y.end(), (q8k ? gq8k : gpu).begin() + (size_t) k * E);
                    for (const void* p : {(const void*) a.hq, (const void*) a.hd})
                        CK(hipFree((void*) p));
                }
                for (const void* p : {(const void*) a.xq, (const void*) a.xd})
                    CK(hipFree((void*) p));
            }
        for (const void* p : {(const void*) dblob, (const void*) dh, (const void*) dp, (const void*) a.plan_ptr})
            CK(hipFree((void*) p));
        const double dev_err[4] = {rel(gpu, ref), rel(cpu, gpu), rel(gq8k, ref), rel(cpu, gq8k)};
        char dev[4][16] = {"-", "-", "-", "-"};
        for (int c = 0; c < 4 && device; ++c)
            std::snprintf(dev[c], sizeof dev[c], "%.2e", dev_err[c]);
        std::printf("%6d %-7s %-7s  %.2e  %-8s  %-8s  %-8s   %-8s   %.2e\n", experts[ei],
                    ggml_type_name((ggml_type) tg), ggml_type_name((ggml_type) td), rel(cpu, ref), dev[0], dev[1],
                    dev[2], dev[3], rel(cq8k, ref));
    }
    return fails;
}

int main(int argc, char** argv) {
    std::vector<int> types = {16, 17, 22, 18, 21, 23, 29};
    std::vector<int> devs;
    int as_type = -1;   // --as T before --real: requantize the pack's experts to ggml type T
    int down_type = -1;   // --down T: the down experts' type (-1: each --type's own)
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--as" && i + 1 < argc) {
            const char* value = argv[++i];
            const char* end = value + std::strlen(value);
            const auto parsed = std::from_chars(value, end, as_type);
            if (parsed.ec != std::errc{} || parsed.ptr != end || !gg::gg_cpu_type(as_type) ||
                ggml_quantize_requires_imatrix((ggml_type) as_type)) {
                std::fprintf(stderr, "invalid --as type: %s; use a CPU expert type that needs no importance matrix\n",
                             value);
                return 2;
            }
        } else if (std::string(argv[i]) == "--real") {
            if (i + 3 >= argc || i + 5 < argc) {
                std::printf("usage: [--as <ggml type>] --real <pack folder> <layer> <expert,expert,..> [x.f32]\n");
                return 2;
            }
            auto parse_index = [](const char* begin, const char* end, int& value) {
                const auto result = std::from_chars(begin, end, value);
                return result.ec == std::errc{} && result.ptr == end && value >= 0;
            };
            int layer;
            if (!parse_index(argv[i + 2], argv[i + 2] + std::strlen(argv[i + 2]), layer)) {
                std::printf("invalid layer: %s\n", argv[i + 2]);
                return 2;
            }
            std::vector<int> ex;
            for (const char* p = argv[i + 3];;) {
                const char* end = std::strchr(p, ',');
                if (!end)
                    end = p + std::strlen(p);
                int expert;
                if (!parse_index(p, end, expert)) {
                    std::printf("invalid expert list: %s\n", argv[i + 3]);
                    return 2;
                }
                ex.push_back(expert);
                if (!*end)
                    break;
                p = end + 1;
            }
            return check_real_weights(argv[i + 1], layer, ex, i + 4 < argc ? argv[i + 4] : nullptr, as_type);
        } else if (std::string(argv[i]) == "--bench-tiles") {   // [types] [n_exp] [rows list]: the prompt sets' tensor-core tiles
            std::vector<int> bt, rl = {32, 128};
            int nexp = 48;
            if (i + 1 < argc && argv[i + 1][0] != '-') { for (const char* p = argv[++i]; *p;) { bt.push_back(std::atoi(p)); while (*p && *p != ',') ++p; if (*p) ++p; } }
            else bt = types;
            if (i + 1 < argc && argv[i + 1][0] != '-') nexp = std::atoi(argv[++i]);
            if (i + 1 < argc && argv[i + 1][0] != '-') { rl.clear(); for (const char* p = argv[++i]; *p;) { rl.push_back(std::atoi(p)); while (*p && *p != ',') ++p; if (*p) ++p; } }
            for (int t : bt) for (int r : rl) bench_light(t, nexp, r, true);
            return 0;
        } else if (std::string(argv[i]) == "--bench-light") {   // [types] [n_exp] [rows list]
            std::vector<int> bt, rl = {1, 2, 4};
            int nexp = 24;
            if (i + 1 < argc && argv[i + 1][0] != '-') { for (const char* p = argv[++i]; *p;) { bt.push_back(std::atoi(p)); while (*p && *p != ',') ++p; if (*p) ++p; } }
            else bt = types;
            if (i + 1 < argc && argv[i + 1][0] != '-') nexp = std::atoi(argv[++i]);
            if (i + 1 < argc && argv[i + 1][0] != '-') { rl.clear(); for (const char* p = argv[++i]; *p;) { rl.push_back(std::atoi(p)); while (*p && *p != ',') ++p; if (*p) ++p; } }
            for (int t : bt) for (int r : rl) bench_light(t, nexp, r);
            return 0;
        } else if (std::string(argv[i]) == "--bench-big") {   // [types] [MiB]
            std::vector<int> bt; int mib = 640;
            if (i + 1 < argc && argv[i + 1][0] != '-') { for (const char* p = argv[++i]; *p;) { bt.push_back(std::atoi(p)); while (*p && *p != ',') ++p; if (*p) ++p; } }
            else bt = types;
            if (i + 1 < argc && argv[i + 1][0] != '-') mib = std::atoi(argv[++i]);
            for (int t : bt) bench_big(t, mib);
            return 0;
        } else if (std::string(argv[i]) == "--bench") {
            std::vector<int> bt;
            if (i + 1 < argc && argv[i + 1][0] != '-') { for (const char* p = argv[++i]; *p;) { bt.push_back(std::atoi(p)); while (*p && *p != ',') ++p; if (*p) ++p; } }
            else bt = types;
            for (int t : bt) bench(t);
            return 0;
        } else if (std::string(argv[i]) == "--devices" && i + 1 < argc) {   // every check on each device in turn, in this process;
            devs.clear(); for (const char* p = argv[++i]; *p;) { devs.push_back(std::atoi(p)); while (*p && *p != ',') ++p; if (*p) ++p; }   // the later ones bit-compared to the first
        } else if (std::string(argv[i]) == "--dump" && i + 1 < argc) {
            g_dump = std::fopen(argv[++i], "wb"); if (!g_dump) { std::printf("cannot write %s\n", argv[i]); return 2; }
        } else if (std::string(argv[i]) == "--cmp" && i + 1 < argc) {
            g_cmp = std::fopen(argv[++i], "rb"); if (!g_cmp) { std::printf("cannot read %s\n", argv[i]); return 2; }
        } else if (std::string(argv[i]) == "--shape" && i + 1 < argc) {   // n_embd,n_ff (default 512,256)
            if (std::sscanf(argv[++i], "%d,%d", &g_shape[0], &g_shape[1]) != 2 || g_shape[0] <= 0 || g_shape[1] <= 0 ||
                g_shape[0] % 256 || g_shape[1] % 256) {
                std::printf("--shape takes n_embd,n_ff, positive multiples of 256\n");
                return 2;
            }
        } else if (std::string(argv[i]) == "--seed" && i + 1 < argc) {   // the random data's seed (default 11)
            g_seed = std::strtoull(argv[++i], nullptr, 10);
        } else if (std::string(argv[i]) == "--type" && i + 1 < argc) {
            types.clear(); for (const char* p = argv[++i]; *p;) { types.push_back(std::atoi(p)); while (*p && *p != ',') ++p; if (*p) ++p; }
        } else if (std::string(argv[i]) == "--down" && i + 1 < argc) {
            down_type = std::atoi(argv[++i]);
        }
    }
    int fails = 0;
    if (devs.size() > 1) {   // the first device writes its outputs, the others compare to them
        if (g_dump || g_cmp) { std::printf("--devices takes neither --dump nor --cmp\n"); return 2; }
    }
    for (size_t di = 0; di < std::max<size_t>(1, devs.size()); ++di) {
    if (!devs.empty()) {
        CK(hipSetDevice(devs[di]));
        if (devs.size() > 1) {
            if (g_dump) { std::fclose(g_dump); g_dump = nullptr; }
            if (di == 0) g_dump = std::fopen("iq_devices.bin", "wb"); else { g_cmp = std::fopen("iq_devices.bin", "rb"); g_cmp_n = g_cmp_bad = 0; }
        }
        std::printf("---- device %d\n", devs[di]);
    }
    std::mt19937_64 rng(g_seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::string label;   // the types: gate / up's, or gate / up's and down's ("IQ2_XS/MXFP4")
    auto report = [&](const char* what, double worst, double tol) {
        const bool ok = worst <= tol;
        std::printf("%-7s %-22s worst %.2e (tol %.0e) %s\n", label.c_str(), what, worst, tol, ok ? "ok" : "FAIL");
        fails += !ok;
    };
    for (int type : types) {
        const int dtype = down_type >= 0 ? down_type : type;
        label = dtype == type ? iq::name(type) : std::string(iq::name(type)) + "/" + iq::name(dtype);
        if (!iq::known(type) || !iq::known(dtype)) {
            std::printf("%-7s not a type this engine knows\n", label.c_str());
            ++fails;
            continue;
        }
        // (a type with a known layout and no device expert kernel - Q5_K, Q6_K - is checked on the CPU lane only)
        const bool dev = iq::supported(type) && iq::supported(dtype);
        const int E = g_shape[0], FF = g_shape[1], NEXP = 3, T = 4;
        const float lim = 7.0f;
        const size_t rb_g = iq::row_bytes(type, E), rb_d = iq::row_bytes(dtype, FF);
        auto al = [](size_t n) { return (n + 255) / 256 * 256; };
        const size_t off[3] = {0, al(FF * rb_g), al(FF * rb_g) * 2}, blob = off[2] + al((size_t) E * rb_d);
        std::vector<Mat> G(NEXP), U(NEXP), D(NEXP);
        auto refh = [&](int e, int r, const float* xv, double& scale) {
            double sg, su;
            const double g = dotd(&G[e].w[(size_t) r * E], xv, E, &sg), u = dotd(&U[e].w[(size_t) r * E], xv, E, &su);
            scale = sg + su + 1e-30;
            return swiglu(g, u, lim);
        };
        std::vector<uint8_t> blobs((size_t) NEXP * blob, 0);
        for (int e = 0; e < NEXP; ++e) {
            G[e] = make_mat(rng, type, FF, E); U[e] = make_mat(rng, type, FF, E); D[e] = make_mat(rng, dtype, E, FF);
            std::memcpy(&blobs[e * blob + off[0]], G[e].bytes.data(), G[e].bytes.size());
            std::memcpy(&blobs[e * blob + off[1]], U[e].bytes.data(), U[e].bytes.size());
            std::memcpy(&blobs[e * blob + off[2]], D[e].bytes.data(), D[e].bytes.size());
        }
        uint8_t* dblob = up(blobs);
        std::vector<float> x((size_t) T * E);
        for (auto& v : x) v = nd(rng) * (1.0f + 3.0f * (rng() % 7 == 0));
        std::vector<Q8> qx(T);
        std::vector<int8_t> xq((size_t) T * E); std::vector<float> xd((size_t) T * E / 32);
        for (int t = 0; t < T; ++t) { qx[t] = quant(&x[(size_t) t * E], E); std::memcpy(&xq[(size_t) t * E], qx[t].q.data(), E); std::memcpy(&xd[(size_t) t * E / 32], qx[t].d.data(), E / 32 * 4); }
        const int8_t* dxq = up(xq); const float* dxd = up(xd);

        // ---- the reference h of every expert's rows for token 0 (the CPU lane and the device share it)
        std::vector<float> href((size_t) NEXP * FF);
        std::vector<Q8> qh(NEXP);
        for (int e = 0; e < NEXP; ++e)
            for (int r = 0; r < FF; ++r) {
                double sc;
                href[(size_t) e * FF + r] = (float) refh(e, r, qx[0].xhat.data(), sc);
            }
        for (int e = 0; e < NEXP; ++e) qh[e] = quant(&href[(size_t) e * FF], FF);

        // ---- token path (device; skipped for a type with no device kernel)
        std::vector<float> dev_h, dev_part;   // (token 0's h and down outputs, for the CPU lane's check against them)
        if (dev) {
            std::vector<unsigned long long> plan(NEXP);
            for (int e = 0; e < NEXP; ++e) plan[e] = (unsigned long long) (dblob + e * blob);
            iq::Args a{};
            a.plan_ptr = up(plan); a.n_embd = E; a.n_ff = FF; a.limit = lim; a.xq = dxq; a.xd = dxd; a.tg = type; a.td = dtype;
            for (int r = 0; r < 3; ++r) a.tr[r] = off[r];
            float* dh; CK(hipMalloc(&dh, (size_t) NEXP * FF * 4)); a.h = dh;
            if (!iq::gate_up(a, NEXP, 1, 0)) { std::printf("gate_up refused\n"); return 1; }
            CK(hipDeviceSynchronize());
            const auto h = down_(dh, (size_t) NEXP * FF);
            dev_h = h;
            bits("token h", type, h.data(), h.size() * 4);
            double worst = 0;
            for (int e = 0; e < NEXP; ++e)
                for (int r = 0; r < FF; ++r) {
                    double sc;
                    const double ref = refh(e, r, qx[0].xhat.data(), sc);
                    keep_worst(worst, std::fabs(h[(size_t) e * FF + r] - ref) / sc);
                }
            report("token gate_up", worst, 1e-5);
            std::vector<int8_t> hq((size_t) NEXP * FF); std::vector<float> hd((size_t) NEXP * FF / 32);
            for (int e = 0; e < NEXP; ++e) { std::memcpy(&hq[(size_t) e * FF], qh[e].q.data(), FF); std::memcpy(&hd[(size_t) e * FF / 32], qh[e].d.data(), FF / 32 * 4); }
            a.hq = up(hq); a.hd = up(hd);
            float* dp; CK(hipMalloc(&dp, (size_t) NEXP * E * 4)); a.part = dp;
            if (!iq::down(a, NEXP, 1, 0)) { std::printf("down refused\n"); return 1; }
            CK(hipDeviceSynchronize());
            const auto part = down_(dp, (size_t) NEXP * E);
            dev_part = part;
            bits("token part", type, part.data(), part.size() * 4);
            worst = 0;
            for (int e = 0; e < NEXP; ++e)
                for (int r = 0; r < E; ++r) {
                    double sa; const double ref = dotd(&D[e].w[(size_t) r * FF], qh[e].xhat.data(), FF, &sa);
                    keep_worst(worst, std::fabs(part[(size_t) e * E + r] - ref) / (sa + 1e-30));
                }
            report("token down", worst, 1e-6);

            // ---- the prompt sets: expert 0 owns rows [0, 37), expert 2 [37, 42)
            const int NR = 42;
            std::vector<int> bounds = {0, 37, 37, 42}, idx(NR);
            for (int i = 0; i < NR; ++i) idx[i] = i % T;
            iq::SetArgs q{};
            q.wbase = dblob; q.stride = blob; for (int r = 0; r < 3; ++r) q.tr[r] = off[r];
            q.bounds = up(bounds); q.row0 = 0; q.max_rows = 37; q.n_exp = 3; q.n_embd = E; q.n_ff = FF; q.limit = lim;
            q.tg = type; q.td = dtype; q.xf = up(x); q.idx = up(idx); q.ldx = E;
            uint16_t* dh16; CK(hipMalloc(&dh16, (size_t) NR * FF * 2)); q.h = dh16; q.ldo = FF;
            if (!iq::set_gate_up(q, 0)) { std::printf("set_gate_up refused\n"); return 1; }
            CK(hipDeviceSynchronize());
            const auto h16 = down_(dh16, (size_t) NR * FF);
            bits("set h16", type, h16.data(), h16.size() * 2);
            double w2 = 0;
            for (int e = 0; e < 3; ++e)
                for (int lr = bounds[e]; lr < bounds[e + 1]; ++lr)
                    for (int r = 0; r < FF; ++r) {
                        double sc;
                        const double ref = refh(e, r, &x[(size_t) idx[lr] * E], sc);
                        keep_worst(w2, std::fabs((double) h2f(h16[(size_t) lr * FF + r]) - ref) / sc);
                    }
            // (the prompt sets quantise the activations, so this worst case is data dependent: IQ1_S measured 7.1e-3 .. 1.08e-2 over
            // different random-data orders, the same on the older build, with every other check far inside; IQ1_S gets 1.5e-2)
            report("set gate_up (f16)", w2, type == 19 ? 1.5e-2 : 1e-2);
            q.xh = dh16; q.ldx = FF;
            float* dy; CK(hipMalloc(&dy, (size_t) NR * E * 4)); q.y = dy; q.ldo = E;
            if (!iq::set_down(q, 0)) { std::printf("set_down refused\n"); return 1; }
            CK(hipDeviceSynchronize());
            const auto y = down_(dy, (size_t) NR * E);
            bits("set y", type, y.data(), y.size() * 4);
            real_shape_bits(type, dtype);
            w2 = 0;
            for (int e = 0; e < 3; ++e)
                for (int lr = bounds[e]; lr < bounds[e + 1]; ++lr) {
                    std::vector<float> hf(FF);
                    for (int c = 0; c < FF; ++c) hf[c] = h2f(h16[(size_t) lr * FF + c]);
                    for (int r = 0; r < E; ++r) {
                        double sa; const double ref = dotd(&D[e].w[(size_t) r * FF], hf.data(), FF, &sa);
                        keep_worst(w2, std::fabs(y[(size_t) lr * E + r] - ref) / (sa + 1e-30));
                    }
                }
            // (the prompt sets' tiles take F16 operands for the i-quants: the tile's own rounding, not the token path's)
            report("set down", w2, 3e-3);

            // ---- the matrix-core tiles (HIP gfx11 / gfx12) forced on, against the scalar tiles forced on the same inputs: each within the
            // tolerances above of the CPU reference, the two within the same tolerance of each other, and the forced-on run must really
            // have launched them (STRATA_DS4_HIPK is not needed).  The types they do not take (the K-quants, MXFP4) skip
            // this.
            const int hipk_want = (int) iq::hipk_takes(type) + (int) iq::hipk_takes(dtype);   // (gate / up's, down's)
            if (hipk_want > 0 && iq::hipk_force(1)) {
                const long long n0 = iq::hipk_launches();
                iq::SetArgs qm = q;
                uint16_t* mh; CK(hipMalloc(&mh, (size_t) NR * FF * 2)); float* my; CK(hipMalloc(&my, (size_t) NR * E * 4));
                qm.h = mh; qm.ldx = E; qm.ldo = FF; qm.xh = nullptr; qm.y = nullptr;
                if (!iq::set_gate_up(qm, 0)) { std::printf("matrix-core set_gate_up refused\n"); return 1; }
                qm.xh = mh; qm.ldx = FF; qm.y = my; qm.ldo = E;
                if (!iq::set_down(qm, 0)) { std::printf("matrix-core set_down refused\n"); return 1; }
                CK(hipDeviceSynchronize());
                const long long taken = iq::hipk_launches() - n0;
                iq::hipk_force(0);
                const long long n1 = iq::hipk_launches();
                uint16_t* sh; CK(hipMalloc(&sh, (size_t) NR * FF * 2)); float* sy; CK(hipMalloc(&sy, (size_t) NR * E * 4));
                iq::SetArgs qs = q;
                qs.h = sh; qs.ldx = E; qs.ldo = FF; qs.xh = nullptr; qs.y = nullptr;
                if (!iq::set_gate_up(qs, 0)) { std::printf("scalar set_gate_up refused\n"); return 1; }
                qs.xh = mh; qs.ldx = FF; qs.y = sy; qs.ldo = E;   // (the matrix-core h: the down kernels alone differ)
                if (!iq::set_down(qs, 0)) { std::printf("scalar set_down refused\n"); return 1; }
                CK(hipDeviceSynchronize());
                const long long scal = iq::hipk_launches() - n1;
                iq::hipk_force(-1);
                const auto hm = down_(mh, (size_t) NR * FF), hs = down_(sh, (size_t) NR * FF);
                const auto ym = down_(my, (size_t) NR * E), ys = down_(sy, (size_t) NR * E);
                double wg = 0, wd = 0, wx = 0, wy = 0;
                for (int e = 0; e < 3; ++e)
                    for (int lr = bounds[e]; lr < bounds[e + 1]; ++lr) {
                        std::vector<float> hf(FF);
                        for (int c = 0; c < FF; ++c) hf[c] = h2f(hm[(size_t) lr * FF + c]);
                        for (int r = 0; r < FF; ++r) {
                            double sc;
                            const double ref = refh(e, r, &x[(size_t) idx[lr] * E], sc);
                            keep_worst(wg, std::fabs((double) h2f(hm[(size_t) lr * FF + r]) - ref) / sc);
                            keep_worst(wx, std::fabs((double) h2f(hm[(size_t) lr * FF + r]) - (double) h2f(hs[(size_t) lr * FF + r])) / sc);
                        }
                        for (int r = 0; r < E; ++r) {
                            double sa; const double ref = dotd(&D[e].w[(size_t) r * FF], hf.data(), FF, &sa);
                            keep_worst(wd, std::fabs(ym[(size_t) lr * E + r] - ref) / (sa + 1e-30));
                            keep_worst(wy, std::fabs((double) ym[(size_t) lr * E + r] - (double) ys[(size_t) lr * E + r]) / (sa + 1e-30));
                        }
                    }
                std::printf("%-7s matrix-core tiles taken %lld (scalar run: %lld)\n", label.c_str(), taken, scal);
                if (taken < hipk_want || scal != 0) {
                    std::printf("%-7s FAIL: the matrix-core tiles did not run as forced\n", label.c_str());
                    ++fails;
                }
                report("wmma gate_up vs CPU", wg, type == 19 ? 1.5e-2 : 1e-2);
                report("wmma down vs CPU", wd, 3e-3);
                report("wmma vs scalar h", wx, type == 19 ? 1.5e-2 : 1e-2);
                // (both down kernels read the same h: IQ4_XS measured 1.4e-4 .. 1.9e-4 at 512 x 256 and 5.1e-5 .. 6.9e-5 at
                // 5120 x 2304 over 8 seeds on gfx1151, so 3e-3 keeps a 16x margin.  When each read its own run's h, an h
                // that rounded to another fp16 value had made it 3.1e-2.)
                report("wmma vs scalar y", wy, 3e-3);
            }
        }

        // ---- the CPU lane on the same experts and inputs; where a role's activations are Q8F (the device's rounding)
        // also against the device's outputs, which differ from the CPU lane's only in the order of the float sums
        {
            gg::IqCpu fm; std::string err;
            if (!gg::iq_cpu_fmt(type, dtype, E, FF, fm, err)) {
                std::printf("%-7s cpu lane: %s\n", label.c_str(), err.c_str());
                ++fails;
            } else {
                std::vector<uint8_t> act(fm.act_bytes), hact(fm.h_bytes);
                gg::iq_cpu_quant(fm.gu_act, x.data(), E, act.data());
                // (the reference is the activation as the CPU lane rounds it: the device's rounding only for Q8F)
                const std::vector<float> xhat = act_values(fm.gu_act, act.data(), E);
                const bool gu_vs_dev = !dev_h.empty() && fm.gu_act == gg::kActQ8F;
                const bool d_vs_dev = !dev_h.empty() && fm.d_act == gg::kActQ8F;
                double wg = 0, wd = 0, xg = 0, xd = 0;
                for (int e = 0; e < NEXP; ++e) {
                    std::vector<float> hc(FF), yc(E);
                    float* hp[1] = {hc.data()}; float* yp[1] = {yc.data()};
                    const void* ap[1] = {act.data()};
                    gg::iq_cpu_gate_up(fm, &blobs[e * blob + off[0]], &blobs[e * blob + off[1]], ap, 1, hp, 0, FF, lim);
                    for (int r = 0; r < FF; ++r) {
                        double sg, su;
                        const double g = dotd(&G[e].w[(size_t) r * E], xhat.data(), E, &sg);
                        const double u = dotd(&U[e].w[(size_t) r * E], xhat.data(), E, &su);
                        keep_worst(wg, std::fabs(hc[r] - swiglu(g, u, lim)) / (sg + su + 1e-30));
                        if (gu_vs_dev)
                            keep_worst(xg, std::fabs(hc[r] - dev_h[(size_t) e * FF + r]) / (sg + su + 1e-30));
                    }
                    gg::iq_cpu_quant(fm.d_act, &href[(size_t) e * FF], FF, hact.data());
                    const std::vector<float> hhat = act_values(fm.d_act, hact.data(), FF);
                    const void* hpp[1] = {hact.data()};
                    gg::iq_cpu_down(fm, &blobs[e * blob + off[2]], hpp, 1, yp, 0, E);
                    for (int r = 0; r < E; ++r) {
                        double sa;
                        const double ref = dotd(&D[e].w[(size_t) r * FF], hhat.data(), FF, &sa);
                        keep_worst(wd, std::fabs(yc[r] - ref) / (sa + 1e-30));
                        if (d_vs_dev)
                            keep_worst(xd, std::fabs(yc[r] - dev_part[(size_t) e * E + r]) / (sa + 1e-30));
                    }
                }
                report("cpu gate_up vs ref", wg, 1e-5);
                report("cpu down vs ref", wd, 1e-5);
                if (gu_vs_dev)
                    report("cpu vs device gate_up", xg, 1e-6);
                if (d_vs_dev)
                    report("cpu vs device down", xd, 1e-6);
            }
        }
        CK(hipFree(dblob));
    }
    if (g_cmp && devs.size() > 1) { std::fclose(g_cmp); g_cmp = nullptr; std::printf("device %d vs device %d: %ld buffers, %ld differ\n", devs[di], devs[0], g_cmp_n, g_cmp_bad); fails += g_cmp_bad != 0; }
    }
    if (g_cmp) { std::printf("bit-compare vs golden: %ld buffers, %ld differ -> %s\n", g_cmp_n, g_cmp_bad, g_cmp_bad ? "DIFFERENT" : "IDENTICAL"); fails += g_cmp_bad != 0; }
    if (g_dump) std::fclose(g_dump);
    std::printf("%s\n", fails ? "FAILED" : "ALL OK");
    return fails;
}
