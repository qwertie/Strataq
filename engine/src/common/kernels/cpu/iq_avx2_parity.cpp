// src/common/kernels/cpu/iq_avx2_parity.cpp - the expert kernels of iq_avx2.cpp, iq_avx512.cpp and q2_avx2.cpp bit
// for bit against each other and against references, and their time per expert.  No GPU, no model: random blocks, so
// every grid index and sign pattern occurs, and random activations quantized the way the engine quantizes them.
//
//     iq_avx2_parity [--cpu N]
//         The Q8F rows (q8f.hpp) of every i-quant and K-quant: the dispatch, every ISA and AVX2 variant, 1..9 tokens,
//         bit for bit the scalar rows, and the scalar rows against a double reference.  IQ4_NL and Q2_0 down rows:
//         every variant this CPU runs, 1..8 tokens, each token's rows bit for bit the scalar variant's rows for that
//         token alone (#152), and those against ggml-cpu's vec_dot (Q2_0: a double reference), rel <= 1e-5.  The
//         engine's gate/up dispatch (native_gu_rows): each token's rows the same alone and in a group.
//     iq_avx2_parity --bench [--cpu N] [--nt 1,2,3,4] [--mb 256] [--reps 5] [--pairs iq3_s/iq4_nl,...]
//         ms per expert on one thread: each Q8F ISA and variant (gate/up), each down variant, ggml-cpu's per-token
//         dot, and the engine's dispatch (native_gu_rows, native_down_rows / q2_rows_any) over --mb MB of expert
//         blobs - far more than an L3 holds, so the weights stream from DRAM as they do in decode.  The env decides
//         the engine's choices (STRATA_IQ256_GATHER, STRATA_IQ_GATHER, STRATA_NO_AVXVNNI, STRATA_IQ_PREFETCH).
//         --cpu pins the thread to that logical CPU.
#include "strata/common/kernels/cpu/expert.hpp"
#include "strata/common/kernels/cpu/expert_layout.hpp"
#include "strata/common/kernels/cpu/iq_avx2.hpp"
#include "strata/common/kernels/cpu/q8f.hpp"
#include "strata/common/kernels/cpu/native_expert.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <intrin.h>
#else
#include <cpuid.h>
#include <sched.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace cpu = strata::kernels::cpu;
using Clock = std::chrono::steady_clock;

namespace {

constexpr int64_t kH = 2560, kFF = 640;   // the experts' geometry: n_embd, expert width
constexpr int kMaxT = 8;

int down_variants() { return cpu::iq256_variants() & cpu::kIq256Vnni; }
void iq4nl_rows_v(int v, const uint8_t* w, size_t row_bytes, const void* const* hq, int nt, float* const* out) {
    cpu::iq4nl256_down_rows_v(v, w, row_bytes, (int) kFF, hq, nt, out, 0, (int) kH);
}
void q2_rows_v(int v, const uint8_t* w, size_t row_bytes, const cpu::ActQ* const* a, int nt, float* const* out) {
    cpu::q2_0_gguf_rows_multi_avx2_v((v & cpu::kIq256Vnni) != 0, w, row_bytes, (int) (kFF / 64), a, nt, out, 0, (int) kH);
}
std::string variant_name(int v) {
    if (v == 0) return "scalar";
    std::string s;
    if (v & cpu::kIq256Gather) s += "gather";
    if (v & cpu::kIq256Vnni) s += s.empty() ? "vnni" : "+vnni";
    return s;
}

/// One way to run the Q8F rows: the dispatch, or one ISA or AVX2 variant (rows [0, r1)).
struct Q8fWay {
    const char* name;
    void (*run)(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r1);
};
/// Gets every way this CPU runs the Q8F rows, the dispatch first and the scalar rows second.
std::vector<Q8fWay> get_q8f_ways() {
    std::vector<Q8fWay> ways = {
        {"dispatch", [](int ty, const uint8_t* w, size_t rb, int n, const void* const* a, int nt, float* const* o,
                        int r1) { cpu::q8f_rows(ty, w, rb, n, a, nt, o, 0, r1); }},
        {"scalar", [](int ty, const uint8_t* w, size_t rb, int n, const void* const* a, int nt, float* const* o,
                      int r1) { cpu::q8f_rows_isa(cpu::Q8fIsa::scalar, ty, w, rb, n, a, nt, o, 0, r1); }},
        {"AVX2", [](int ty, const uint8_t* w, size_t rb, int n, const void* const* a, int nt, float* const* o,
                    int r1) { cpu::iq256_q8f_rows_v(0, ty, w, rb, n, a, nt, o, 0, r1); }},
        {"AVX2 gather", [](int ty, const uint8_t* w, size_t rb, int n, const void* const* a, int nt, float* const* o,
                           int r1) { cpu::iq256_q8f_rows_v(cpu::kIq256Gather, ty, w, rb, n, a, nt, o, 0, r1); }}};
    if (cpu::q8f_isa_ok(cpu::Q8fIsa::avx512))
        ways.push_back({"AVX-512", [](int ty, const uint8_t* w, size_t rb, int n, const void* const* a, int nt,
                                      float* const* o, int r1) {
                            cpu::q8f_rows_isa(cpu::Q8fIsa::avx512, ty, w, rb, n, a, nt, o, 0, r1);
                        }});
    return ways;
}

// every subset of a variant mask, the empty one (scalar) first
std::vector<int> subsets(int mask) {
    std::vector<int> v;
    for (int s = 0; s <= mask; ++s)
        if ((s & ~mask) == 0) v.push_back(s);
    return v;
}

uint64_t mix(uint64_t& s) {   // splitmix64
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

const ggml_type_traits_cpu* traits_cpu(int type) { return ggml_get_type_traits_cpu((ggml_type) type); }

// random bytes, then a sane fp16 scale at the front of every block (each format here starts its block with it)
void fill_blocks(uint8_t* p, size_t bytes, int type, uint64_t& seed) {
    for (size_t i = 0; i < bytes; i += 8) {
        const uint64_t v = mix(seed);
        std::memcpy(p + i, &v, std::min<size_t>(8, bytes - i));
    }
    const size_t bs = ggml_type_size((ggml_type) type);
    for (size_t o = 0; o + bs <= bytes; o += bs) {
        const float d = (0.5f + (float) (mix(seed) >> 40) * (1.f / 16777216.f)) * 1e-3f;
        const ggml_fp16_t h = ggml_fp32_to_fp16(d);
        std::memcpy(p + o, &h, 2);
    }
}

void fill_blob(uint8_t* blob, const cpu::NativeFmt& f, uint64_t& seed) {
    fill_blocks(blob, f.down_off, f.gu_type, seed);                     // the gate and up rows
    fill_blocks(blob + f.down_off, f.bytes - f.down_off, f.d_type, seed);
}

// kMaxT tokens: the gate/up activation (f.gu_act: Q8F, or ggml's vec_dot type), the down one (f.d_act) and the down
// one in the Q2_0 kernels' form (ActQ), as the engine quantizes them
struct Acts {
    std::vector<std::vector<uint8_t>> gu, dn;
    std::vector<cpu::ActQ> q2;
    const void* gup[kMaxT];
    const void* dnp[kMaxT];
    const cpu::ActQ* q2p[kMaxT];
    Acts(const cpu::NativeFmt& f, unsigned seed)
        : gu(kMaxT, std::vector<uint8_t>(cpu::kNativeActBytes)), dn(kMaxT, std::vector<uint8_t>(cpu::kNativeHBytes)),
          q2(kMaxT) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x((size_t) kH), h((size_t) kFF);
        for (int t = 0; t < kMaxT; ++t) {
            for (auto& v : x) v = nd(rng);
            for (auto& v : h) v = 0.05f * nd(rng);
            cpu::native_quant_act(f, x.data(), gu[(size_t) t].data());
            cpu::native_quant_h(f, h.data(), dn[(size_t) t].data());
            if (cpu::cpu_avx2_ok()) cpu::act_quant_any(h.data(), (int) kFF, q2[(size_t) t]);
            gup[t] = gu[(size_t) t].data();
            dnp[t] = dn[(size_t) t].data();
            q2p[t] = &q2[(size_t) t];
        }
    }
};

double rel(const float* a, const float* b, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) { num += std::fabs((double) a[i] - b[i]); den += std::fabs((double) b[i]); }
    return num / (den + 1e-30);
}

size_t rows_differ(const float* a, const float* b, size_t n) {
    size_t d = 0;
    for (size_t i = 0; i < n; ++i) d += std::memcmp(a + i, b + i, 4) != 0;
    return d;
}

unsigned core_type() {   // CPUID 1Ah of the calling thread: 40h performance core, 20h E-core, 0 not reported
    unsigned r[4] = {0, 0, 0, 0};
#if defined(_MSC_VER)
    int x[4];
    __cpuid(x, 0);
    if ((unsigned) x[0] < 0x1A) return 0;
    __cpuidex(x, 0x1A, 0);
    r[0] = (unsigned) x[0];
#else
    unsigned a = 0, b = 0, c = 0, d = 0;
    __cpuid(0, a, b, c, d);
    if (a < 0x1A) return 0;
    __cpuid_count(0x1A, 0, r[0], r[1], r[2], r[3]);
#endif
    return r[0] >> 24;
}

bool pin_to(int cpu_index) {
#if defined(_WIN32)
    if (cpu_index < 0 || cpu_index >= 64) return false;
    return SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) 1 << cpu_index) != 0;
#else
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(cpu_index, &s);
    return sched_setaffinity(0, sizeof s, &s) == 0;
#endif
}

const char* type_name(int type) { return ggml_type_name((ggml_type) type); }

int type_of(const std::string& name) {
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char* n = ggml_type_name((ggml_type) t);
        if (n != nullptr && name == n) return t;
    }
    return -1;
}

// ---- parity
int check_down(int d_type) {
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(16, d_type, kH, kFF, f, err, true)) {
        std::printf("  %-8s %s\n", type_name(d_type), err.c_str());
        return 1;
    }
    std::vector<uint8_t> blob(f.bytes);
    uint64_t seed = 0xd0e50000ull + (uint64_t) d_type;
    fill_blob(blob.data(), f, seed);
    const Acts a(f, 91u + (unsigned) d_type);
    const uint8_t* w = blob.data() + f.down_off;
    const size_t R = (size_t) kH;
    std::vector<float> ref(kMaxT * R);
    if (d_type == 20) {
        for (int t = 0; t < kMaxT; ++t)
            for (size_t r = 0; r < R; ++r)
                traits_cpu(20)->vec_dot((int) kFF, &ref[t * R + r], 0, w + r * f.d_row, 0, a.dnp[t], 0, 1);
    } else {   // Q2_0 in the GGUF layout against the kernels' own activations: w = d * (code - 1), in double
        for (int t = 0; t < kMaxT; ++t)
            for (size_t r = 0; r < R; ++r) {
                const uint8_t* row = w + r * f.d_row;
                double s = 0;
                for (int b = 0; b < (int) (kFF / 64); ++b) {
                    const float d = ggml_fp16_to_fp32(*(const ggml_fp16_t*) (row + 18 * b));
                    for (int i = 0; i < 64; ++i) {
                        const int code = (row[18 * b + 2 + i / 4] >> (2 * (i % 4))) & 3;
                        const int k = 64 * b + i;
                        s += (double) d * (code - 1) * a.q2[(size_t) t].scale[k / cpu::QKA] * a.q2[(size_t) t].q[k];
                    }
                }
                ref[t * R + r] = (float) s;
            }
    }
    auto run = [&](int v, int nt, float* const* out) {
        if (d_type == 20) iq4nl_rows_v(v, w, f.d_row, a.dnp, nt, out);
        else q2_rows_v(v, w, f.d_row, a.q2p, nt, out);
    };
    std::vector<float> one(kMaxT * R);
    for (int t = 0; t < kMaxT; ++t) {
        float* o = &one[t * R];
        if (d_type == 20) iq4nl_rows_v(0, w, f.d_row, &a.dnp[t], 1, &o);
        else q2_rows_v(0, w, f.d_row, &a.q2p[t], 1, &o);
    }
    int failures = 0;
    const double r_ref = rel(one.data(), ref.data(), one.size());
    std::printf("  %-8s down rows vs %s: rel %.2e\n", type_name(d_type),
                d_type == 20 ? "ggml vec_dot" : "a double reference", r_ref);
    if (!(r_ref <= 1e-5)) { std::printf("  %-8s MISMATCH against the reference\n", type_name(d_type)); ++failures; }
    for (int v : subsets(down_variants())) {
        size_t differ = 0;
        std::vector<float> o(kMaxT * R);
        for (int nt = 1; nt <= kMaxT; ++nt) {
            float* op[kMaxT];
            for (int t = 0; t < nt; ++t) op[t] = &o[t * R];
            run(v, nt, op);
            for (int t = 0; t < nt; ++t) differ += rows_differ(op[t], &one[t * R], R);
        }
        std::printf("  %-8s %-12s 1..8 tokens: %zu down rows differ from the %s one-token rows\n", type_name(d_type),
                    variant_name(v).c_str(), differ, variant_name(0).c_str());
        if (differ) ++failures;
    }
    return failures;
}

// #152 through the engine's dispatch: native_gu_rows gives the Q8F types rows that do not depend on the group, so
// each token's gate/up rows must be the same alone and in any group.
int check_engine_width(int type) {
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(type, 20, kH, kFF, f, err) || f.gu_act != cpu::kQ8fAct) {
        std::printf("  %-8s engine: no Q8F activations %s\n", type_name(type), err.c_str());
        return 1;
    }
    std::vector<uint8_t> blob(f.bytes);
    uint64_t seed = 0xe9900000ull + (uint64_t) type;
    fill_blob(blob.data(), f, seed);
    const Acts a(f, 13u + (unsigned) type);
    const size_t R = (size_t) kFF;
    std::vector<float> one(kMaxT * R), ff(kMaxT * R);
    for (int t = 0; t < kMaxT; ++t) {
        float* o = &one[t * R];
        cpu::native_gu_rows(f, blob.data(), &a.gup[t], 1, &o, 0, (int) kFF);
    }
    size_t differ = 0;
    for (int nt = 2; nt <= kMaxT; ++nt) {
        float* fp[kMaxT];
        for (int t = 0; t < nt; ++t) fp[t] = &ff[t * R];
        cpu::native_gu_rows(f, blob.data(), a.gup, nt, fp, 0, (int) kFF);
        for (int t = 0; t < nt; ++t) differ += rows_differ(fp[t], &one[t * R], R);
    }
    std::printf("  %-8s engine: 2..8 tokens: %zu gate/up rows differ from the one-token rows\n", type_name(type),
                differ);
    return differ ? 1 : 0;
}

// ---- bench
// A method times its gate/up rows, its down rows, or both (an empty function: not timed)
struct Method {
    std::string name;
    std::function<void(const uint8_t* blob, int nt)> gu, dn;
};

std::vector<int> ints(const std::string& s) {
    std::vector<int> v;
    size_t from = 0;
    while (from <= s.size()) {
        const size_t comma = s.find(',', from);
        const std::string tok = s.substr(from, comma == std::string::npos ? std::string::npos : comma - from);
        if (!tok.empty()) v.push_back(std::atoi(tok.c_str()));
        if (comma == std::string::npos) break;
        from = comma + 1;
    }
    return v;
}

int bench(const std::vector<std::string>& pairs, const std::vector<int>& nts, int mb, int reps) {
    for (const std::string& pair : pairs) {
        const size_t slash = pair.find('/');
        const int gt = slash == std::string::npos ? -1 : type_of(pair.substr(0, slash));
        const int dt = slash == std::string::npos ? -1 : type_of(pair.substr(slash + 1));
        cpu::NativeFmt f, fg;   // the engine's activations (Q8F gate/up) and ggml's
        std::string err;
        if (gt < 0 || dt < 0 || !cpu::native_fmt(gt, dt, kH, kFF, f, err) ||
            !cpu::native_fmt(gt, dt, kH, kFF, fg, err, true) || f.gu_act != cpu::kQ8fAct || (dt != 20 && dt != 42)) {
            std::printf("%s: not a gate/up type of the Q8F rows with an IQ4_NL or Q2_0 down %s\n", pair.c_str(),
                        err.c_str());
            return 2;
        }
        const size_t E = std::max<size_t>(16, ((size_t) mb << 20) / f.bytes);
        std::unique_ptr<uint8_t[]> mem(new uint8_t[E * f.bytes + 64]);
        uint8_t* blobs = (uint8_t*) (((uintptr_t) mem.get() + 63) & ~(uintptr_t) 63);
        uint64_t seed = 0xbe9c0000ull + (uint64_t) gt * 64 + (uint64_t) dt;
        for (size_t e = 0; e < E; ++e) fill_blob(blobs + e * f.bytes, f, seed);
        const Acts a(f, 5u), ag(fg, 5u);
        std::vector<float> ffb(kMaxT * (size_t) kFF), upb(kMaxT * (size_t) kFF), outb(kMaxT * (size_t) kH);
        float* ff[kMaxT];
        float* up[kMaxT];
        float* out[kMaxT];
        for (int t = 0; t < kMaxT; ++t) {
            ff[t] = &ffb[(size_t) t * kFF];
            up[t] = &upb[(size_t) t * kFF];
            out[t] = &outb[(size_t) t * kH];
        }
        const ggml_vec_dot_t gdot = traits_cpu(gt)->vec_dot, ddot = traits_cpu(dt)->vec_dot;

        std::vector<Method> ms;
        for (const Q8fWay& way : get_q8f_ways())   // the gate and up rows and the SwiGLU, as the engine's
            if (std::string(way.name) != "dispatch" && std::string(way.name) != "scalar")
                ms.push_back({std::string("q8f ") + way.name,
                              [&, way, gt](const uint8_t* blob, int nt) {
                                  way.run(gt, blob, f.gu_row, (int) kH, a.gup, nt, ff, (int) kFF);
                                  way.run(gt, blob + f.up_off, f.gu_row, (int) kH, a.gup, nt, up, (int) kFF);
                                  for (int t = 0; t < nt; ++t)
                                      for (int64_t r = 0; r < kFF; ++r)
                                          ff[t][r] = (ff[t][r] / (1.f + std::exp(-ff[t][r]))) * up[t][r];
                              },
                              {}});
        for (int v : subsets(down_variants()))
            ms.push_back({"down " + variant_name(v), {}, [&, v, dt](const uint8_t* blob, int nt) {
                              if (dt == 20) iq4nl_rows_v(v, blob + f.down_off, f.d_row, ag.dnp, nt, out);
                              else q2_rows_v(v, blob + f.down_off, f.d_row, ag.q2p, nt, out);
                          }});
        ms.push_back({"ggml",   // ggml-cpu's dot on ggml's activations, token by token
                      [&](const uint8_t* blob, int nt) {
                          for (int64_t r = 0; r < kFF; ++r)
                              for (int t = 0; t < nt; ++t) {
                                  float g = 0.f, u = 0.f;
                                  gdot((int) kH, &g, 0, blob + (size_t) r * f.gu_row, 0, ag.gup[t], 0, 1);
                                  gdot((int) kH, &u, 0, blob + f.up_off + (size_t) r * f.gu_row, 0, ag.gup[t], 0, 1);
                                  ff[t][r] = (g / (1.f + std::exp(-g))) * u;
                              }
                      },
                      [&](const uint8_t* blob, int nt) {
                          for (int64_t r = 0; r < kH; ++r)
                              for (int t = 0; t < nt; ++t)
                                  ddot((int) kFF, &out[t][r], 0, blob + f.down_off + (size_t) r * f.d_row, 0, ag.dnp[t], 0, 1);
                      }});
        ms.push_back({"engine",   // what the pool calls: native_gu_rows, native_down_rows or (Q2_0) q2_rows_any
                      [&](const uint8_t* blob, int nt) { cpu::native_gu_rows(f, blob, a.gup, nt, ff, 0, (int) kFF); },
                      [&, dt](const uint8_t* blob, int nt) {
                          if (dt == 42) cpu::q2_rows_any(blob + f.down_off, f.d_row, (int) (kFF / 64), a.q2p, nt, out, 0, (int) kH);
                          else cpu::native_down_rows(f, blob, a.dnp, nt, out, 0, (int) kH);
                      }});

        std::printf("\n%s: %zu experts of %.2f MB (%.0f MB), one thread\n", pair.c_str(), E, f.bytes / 1048576.0,
                    E * (double) f.bytes / 1048576.0);
        for (int nt : nts) {
            if (nt < 1 || nt > kMaxT) continue;
            std::vector<std::vector<double>> tg(ms.size()), td(ms.size());
            for (int rep = 0; rep < reps; ++rep)
                for (size_t k = 0; k < ms.size(); ++k) {
                    const size_t m = (k + (size_t) rep) % ms.size();   // rotate the order from rep to rep
                    double sg = 0, sd = 0;
                    for (size_t e = 0; e < E; ++e) {
                        const uint8_t* blob = blobs + e * f.bytes;
                        const auto t0 = Clock::now();
                        if (ms[m].gu) ms[m].gu(blob, nt);
                        const auto t1 = Clock::now();
                        if (ms[m].dn) ms[m].dn(blob, nt);
                        const auto t2 = Clock::now();
                        sg += std::chrono::duration<double, std::milli>(t1 - t0).count();
                        sd += std::chrono::duration<double, std::milli>(t2 - t1).count();
                    }
                    tg[m].push_back(sg / (double) E);
                    td[m].push_back(sd / (double) E);
                }
            std::printf("  %d token%s ms per expert, median of %d (min): gate/up, down, total\n", nt, nt == 1 ? "" : "s",
                        reps);
            for (size_t m = 0; m < ms.size(); ++m) {
                auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
                auto mn = [](const std::vector<double>& v) { return *std::min_element(v.begin(), v.end()); };
                std::vector<double> tot(tg[m].size());
                for (size_t i = 0; i < tot.size(); ++i) tot[i] = tg[m][i] + td[m][i];
                std::printf("    %-16s %7.3f (%.3f)  %7.3f (%.3f)  %7.3f (%.3f)\n", ms[m].name.c_str(), med(tg[m]),
                            mn(tg[m]), med(td[m]), mn(td[m]), med(tot), mn(tot));
            }
        }
    }
    return 0;
}

// The Q8F rows (q8f.hpp) of one type: q8f_quant's bytes the scalar rounding's (q8f_round32); the dispatch,
// each ISA and AVX2 variant at 1..9 tokens, each token's rows bit for bit the scalar rows for that token alone; the
// scalar rows against a double reference (ggml's decode, the activation as Q8F holds it), rel <= 1e-5.
int check_q8f(int type) {
    const int n = (int) kH, R = 96, kT = 9;
    const size_t rb = ggml_row_size((ggml_type) type, n);
    std::vector<uint8_t> w(rb * R);
    uint64_t seed = 0x98f00000ull + (uint64_t) type;
    fill_blocks(w.data(), w.size(), type, seed);
    if (type == 29) {   // IQ1_M keeps its f16 d in the top nibbles of the four scale words, not at the front
        for (size_t o = 0; o + 56 <= w.size(); o += 56) {
            const ggml_fp16_t h = ggml_fp32_to_fp16((0.5f + (float) (mix(seed) >> 40) * (1.f / 16777216.f)) * 1e-3f);
            uint16_t sc[4];
            std::memcpy(sc, &w[o + 48], 8);
            for (int k = 0; k < 4; ++k)
                sc[k] = (uint16_t) ((sc[k] & 0x0fff) | ((h >> (4 * k)) & 0xf) << 12);
            std::memcpy(&w[o + 48], sc, 8);
        }
    }
    if (type >= 10 && type <= 14) {   // the K-quants keep their F16 d (and dmin) elsewhere
        const size_t bs = ggml_type_size((ggml_type) type);
        const int d_at = type == 10 ? 80 : type == 11 ? 108 : type == 14 ? 208 : 0;
        const int dmin_at = type == 10 ? 82 : type == 12 || type == 13 ? 2 : -1;
        for (size_t o = 0; o + bs <= w.size(); o += bs)
            for (const int at : {d_at, dmin_at})
                if (at >= 0) {
                    const ggml_fp16_t h =
                        ggml_fp32_to_fp16((0.5f + (float) (mix(seed) >> 40) * (1.f / 16777216.f)) * 1e-3f);
                    std::memcpy(&w[o + (size_t) at], &h, 2);
                }
    }
    std::mt19937 rng(131u + (unsigned) type);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<std::vector<uint8_t>> act(kT, std::vector<uint8_t>(cpu::q8f_bytes(n)));
    const void* ap[kT];
    size_t quant_differ = 0, q8_1_differ = 0;
    std::vector<uint8_t> a8(cpu::q8f_bytes(n)), r8(a8.size());
    for (int t = 0; t < kT; ++t) {
        std::vector<float> x((size_t) n);
        for (auto& v : x)
            v = nd(rng) * (t == 1 ? 1e-3f : 1.f);
        std::fill_n(x.begin(), 32, 0.0f);                             // (an all-zero block)
        x[32] = 127.0f, x[33] = 0.5f, x[34] = 1.5f, x[35] = -2.5f;   // (scale 1 and three ties)
        std::fill_n(x.begin() + 64, 32, 0.0f);                        // (a scale that underflows to 0)
        x[64] = std::numeric_limits<float>::denorm_min();
        cpu::q8f_quant(x.data(), n, act[(size_t) t].data());
        std::vector<uint8_t> ref(act[(size_t) t].size());
        for (int b = 0; b < n / 32; ++b)
            ((float*) ref.data())[b] = cpu::q8f_round32(&x[(size_t) b * 32], (int8_t*) ref.data() + n / 8 + 32 * b);
        quant_differ += std::memcmp(ref.data(), act[(size_t) t].data(), ref.size()) != 0;
        cpu::q8f_quant_q8_1(x.data(), n, a8.data());
        for (int b = 0; b < n / 32; ++b)
            ((float*) r8.data())[b] = cpu::q8f_round32_q8_1(&x[(size_t) b * 32], (int8_t*) r8.data() + n / 8 + 32 * b);
        q8_1_differ += std::memcmp(a8.data(), r8.data(), a8.size()) != 0;
        ap[t] = act[(size_t) t].data();
    }
    int failures = quant_differ != 0 || q8_1_differ != 0;
    std::printf("  %-8s Q8F: q8f_quant vs q8f_round32: %zu of %d activations differ; q8f_quant_q8_1 vs "
                "q8f_round32_q8_1: %zu\n", type_name(type), quant_differ, kT, q8_1_differ);
    // the scalar rows, a token alone, and the double reference
    std::vector<float> one((size_t) kT * R);
    double num = 0, den = 0;
    std::vector<float> wr((size_t) n);
    for (int t = 0; t < kT; ++t) {
        float* o = &one[(size_t) t * R];
        cpu::q8f_rows_isa(cpu::Q8fIsa::scalar, type, w.data(), rb, n, &ap[t], 1, &o, 0, R);
        const float* d = (const float*) ap[t];
        const int8_t* q = (const int8_t*) ap[t] + n / 8;
        for (int r = 0; r < R; ++r) {
            ggml_get_type_traits((ggml_type) type)->to_float(w.data() + (size_t) r * rb, wr.data(), n);
            double s = 0;
            for (int i = 0; i < n; ++i)
                s += (double) wr[(size_t) i] * q[i] * d[i / 32];
            num += std::fabs(o[r] - s);
            den += std::fabs(s);
        }
    }
    const double r_ref = num / (den + 1e-30);
    std::printf("  %-8s Q8F: scalar rows vs a double reference: rel %.2e\n", type_name(type), r_ref);
    if (!(r_ref <= 1e-5))
        ++failures;
    for (const Q8fWay& way : get_q8f_ways()) {
        size_t differ = 0;
        std::vector<float> o((size_t) kT * R);
        for (int nt = 1; nt <= kT; ++nt) {
            float* op[kT];
            for (int t = 0; t < nt; ++t)
                op[t] = &o[(size_t) t * R];
            way.run(type, w.data(), rb, n, ap, nt, op, R);
            for (int t = 0; t < nt; ++t)
                differ += rows_differ(op[t], &one[(size_t) t * R], R);
        }
        std::printf("  %-8s Q8F: %-11s 1..9 tokens: %zu rows differ from the scalar one-token rows\n", type_name(type),
                    way.name, differ);
        if (differ)
            ++failures;
    }
    return failures;
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    bool do_bench = false;
    int pin = -1, mb = 256, reps = 5;
    std::vector<int> nts = {1, 2, 3, 4};
    std::vector<std::string> pairs = {"iq3_s/iq4_nl", "iq3_xxs/iq4_nl", "iq2_s/q2_0", "iq2_xxs/q2_0"};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const bool more = i + 1 < argc;
        if (a == "--bench") do_bench = true;
        else if (a == "--cpu" && more) pin = std::atoi(argv[++i]);
        else if (a == "--mb" && more) mb = std::atoi(argv[++i]);
        else if (a == "--reps" && more) reps = std::max(1, std::atoi(argv[++i]));
        else if (a == "--nt" && more) nts = ints(argv[++i]);
        else if (a == "--pairs" && more) {
            pairs.clear();
            const std::string s = argv[++i];
            for (size_t from = 0;;) {
                const size_t comma = s.find(',', from);
                pairs.push_back(s.substr(from, comma == std::string::npos ? std::string::npos : comma - from));
                if (comma == std::string::npos) break;
                from = comma + 1;
            }
        } else {
            std::fprintf(stderr, "usage: iq_avx2_parity [--cpu N] | --bench [--cpu N] [--nt 1,2,3,4] [--mb 256] "
                                 "[--reps 5] [--pairs iq3_s/iq4_nl,...]\n");
            return 2;
        }
    }
    if (pin >= 0 && !pin_to(pin)) std::printf("iq_avx2_parity: could not pin to CPU %d\n", pin);
    ggml_cpu_init();
    auto env = [](const char* k) { const char* v = std::getenv(k); return v ? v : "-"; };
    std::printf("iq_avx2_parity: %s (avx2 %d, avx512 %d), CPU %d, core type %02Xh\n", cpu::cpu_name().c_str(),
                (int) cpu::cpu_avx2_ok(), (int) cpu::cpu_avx512_ok(), pin, core_type());
    std::printf("  STRATA_IQ256_GATHER %s, STRATA_IQ_GATHER %s, STRATA_NO_AVXVNNI %s, STRATA_IQ_PREFETCH %s\n",
                env("STRATA_IQ256_GATHER"), env("STRATA_IQ_GATHER"), env("STRATA_NO_AVXVNNI"), env("STRATA_IQ_PREFETCH"));
    if (!cpu::cpu_avx2_ok()) {
        std::printf("iq_avx2_parity: no AVX2 here, nothing to check (the engine takes ggml-cpu's dot)\n");
        return 0;
    }
    std::printf("  variants this CPU runs: %s; this thread's: %s\n",
                variant_name(cpu::iq256_variants()).c_str(), variant_name(cpu::iq256_variant()).c_str());
    if (do_bench) return bench(pairs, nts, mb, reps);
    int failures = 0;
    for (int type : {20, 42}) failures += check_down(type);
    for (int type : {10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29}) {
        failures += check_engine_width(type);
        failures += check_q8f(type);
    }
    std::printf("iq_avx2_parity: %d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
