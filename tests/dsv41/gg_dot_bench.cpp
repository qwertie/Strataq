// Strata. The DeepSeek-V4.1 CPU lane's i-quant and K-quant rows (src/models/deepseekv41/ds4_gg_cpu.cpp): ggml-cpu's
// row dot (Q8_K activations, one scale per 256 values) against Strata's Q8F rows (q8f.hpp: a scale per 32 values) on
// each ISA this CPU runs, on random blocks.
//   ds4_gg_bench [--type 10..14|16..23|29] [--threads N] [--mb M] [--nt 1..8] [--reps R]
//   ds4_gg_bench --expert [--type T] [--dtype T] ...   the lane's expert pipeline (gate+up+SwiGLU, quantize h, down)
// Checks first (every row, every token): the Q8F rows give the same bits on every ISA, and agree with a double
// reference to 1e-5 of the products' L1 norm.  Then the time of a pass over M MB of weights (default 3072, far past L3)
// on N threads, as GB/s of weights read, beside a plain streaming read of the same bytes (the memory ceiling the rows
// are measured against).
#include "ds4_gguf_cpu.hpp"

#include "ggml-cpu.h"
#include "strata/common/kernels/cpu/q8f.hpp"
#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <functional>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace strata::ds4::gguf;
namespace kc = strata::kernels::cpu;
using clk = std::chrono::steady_clock;

static double secs(clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); }

// ---- --expert: the engine's expert pipeline on random experts (gate+up+SwiGLU, quantize h, down) in jobs of 64 rows
// over N threads; GB/s of all three matrices' bytes.
static void fill_blocks(uint8_t* w, size_t bytes, int type, uint64_t seed) {
    uint64_t st = 0x9E3779B97F4A7C15ull ^ (seed * 0xD1B54A32D192ED03ull);
    auto next = [&st] { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st; };
    for (size_t o = 0; o + 8 <= bytes; o += 8) { const uint64_t v = next(); std::memcpy(w + o, &v, 8); }
    const size_t bb = ggml_type_size((ggml_type) type);
    for (size_t o = 0; o + bb <= bytes; o += bb) {
        const ggml_fp16_t d = ggml_fp32_to_fp16(0.002f + 0.001f * (float) (next() % 16));
        if (type >= 10 && type <= 14) {   // the K-quants: d (and dmin) further in
            const int d_at = type == 10 ? 80 : type == 11 ? 108 : type == 14 ? 208 : 0;
            std::memcpy(w + o + d_at, &d, sizeof d);
            if (type == 10 || type == 12 || type == 13)
                std::memcpy(w + o + d_at + 2, &d, sizeof d);
        } else if (type == 29) {
            uint16_t sc[4];
            std::memcpy(sc, w + o + 48, 8);
            for (int k = 0; k < 4; ++k) sc[k] = (uint16_t) ((sc[k] & 0x0fff) | ((d >> (4 * k)) & 0xf) << 12);
            std::memcpy(w + o + 48, sc, 8);
        } else {
            std::memcpy(w + o, &d, sizeof d);
        }
    }
}

static int run_expert(int tg, int td, int threads, long mb, int nt, int reps) {
    ggml_cpu_init();
    const int E = 5120, FF = 2304;
    IqCpu f;
    std::string err;
    if (!gg_cpu_fmt(tg, td, E, FF, f, err)) { std::fprintf(stderr, "gg_cpu_fmt: %s\n", err.c_str()); return 2; }
    const size_t gbytes = f.gu_row * FF, dbytes = f.d_row * E, ebytes = 2 * gbytes + dbytes;
    const int ne = (int) std::max(2L, (long) ((size_t) mb * 1000000 / ebytes));
    std::vector<uint8_t> gw((size_t) ne * gbytes), uw((size_t) ne * gbytes), dw((size_t) ne * dbytes);
    for (int e = 0; e < ne; ++e) {
        fill_blocks(&gw[(size_t) e * gbytes], gbytes, tg, 3 * (uint64_t) e + 1);
        fill_blocks(&uw[(size_t) e * gbytes], gbytes, tg, 3 * (uint64_t) e + 2);
        fill_blocks(&dw[(size_t) e * dbytes], dbytes, td, 3 * (uint64_t) e + 3);
    }
    uint64_t st = 12345;
    auto next = [&st] { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st; };
    std::vector<std::vector<uint8_t>> act((size_t) nt, std::vector<uint8_t>(f.act_bytes));
    for (int t = 0; t < nt; ++t) {
        std::vector<float> x((size_t) E);
        for (auto& v : x) v = ((float) (next() % 2001) - 1000.0f) * 1e-3f;
        iq_cpu_quant(f.gu_act, x.data(), E, act[(size_t) t].data());
    }
    std::vector<float> h((size_t) ne * nt * FF), y((size_t) ne * nt * E);
    std::vector<uint8_t> hq((size_t) ne * nt * f.h_bytes);
    const int RB = 64;
    auto run_jobs = [&](long njobs, const std::function<void(long)>& fn) {
        std::atomic<long> cur{0};
        std::vector<std::thread> th;
        for (int k = 0; k < threads; ++k)
            th.emplace_back([&] { for (;;) { const long j = cur.fetch_add(1); if (j >= njobs) break; fn(j); } });
        for (auto& t : th) t.join();
    };
    auto pass = [&] {
        double best = 1e30;
        for (int r = 0; r < reps + 1; ++r) {
            const auto t0 = clk::now();
            const long gb = (FF + RB - 1) / RB, db = (E + RB - 1) / RB;
            run_jobs((long) ne * gb, [&](long j) {
                const int e = (int) (j / gb), r0 = (int) (j % gb) * RB, r1 = std::min(FF, r0 + RB);
                const void* ap[64];
                float* hp[64];
                for (int t = 0; t < nt; ++t) { ap[t] = act[(size_t) t].data(); hp[t] = &h[((size_t) e * nt + t) * FF]; }
                gg_cpu_gate_up(f, &gw[(size_t) e * gbytes], &uw[(size_t) e * gbytes], ap, nt, hp, r0, r1, 10.0f);
            });
            run_jobs((long) ne * nt, [&](long j) { iq_cpu_quant(f.d_act, &h[(size_t) j * FF], FF, &hq[(size_t) j * f.h_bytes]); });
            run_jobs((long) ne * db, [&](long j) {
                const int e = (int) (j / db), r0 = (int) (j % db) * RB, r1 = std::min(E, r0 + RB);
                const void* hp[64];
                float* yp[64];
                for (int t = 0; t < nt; ++t) { hp[t] = &hq[((size_t) e * nt + t) * f.h_bytes]; yp[t] = &y[((size_t) e * nt + t) * E]; }
                gg_cpu_down(f, &dw[(size_t) e * dbytes], hp, nt, yp, r0, r1);
            });
            if (r > 0) best = std::min(best, secs(t0));
        }
        return best;
    };
    const double gb = (double) ne * ebytes / 1e9, t = pass();
    std::printf("expert gate/up %d down %d nt %d threads %d: %d experts, %.2f GB | %.3f s = %.1f GB/s\n", tg, td, nt,
                threads, ne, gb, t, gb / t);
    return 0;
}

int main(int argc, char** argv) {
    int type = 18, threads = 32, nt = 1, reps = 3;
    long mb = 3072;
    bool expert = false;
    int dtype = -1;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto val = [&] { return i + 1 < argc ? std::atol(argv[++i]) : 0L; };
        if (a == "--type") type = (int) val();
        else if (a == "--threads") threads = (int) val();
        else if (a == "--mb") mb = val();
        else if (a == "--nt") nt = (int) val();
        else if (a == "--reps") reps = (int) val();
        else if (a == "--expert") expert = true;
        else if (a == "--dtype") dtype = (int) val();
    }
    if (expert) return run_expert(type, dtype < 0 ? type : dtype, threads, mb, nt, reps);
    ggml_cpu_init();
    const int n = 5120;   // a gate / up row
    const ggml_type_traits_cpu* tc = ggml_get_type_traits_cpu((ggml_type) type);
    if (!kc::q8f_supported(type) || tc == nullptr || tc->vec_dot == nullptr) {
        std::fprintf(stderr, "type %d: not a type both ggml-cpu and the Q8F rows take\n", type);
        return 2;
    }
    const size_t rb = ggml_row_size((ggml_type) type, n);
    const long rows = (long) ((size_t) mb * 1000000 / rb) / 8 * 8;
    std::vector<uint8_t> w((size_t) rows * rb);
    fill_blocks(w.data(), w.size(), type, 0);
    uint64_t st = 0x9E3779B97F4A7C15ull;
    auto next = [&st] { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st; };
    // each token's activation as ggml's vec_dot_type (Q8_K) and as Q8F, from the same values
    const ggml_type_traits_cpu* t8 = ggml_get_type_traits_cpu(tc->vec_dot_type);
    std::vector<std::vector<uint8_t>> ag((size_t) nt, std::vector<uint8_t>(ggml_row_size(tc->vec_dot_type, n))),
        af((size_t) nt, std::vector<uint8_t>(kc::q8f_bytes(n)));
    std::vector<const void*> agp((size_t) nt), afp((size_t) nt);
    for (int t = 0; t < nt; ++t) {
        std::vector<float> x((size_t) n);
        for (auto& v : x) v = ((float) (next() % 2001) - 1000.0f) * 1e-3f;
        t8->from_float(x.data(), ag[(size_t) t].data(), n);
        kc::q8f_quant(x.data(), n, af[(size_t) t].data());
        agp[(size_t) t] = ag[(size_t) t].data();
        afp[(size_t) t] = af[(size_t) t].data();
    }
    // a pass over all rows on `threads` threads, a job a few rows (as the engine hands a thread a few rows of an
    // expert's 2304 at a time); returns the best time of reps
    auto pass = [&](const std::function<void(long, long)>& job) {
        double best = 1e30;
        for (int r = 0; r < reps + 1; ++r) {
            const auto t0 = clk::now();
            std::vector<std::thread> th;
            std::atomic<long> cursor{0};
            const long chunk = 64;
            for (int k = 0; k < threads; ++k)
                th.emplace_back([&] {
                    for (;;) {
                        const long r0 = cursor.fetch_add(chunk);
                        if (r0 >= rows) break;
                        job(r0, std::min(rows, r0 + chunk));
                    }
                });
            for (auto& t : th) t.join();
            if (r > 0) best = std::min(best, secs(t0));
        }
        return best;
    };
    using Out = std::vector<std::vector<float>>;
    auto ptrs = [nt](Out& o) {
        std::vector<float*> p;
        for (int t = 0; t < nt; ++t) p.push_back(o[(size_t) t].data());
        return p;
    };
    Out og((size_t) nt, std::vector<float>((size_t) rows));
    std::vector<float*> pg = ptrs(og);
    const double t_gg = pass([&](long r0, long r1) {
        for (long r = r0; r < r1; ++r)
            for (int t = 0; t < nt; ++t)
                tc->vec_dot(n, &pg[(size_t) t][r], 0, w.data() + (size_t) r * rb, 0, agp[(size_t) t], 0, 1);
    });
    const double gb = (double) w.size() / 1e9;
    std::printf("type %d nt %d threads %d: %.2f GB of weights (%ld rows)\n", type, nt, threads, gb, rows);
    std::printf("  ggml-cpu rows (Q8_K) %.3f s = %.1f GB/s\n", t_gg, gb / t_gg);
    int rc = 0;
    Out ref;
    for (kc::Q8fIsa isa : {kc::Q8fIsa::scalar, kc::Q8fIsa::avx2, kc::Q8fIsa::avx512}) {
        if (!kc::q8f_isa_ok(isa)) continue;
        Out o((size_t) nt, std::vector<float>((size_t) rows));
        std::vector<float*> po = ptrs(o);
        const auto job = [&](long r0, long r1) {
            kc::q8f_rows_isa(isa, type, w.data(), rb, n, afp.data(), nt, po.data(), (int) r0, (int) r1);
        };
        if (isa == kc::Q8fIsa::scalar) {   // (the reference: run once, not timed)
            job(0, rows);
            ref = o;
            continue;
        }
        const double t = pass(job);
        long differ = 0;
        for (int k = 0; k < nt; ++k)
            for (long r = 0; r < rows; ++r)
                differ += std::memcmp(&o[(size_t) k][(size_t) r], &ref[(size_t) k][(size_t) r], 4) != 0;
        std::printf("  Q8F rows %-7s    %.3f s = %.1f GB/s (x%.2f ggml's), %ld of %ld results differ from the scalar "
                    "rows' bits\n", isa == kc::Q8fIsa::avx2 ? "AVX2" : "AVX-512", t, gb / t, t_gg / t, differ,
                    (long) nt * rows);
        rc |= differ != 0;
    }
    // the Q8F rows against a double reference: ggml's decode of a sample of rows, the activation as Q8F holds it; the
    // bound is the L1 norm of the products (|x - ref| <= eps * sum|w x|), as one value's magnitude can cancel to zero
    const ggml_type_traits* tt = ggml_get_type_traits((ggml_type) type);
    double worst_ref = 0;
    std::vector<float> wrow((size_t) n);
    for (long r = 0; r < rows; r += std::max(1L, rows / 64)) {
        tt->to_float(w.data() + (size_t) r * rb, wrow.data(), n);
        for (int t = 0; t < nt; ++t) {
            const float* d = (const float*) afp[(size_t) t];
            const int8_t* q = (const int8_t*) afp[(size_t) t] + n / 8;
            double sum = 0, l1 = 0;
            for (int j = 0; j < n; ++j) {
                const double pr = (double) wrow[(size_t) j] * (double) q[j] * (double) d[j / 32];
                sum += pr;
                l1 += std::fabs(pr);
            }
            worst_ref = std::max(worst_ref, std::fabs(ref[(size_t) t][(size_t) r] - sum) / (l1 + 1e-30));
        }
    }
    std::printf("  Q8F rows vs a double reference on sampled rows: worst %.2e of the L1 norm (tol 1e-5)\n", worst_ref);
    rc |= worst_ref > 1e-5;
    // memory ceiling: a plain read of the same bytes on the same threads
    double t_rd = 1e30;
    for (int r = 0; r < reps + 1; ++r) {
        const auto t0 = clk::now();
        std::vector<std::thread> th;
        std::vector<uint64_t> sink((size_t) threads);
        for (int k = 0; k < threads; ++k)
            th.emplace_back([&, k] {
                const size_t lo = w.size() / (size_t) threads * (size_t) k, hi = k + 1 == threads ? w.size() : w.size() / (size_t) threads * (size_t) (k + 1);
                uint64_t s = 0, v;
                for (size_t o = lo; o + 8 <= hi; o += 8) { std::memcpy(&v, &w[o], 8); s += v; }
                sink[(size_t) k] = s;
            });
        for (auto& t : th) t.join();
        if (r > 0) t_rd = std::min(t_rd, secs(t0));
    }
    std::printf("  plain read %.1f GB/s\n%s\n", gb / t_rd, rc ? "FAIL" : "OK");
    return rc;
}
