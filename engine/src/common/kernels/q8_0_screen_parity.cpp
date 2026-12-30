// src/common/kernels/q8_0_screen_parity.cpp - checks a Q8_0 output layer's scores from its 2-bit copy (q8_0_screen.hpp)
// against native_mmvq's: the best row is the same, the rows near it have the same bits, the others are close.
//
//     build/q8_0_screen_parity [--bench]      --bench: also the time of both, for an output layer the L2 cannot hold
#include "strata/common/kernels/native_mmvq.hpp"
#include "strata/common/kernels/q8_0_screen.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <random>
#include <vector>

namespace K = strata::kernels;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("%s: %s\n", what, cudaGetErrorString(e));
    std::exit(e == cudaErrorNoDevice ? 77 : 1);
}
template <class V>
V* allocate(size_t bytes) {
    void* p = nullptr;
    ck(cudaMalloc(&p, bytes), "malloc");
    return static_cast<V*>(p);
}
template <class F>
double time_us(cudaStream_t st, F&& run) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int i = 0; i < 3; ++i) run();
    cudaEventRecord(e0, st);
    for (int i = 0; i < 30; ++i) run();
    cudaEventRecord(e1, st);
    ck(cudaEventSynchronize(e1), "time");
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    return 1000.0 * ms / 30;
}

/// Rows of noise whose scores spread by about 2.5 logits, `likely` of them pulled up towards 10 to 22.
std::vector<uint8_t> make_rows(const std::vector<float>& x, int n_rows, int likely, std::mt19937& rng) {
    const int n_in = (int) x.size(), nb = n_in / 32;
    std::normal_distribution<float> normal;
    float xx = 0;
    for (float v : x) xx += v * v;
    std::vector<uint8_t> rows((size_t) n_rows * nb * 34);
    std::vector<float> w(n_in);
    for (int r = 0; r < n_rows; ++r) {
        const bool is_likely = r % (n_rows / likely) == 7;
        const float pull = is_likely ? (10.0f + 12.0f * (float) (rng() % 1000) / 1000.0f) / xx : 0.0f;
        for (int i = 0; i < n_in; ++i) w[i] = 2.5f / std::sqrt(xx) * normal(rng) + pull * x[i];
        for (int b = 0; b < nb; ++b) {
            float amax = 0;
            for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(w[32 * b + i]));
            // the scale as a fp16: normal numbers only, cut to 10 bits of mantissa
            uint32_t bits;
            const float d = amax / 127.0f;
            std::memcpy(&bits, &d, 4);
            const uint16_t h = (uint16_t) (((((bits >> 23) & 255) - 112) << 10) | ((bits >> 13) & 1023));
            bits &= ~8191u;
            float cut;
            std::memcpy(&cut, &bits, 4);
            uint8_t* out = &rows[((size_t) r * nb + b) * 34];
            std::memcpy(out, &h, 2);
            for (int i = 0; i < 32; ++i)
                out[2 + i] = (uint8_t) (int8_t) std::clamp((int) std::lround(w[32 * b + i] / cut), -127, 127);
        }
    }
    return rows;
}

bool check(int n_in, int n_rows, bool bench, cudaStream_t st) {
    std::mt19937 rng(5u + (unsigned) n_in);
    std::normal_distribution<float> normal;
    std::vector<float> x(n_in);
    for (auto& v : x) v = normal(rng);
    const auto rows = make_rows(x, n_rows, 150, rng);
    auto* d_rows = allocate<uint8_t>(rows.size());
    auto* d_x = allocate<float>((size_t) n_in * 4);
    auto* xq = allocate<uint8_t>(K::native_q8_1_bytes(n_in));
    auto* screen = allocate<uint8_t>(K::q8_0_screen_bytes(n_in, n_rows));
    auto* scratch = allocate<uint8_t>(K::q8_0_screen_scratch_bytes(n_rows));
    auto* exact = allocate<float>((size_t) n_rows * 4);
    auto* got = allocate<float>((size_t) n_rows * 4);
    ck(cudaMemcpy(d_rows, rows.data(), rows.size(), cudaMemcpyHostToDevice), "rows");
    ck(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    K::native_quantize_q8_1(d_x, xq, n_in, 1, st);
    K::q8_0_screen_pack(d_rows, n_in, n_rows, screen, st);
    auto run_exact = [&] { K::native_mmvq(8, d_rows, xq, exact, n_in, n_rows, 1, st); };
    auto run_screen = [&] { K::q8_0_screen_scores(screen, d_rows, xq, got, n_in, n_rows, scratch, st); };
    run_exact();
    run_screen();
    ck(cudaStreamSynchronize(st), "run");
    std::vector<float> a(n_rows), b(n_rows);
    ck(cudaMemcpy(a.data(), exact, a.size() * 4, cudaMemcpyDeviceToHost), "exact");
    ck(cudaMemcpy(b.data(), got, b.size() * 4, cudaMemcpyDeviceToHost), "got");
    const auto best = std::max_element(a.begin(), a.end());
    const bool same_best = std::max_element(b.begin(), b.end()) - b.begin() == best - a.begin();
    int near = 0, near_differ = 0, recomputed = 0;
    double error = 0;
    for (int r = 0; r < n_rows; ++r) {
        const bool same = std::memcmp(&a[r], &b[r], 4) == 0;
        recomputed += same;
        error += (a[r] - b[r]) * (a[r] - b[r]);
        if (a[r] >= *best - 2.0f) {   // the copy's error is well below the 3 logits between this and the margin
            ++near;
            near_differ += !same;
        }
    }
    error = std::sqrt(error / std::max(1, n_rows - recomputed));
    const bool ok = same_best && near > 0 && near_differ == 0 && recomputed < n_rows / 4 && error < 1.5;
    std::printf("%d x %d: best row %s, %d rows within 2 logits of it (%d differ), %d recomputed, the others off by "
                "%.2f rms: %s\n", n_rows, n_in, same_best ? "the same" : "DIFFERS", near, near_differ, recomputed,
                error, ok ? "ok" : "FAIL");
    if (bench)
        std::printf("    every weight %7.1f us, screened %7.1f us\n", time_us(st, run_exact), time_us(st, run_screen));
    for (void* p : std::initializer_list<void*>{d_rows, d_x, xq, screen, scratch, exact, got})
        cudaFree(p);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    bool ok = true;
    for (int n_in : {2048, 2560, 3072})
        ok = check(n_in, bench ? 106299 : 20011, bench, st) && ok;   // the last tile is not full
    std::printf("q8_0_screen_parity: %s\n", ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}
