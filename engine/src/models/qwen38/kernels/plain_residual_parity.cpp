// src/models/qwen38/kernels/plain_residual_parity.cpp - the plain residual's one-launch read (verify_kernels.hpp,
// plain_residual_rows; Qwen3.6) against its separate steps (GPU, no model).
//
// The write must be add_inplace's sums and the q8_1 image native_quantize_q8_1's bytes for the same `mixed`, BITWISE;
// `mixed` itself must be the reference's (R * rsqrt(mean(R^2) + eps)) * w within float rounding.  Rows of Qwen3.6's
// n_embd and of the largest the kernel takes.  Prints what it compared; exit 1 on any difference.
#include "strata/common/kernels/elementwise.hpp"
#include "strata/common/kernels/native_mmvq.hpp"
#include "strata/models/qwen38/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <class T> T* upload(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T)), "malloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}

template <class T> std::vector<T> download(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return h;
}

void report(const char* what, int n, bool ok) {
    std::printf("  %-44s n_embd %4d: %s\n", what, n, ok ? "ok" : "DIFFERENT");
    g_fail += ok ? 0 : 1;
}

void check_rows(int n, int rows, cudaStream_t stream) {
    const float eps = 1e-6f;
    std::mt19937 rng(2026 + n);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> R((size_t) n * rows), bo(R.size()), w((size_t) n);
    for (float& x : R)
        x = 3.0f * nd(rng);
    for (float& x : bo)
        x = nd(rng);
    for (float& x : w)
        x = 1.0f + 0.1f * nd(rng);
    const size_t q8_bytes = k::native_q8_1_bytes(n, rows);
    float *R1 = upload(R), *R2 = upload(R), *d_bo = upload(bo), *d_w = upload(w);
    float *mixed1 = upload(R), *mixed2 = upload(R);
    uint8_t *q1 = upload(std::vector<uint8_t>(q8_bytes)), *q2 = upload(std::vector<uint8_t>(q8_bytes));

    k::plain_residual_rows(R1, R1, d_bo, d_w, n, rows, eps, mixed1, q1, stream);
    k::add_inplace(R2, d_bo, (int64_t) n * rows, stream);
    k::plain_residual_rows(R2, nullptr, nullptr, d_w, n, rows, eps, mixed2, nullptr, stream);
    k::native_quantize_q8_1(mixed2, q2, n, rows, stream);
    ck(cudaStreamSynchronize(stream), "run");

    const size_t m = (size_t) n * rows;
    const std::vector<float> r1 = download(R1, m), r2 = download(R2, m), x1 = download(mixed1, m),
                             x2 = download(mixed2, m);
    const std::vector<uint8_t> b1 = download(q1, q8_bytes), b2 = download(q2, q8_bytes);
    report("the write is add_inplace's", n, std::memcmp(r1.data(), r2.data(), m * sizeof(float)) == 0);
    report("the read with and without the write folded in", n,
           std::memcmp(x1.data(), x2.data(), m * sizeof(float)) == 0);
    report("the q8_1 image is native_quantize_q8_1's", n, std::memcmp(b1.data(), b2.data(), q8_bytes) == 0);
    double worst = 0.0;
    for (int r = 0; r < rows; ++r) {
        double squares = 0.0;
        for (int i = 0; i < n; ++i)
            squares += (double) r2[(size_t) r * n + i] * r2[(size_t) r * n + i];
        const double inv = 1.0 / std::sqrt(squares / n + eps);
        for (int i = 0; i < n; ++i) {
            const double want = r2[(size_t) r * n + i] * inv * w[(size_t) i];
            worst = std::max(worst, std::abs(x1[(size_t) r * n + i] - want) / (std::abs(want) + 1e-3));
        }
    }
    report("rms_norm(R) * w against FP64 (rel. error < 1e-5)", n, worst < 1e-5);
    for (void* p : {(void*) R1, (void*) R2, (void*) d_bo, (void*) d_w, (void*) mixed1, (void*) mixed2, (void*) q1,
                    (void*) q2})
        ck(cudaFree(p), "free");
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    cudaStream_t stream = nullptr;
    ck(cudaStreamCreate(&stream), "stream");
    for (const int n : {2048, 4096})
        check_rows(n, 3, stream);
    std::printf("plain_residual_parity: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
