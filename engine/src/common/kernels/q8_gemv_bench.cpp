// src/common/kernels/q8_gemv_bench.cpp - MODEL-UPDATE: the dense Q8_0 GEMVs of Unsloth's files (attention, SSM, shared
// expert, hyper-connections, head: all Q8_0 there) at the engine's shapes, 1..6 columns (a verify window's tokens),
// through native_mmvq - the call the engine makes - against the card's memory bandwidth.  Enough copies of each matrix
// are cycled to miss the GPU's last-level cache, as a layer's call does.
//
//     build/q8_gemv_bench [--model flash-next|qwen4|mistral5] [--cols 1,2,3,4,6] [--iters 50] [--bw GB/s]
//
// --model: whose shapes; for qwen4 (Qwen4-35B-A3B) and mistral5 (Mistral 5 Nano) the last lines add the times up over a
// window's calls.  STRATA_Q8_MMA=0 / 1 in the environment times the kernels without / with the tensor cores.
#include "strata/common/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace K = strata::kernels;

namespace {
struct Shape { const char* what; int n_in, n_out; int calls = 0; };   // calls: in a window
const std::vector<Shape> QWEN4 = {
    {"GDN qkv 2048->8192", 2048, 8192, 30},  {"GDN gate 2048->4096", 2048, 4096, 30}, {"GDN/QSA out 4096->2048", 4096, 2048, 40},
    {"QSA q 2048->8192", 2048, 8192, 10},    {"QSA k/v 2048->512", 2048, 512, 20},    {"shared gate/up 2048->512", 2048, 512, 80},
    {"shared down 512->2048", 512, 2048, 40}, {"head 2048->248320", 2048, 248320, 1}, {"draft head 2048->106299", 2048, 106299},
};
const std::vector<Shape> MISTRAL5 = {
    {"GDP k 3072->9216", 3072, 9216, 32},    {"GDP v 3072->4608", 3072, 4608, 32},    {"GDP q 3072->3072", 3072, 3072, 32},
    {"GDP gate 3072->1536", 3072, 1536, 32}, {"GDP out 1536->3072", 1536, 3072, 32},  {"MQA q 3072->4096", 3072, 4096, 8},
    {"MQA out 4096->3072", 4096, 3072, 8},   {"MQA k/v 3072->256", 3072, 256, 16},    {"shared up 3072->4096", 3072, 4096, 28},
    {"shared down 4096->3072", 4096, 3072, 28}, {"latent down 3072->768", 3072, 768, 28}, {"latent up 768->3072", 768, 3072, 28},
    {"FFN up 3072->12288", 3072, 12288, 4},  {"FFN down 12288->3072", 12288, 3072, 4}, {"head 3072->262144", 3072, 262144, 1},
};
const std::vector<Shape> FLASH_NEXT = {
    {"GDN qkv 2560->10240", 2560, 10240},  {"GDN gate 2560->6144", 2560, 6144}, {"GDN/QSA out 6144->2560", 6144, 2560},
    {"QSA q 2560->12288", 2560, 12288},    {"QSA k/v 2560->512", 2560, 512},    {"HC down 10240->320", 10240, 320},
    {"HC up 320->10240", 320, 10240},      {"shared gate/up 2560->640", 2560, 640}, {"shared down 640->2560", 640, 2560},
    {"head 2560->248320", 2560, 248320},
};
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(1); }
}
std::vector<int> ints(const std::string& s) {
    std::vector<int> v;
    size_t from = 0;
    for (;;) {
        const size_t c = s.find(',', from);
        v.push_back(std::atoi(s.substr(from, c == std::string::npos ? std::string::npos : c - from).c_str()));
        if (c == std::string::npos) break;
        from = c + 1;
    }
    return v;
}
}  // namespace

int main(int argc, char** argv) {
    std::vector<int> cols = {1, 2, 3, 4, 6};
    int iters = 50;
    double bw = 0;
    const std::vector<Shape>* shapes = &FLASH_NEXT;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--cols" && i + 1 < argc) cols = ints(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--bw" && i + 1 < argc) bw = std::atof(argv[++i]);
        else if (a == "--model" && i + 1 < argc) {
            const std::string m = argv[++i];
            shapes = m == "qwen4" ? &QWEN4 : m == "mistral5" ? &MISTRAL5 : &FLASH_NEXT;
        }
    }
    cudaDeviceProp prop;
    ck(cudaGetDeviceProperties(&prop, 0), "props");
    std::printf("q8_gemv_bench: %s\n", prop.name);
    std::mt19937 rng(7);
    std::vector<double> window_us(cols.size());
    for (const Shape& s : *shapes) {
        const size_t bytes = (size_t) s.n_out * (s.n_in / 32) * 34;
        const int copies = (int) std::max<size_t>(1, std::min<size_t>(16, ((size_t) 512 << 20) / bytes));
        std::vector<uint8_t> host(bytes);
        for (size_t b = 0; b < bytes; b += 34) {   // fp16 scale 0.01 (0x211f), then random int8 weights
            host[b] = 0x1f;
            host[b + 1] = 0x21;
            for (int k = 0; k < 32; ++k) host[b + 2 + k] = (uint8_t) (rng() & 0xff);
        }
        std::vector<void*> w(copies);
        for (auto& p : w) {
            ck(cudaMalloc(&p, bytes), "malloc w");
            ck(cudaMemcpy(p, host.data(), bytes, cudaMemcpyHostToDevice), "copy w");
        }
        const int maxc = *std::max_element(cols.begin(), cols.end());
        std::vector<float> xh((size_t) s.n_in * maxc);
        for (auto& v : xh) v = std::normal_distribution<float>(0.f, 1.f)(rng);
        float *x = nullptr, *y = nullptr;
        void* xq = nullptr;
        ck(cudaMalloc(&x, xh.size() * 4), "x");
        ck(cudaMemcpy(x, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice), "x copy");
        ck(cudaMalloc(&xq, K::native_q8_1_bytes(s.n_in, maxc)), "xq");
        ck(cudaMalloc(&y, (size_t) s.n_out * maxc * 4), "y");
        cudaStream_t st;
        ck(cudaStreamCreate(&st), "stream");
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        std::printf("\n%s: %.2f MB, %d copies\n", s.what, bytes / 1e6, copies);
        for (size_t ci = 0; ci < cols.size(); ++ci) {
            const int c = cols[ci];
            K::native_quantize_q8_1(x, xq, s.n_in, c, st);
            for (int i = 0; i < 3; ++i) K::native_mmvq(8, w[i % copies], xq, y, s.n_in, s.n_out, c, st);
            cudaEventRecord(e0, st);
            for (int i = 0; i < iters; ++i) K::native_mmvq(8, w[i % copies], xq, y, s.n_in, s.n_out, c, st);
            cudaEventRecord(e1, st);
            ck(cudaEventSynchronize(e1), "sync");
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            const double us = 1000.0 * ms / iters, gbs = bytes / (us * 1e3);
            window_us[ci] += us * s.calls;
            std::printf("  %d col%s: %8.1f us  %7.1f GB/s%s\n", c, c == 1 ? " " : "s", us, gbs,
                        bw > 0 ? (" = " + std::to_string((int) (100 * gbs / bw + 0.5)) + "% of bw").c_str() : "");
        }
        for (auto p : w) cudaFree(p);
        cudaFree(x);
        cudaFree(xq);
        cudaFree(y);
        cudaStreamDestroy(st);
    }
    for (size_t ci = 0; ci < cols.size(); ++ci)
        if (window_us[ci] > 0) std::printf("%sa window of %d: %.2f ms\n", ci == 0 ? "\n" : "", cols[ci], window_us[ci] / 1000);
    return 0;
}
