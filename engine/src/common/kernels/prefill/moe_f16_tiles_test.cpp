// src/common/kernels/prefill/moe_f16_tiles_test.cpp - the prompt experts in FP16 tiles (moe_f16_tiles.hpp) against the
// same arithmetic in FP64 on the CPU, for each pair of formats, with random weights and activations and experts of no
// to hundreds of rows. `--bench [tokens]` then times a layer of 256 experts and 8 uses a token. Exit 77: no card that
// runs them.
#include "strata/common/kernels/prefill/moe_f16_tiles.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace fused = strata::prefill::fused;
namespace tiles = strata::prefill::f16_tiles;

namespace {

constexpr int N = 2048, FF = 512, Q6_K = 14, Q8_0 = 8;
std::mt19937 rng(7);

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}
template <class T> T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    ck(cudaMalloc(&d, v.size() * sizeof(T)), "malloc");
    ck(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}

size_t get_row_bytes(int type, int cols) { return type == Q6_K ? cols / 256 * 210 : cols / 32 * 34; }

void put_half(uint8_t* p, float v) {
    const __half h = __float2half(v);
    std::memcpy(p, &h, 2);
}
float get_half(const uint8_t* p) {
    __half h;
    std::memcpy(&h, p, 2);
    return __half2float(h);
}

/// Fills a matrix with random blocks: every code, scales of both signs for Q6_K.
void fill(uint8_t* p, size_t bytes, int type) {
    const size_t block = type == Q6_K ? 210 : 34;
    for (size_t i = 0; i < bytes; ++i)
        p[i] = (uint8_t) rng();
    std::uniform_real_distribution<float> scale(0.5f, 1.5f);
    for (size_t b = 0; b + block <= bytes; b += block)
        put_half(p + b + (type == Q6_K ? 208 : 0), scale(rng) * (type == Q6_K ? 4e-6f : 2.5e-4f));
}

/// Dequantizes a row as ggml-quants.c does.
std::vector<double> dequantize(const uint8_t* row, int type, int cols) {
    std::vector<double> v((size_t) cols);
    for (int i = 0; i < cols; ++i)
        if (type == Q8_0) {
            const uint8_t* b = row + i / 32 * 34;
            v[(size_t) i] = (double) get_half(b) * (int8_t) b[2 + i % 32];
        } else {
            const uint8_t* b = row + i / 256 * 210;
            const int j = i % 256, half = j / 128, part = j / 32 % 4, at = j % 32;
            const int low = b[64 * half + 32 * (part % 2) + at] >> (part / 2 * 4) & 15;
            const int high = b[128 + 32 * half + at] >> (2 * part) & 3;
            v[(size_t) i] = (double) get_half(b + 208) * (int8_t) b[192 + j / 16] * ((low | high << 4) - 32);
        }
    return v;
}

struct Layer {
    fused::NativeGeom format;
    size_t blob_bytes = 0;
    std::vector<uint8_t> blobs;
    uint8_t* d_blobs = nullptr;
    Layer(int gu, int d, int experts) {
        format.gu_type = gu;
        format.d_type = d;
        format.n_embd = N;
        format.n_ff = FF;
        format.gu_row = get_row_bytes(gu, N);
        format.d_row = get_row_bytes(d, FF);
        format.up_off = FF * format.gu_row;
        format.down_off = 2 * format.up_off;
        const size_t bytes = format.down_off + N * format.d_row;
        blob_bytes = (bytes + 255) / 256 * 256;
        blobs.resize(blob_bytes * experts);
        for (int e = 0; e < experts; ++e) {
            fill(blobs.data() + e * blob_bytes, format.down_off, gu);
            fill(blobs.data() + e * blob_bytes + format.down_off, N * format.d_row, d);
        }
        d_blobs = upload(blobs);
    }
    ~Layer() { cudaFree(d_blobs); }
};

/// What a layer's experts read and write on the GPU.
struct Run {
    int tokens, uses, experts, rows;
    float* x;
    int32_t *ids, *slot, *src;
    uint8_t *tables, *activations, *h;
    uint16_t* out;
    Run(const std::vector<float>& input, const std::vector<int32_t>& picks, int uses, int experts)
        : tokens((int) picks.size() / uses), uses(uses), experts(experts), rows((int) picks.size()), x(upload(input)),
          ids(upload(picks)), slot(upload(picks)), src(upload(picks)) {
        tables = upload(std::vector<uint8_t>(tiles::get_group_bytes(rows, experts)));
        activations = upload(std::vector<uint8_t>(tiles::get_input_bytes(tokens)));
        h = upload(std::vector<uint8_t>(tiles::get_scratch_bytes(rows)));
        out = upload(std::vector<uint16_t>((size_t) rows * N, 0x7e00));   // (NaN)
    }
    ~Run() {
        for (void* p : {(void*) x, (void*) ids, (void*) slot, (void*) src, (void*) tables, (void*) activations,
                        (void*) h, (void*) out})
            cudaFree(p);
    }
    void go(const Layer& layer) {
        tiles::scale_input(x, tokens, activations, nullptr);
        fused::group(ids, rows, uses, experts, tables, slot, src, nullptr);
        for (int e = 0; e < experts;) {
            fused::Batch b;
            b.e0 = e;
            for (; e < experts && e - b.e0 < fused::kMaxBatch; ++e)
                b.blob[e - b.e0] = layer.d_blobs + e * layer.blob_bytes;
            b.e1 = e;
            tiles::run(b, layer.format, experts, rows, tables, activations, tokens, src, h, out, nullptr);
        }
    }
};
template <class T> std::vector<T> download(const T* from, size_t n) {
    std::vector<T> v(n);
    ck(cudaMemcpy(v.data(), from, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return v;
}

bool check(int gu, int d) {
    // expert e < 8 gets about `shares[e]` of the uses
    const std::vector<int> shares = {1, 0, 10, 65, 129, 400, 9, 131};
    const int experts = (int) shares.size();
    std::vector<int32_t> picks;
    for (int e = 0; e < experts; ++e)
        picks.insert(picks.end(), (size_t) shares[(size_t) e], e);
    std::shuffle(picks.begin(), picks.end(), rng);
    const int tokens = (int) picks.size();
    const Layer layer(gu, d, experts);
    std::vector<float> x((size_t) tokens * N);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (int t = 0; t < tokens; ++t) {   // rows of very different sizes, as a text's first token has
        const float size = t % 7 == 0 ? 100.0f : t % 7 == 1 ? 0.01f : 1.0f;
        for (int i = 0; i < N; ++i)
            x[(size_t) t * N + i] = normal(rng) * size;
    }
    Run run(x, picks, 1, experts);
    run.go(layer);
    ck(cudaDeviceSynchronize(), "run");
    const std::vector<uint16_t> out = download(run.out, (size_t) tokens * N);
    const std::vector<int32_t> slot = download(run.slot, picks.size());
    double worst = 0;
    std::vector<int> done((size_t) experts);
    for (int t = 0; t < tokens; ++t) {
        const int e = picks[(size_t) t];
        if (++done[(size_t) e] % 9 != 1)   // (a ninth of them)
            continue;
        const uint8_t* const blob = layer.blobs.data() + e * layer.blob_bytes;
        const float* const from = x.data() + (size_t) t * N;
        const auto multiply = [&](size_t at, size_t row_bytes, int type, int cols, const auto* v) {
            const std::vector<double> w = dequantize(blob + at + row_bytes, type, cols);
            double sum = 0;
            for (int i = 0; i < cols; ++i)
                sum += w[(size_t) i] * (double) v[i];
            return sum;
        };
        std::vector<double> h((size_t) FF);
        for (int f = 0; f < FF; ++f) {
            const double g = multiply(0, f * layer.format.gu_row, gu, N, from);
            const double u = multiply(layer.format.up_off, f * layer.format.gu_row, gu, N, from);
            h[(size_t) f] = g / (1 + std::exp(-g)) * u;
        }
        double row_worst = 0, largest = 0;
        for (int c = 0; c < N; c += 5) {
            const double want = multiply(layer.format.down_off, c * layer.format.d_row, d, FF, h.data());
            __half got;
            std::memcpy(&got, &out[(size_t) slot[(size_t) t] * N + (size_t) c], 2);
            const double error = std::fabs((double) __half2float(got) - want);
            row_worst = std::max(row_worst, std::isfinite(error) ? error : INFINITY);
            largest = std::max(largest, std::fabs(want));
        }
        worst = std::max(worst, row_worst / std::max(largest, 1e-3));   // (FP16 has steps of 6e-8 near 0)
    }
    const bool ok = worst <= 2e-3;
    std::printf("%s gate/up %s, down %s: largest error %.2g of a row's largest output\n", ok ? "PASS" : "FAIL",
                gu == Q6_K ? "Q6_K" : "Q8_0", d == Q6_K ? "Q6_K" : "Q8_0", worst);
    return ok;
}

void bench(int gu, int d, int tokens) {
    constexpr int EXPERTS = 256, USES = 8;
    const Layer layer(gu, d, EXPERTS);
    // popular experts and rare ones: weights 1 to 16
    std::vector<double> weights;
    for (int e = 0; e < EXPERTS; ++e)
        weights.push_back(std::exp2(4.0 * e / EXPERTS));
    std::shuffle(weights.begin(), weights.end(), rng);
    std::discrete_distribution<int> choose(weights.begin(), weights.end());
    std::vector<int32_t> picks((size_t) tokens * USES);
    for (size_t i = 0; i < picks.size(); ++i) {   // (a token uses an expert once)
        const auto own = picks.begin() + (std::ptrdiff_t) (i / USES * USES), here = picks.begin() + (std::ptrdiff_t) i;
        do
            *here = choose(rng);
        while (std::find(own, here, *here) != here);
    }
    Run run(std::vector<float>((size_t) tokens * N, 0.5f), picks, USES, EXPERTS);
    cudaEvent_t from, to;
    cudaEventCreate(&from);
    cudaEventCreate(&to);
    std::vector<float> times;
    for (int i = 0; i < 9; ++i) {
        cudaEventRecord(from);
        run.go(layer);
        cudaEventRecord(to);
        ck(cudaEventSynchronize(to), "bench");
        cudaEventElapsedTime(&times.emplace_back(), from, to);
    }
    std::sort(times.begin(), times.end());
    std::printf("%s / %s, %d tokens: %.2f ms a layer\n", gu == Q6_K ? "Q6_K" : "Q8_0", d == Q6_K ? "Q6_K" : "Q8_0",
                tokens, times[times.size() / 2]);
}

}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    fused::NativeGeom g;
    g.gu_type = g.d_type = Q8_0;
    g.n_embd = N;
    g.n_ff = FF;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0 || !tiles::is_supported(g)) {
        std::printf("moe_f16_tiles_test: no card that runs these kernels, skipped\n");
        return 77;
    }
    bool ok = true;
    for (int gu : {Q6_K, Q8_0})
        for (int d : {Q6_K, Q8_0})
            ok = check(gu, d) && ok;
    if (argc > 1 && std::string(argv[1]) == "--bench")
        for (int tokens : {2048, 4096, 7000, 12950, 16384})
            for (int type : {Q6_K, Q8_0})
                bench(type, type, tokens);
    std::printf("moe_f16_tiles_test: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
