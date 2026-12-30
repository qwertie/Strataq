// src/models/qwen38/kernels/gr_q8_mma_parity.cpp - the planar Q8_0 hyper-connection read on int8 tensor cores
// (gr_q8_mma.cuh, q8-mma) against the plain planar read, bit for bit on every output, for each compiled shape.
//
//     build/gr_q8_mma_parity [--bench [T]]
// --bench: also the time of each read (of T tokens only), with weights that are cold in the cache.
#include "strata/core/geometry.hpp"
#include "strata/models/qwen38/kernels/fused_gr.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <tuple>
#include <vector>

namespace K = strata::kernels;

namespace {

constexpr int kMaxT = K::kFusedGrMaxT;
constexpr int kColdCopies = 12;   // of the weights: together more than the L2 cache holds

enum class Inject { none, bf16, q8 };

void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("%s: %s\n", what, cudaGetErrorString(e));
    std::exit(e == cudaErrorNoDevice ? 77 : 1);
}

template <class V>
V* upload(const std::vector<V>& v) {
    V* p = nullptr;
    ck(cudaMalloc(&p, v.size() * sizeof(V)), "malloc");
    ck(cudaMemcpy(p, v.data(), v.size() * sizeof(V), cudaMemcpyHostToDevice), "upload");
    return p;
}

/// One shape's weights and inputs on the device, and its outputs in one allocation.
struct Rig {
    int N, HC, D, LR;
    std::mt19937 rng{11};
    float *R, *R_in, *bo, *inj, *w_norm, *scratch, *out;
    uint16_t* w_inject;
    std::vector<uint8_t*> down, up;
    uint8_t* inject;
    size_t out_floats;
    cudaStream_t st;

    explicit Rig(const strata::core::ModelGeometry& g)
        : N((int) g.n_embd), HC((int) g.hc), D(N * HC), LR((int) g.hc_lr) {
        R_in = upload(get_normals((size_t) kMaxT * D, 1.0f));
        R = upload(std::vector<float>((size_t) kMaxT * D));
        bo = upload(get_normals((size_t) kMaxT * N, 0.5f));
        inj = upload(get_normals((size_t) kMaxT * HC, 1.0f));
        w_norm = upload(get_normals((size_t) D, 1.0f));
        scratch = upload(std::vector<float>((size_t) kMaxT * D));
        out_floats = (size_t) kMaxT * (HC + HC + N + N / 32 * 9);   // rs, inject, mixed, its q8_1 image; then lo
        out = upload(std::vector<float>(out_floats + (size_t) kMaxT * LR));
        std::vector<uint16_t> bf((size_t) HC * D);
        for (float v; auto& b : bf) {
            v = normal() * 0.02f;
            std::memcpy(&b, reinterpret_cast<const char*>(&v) + 2, 2);
        }
        w_inject = upload(bf);
        inject = make_planar(HC, D);
        for (int i = 0; i < kColdCopies; ++i) {
            down.push_back(make_planar(LR, D));
            up.push_back(make_planar(D, LR));
        }
        ck(cudaStreamCreate(&st), "stream");
    }

    float normal() { return std::normal_distribution<float>{}(rng); }
    std::vector<float> get_normals(size_t n, float scale) {
        std::vector<float> v(n);
        for (auto& x : v) x = scale * normal();
        return v;
    }
    /// Random codes, and scales in +-[2^-10, 2^-5), as fp16.
    uint8_t* make_planar(int rows, int cols) {
        const size_t blocks = (size_t) rows * cols / 32;
        std::vector<uint8_t> v(blocks * 34);
        for (size_t i = 0; i < blocks * 32; ++i) v[i] = (uint8_t) (rng() % 255 - 127);
        for (size_t b = 0; b < blocks; ++b) {
            const uint32_t r = rng();
            const uint16_t h = (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
            std::memcpy(&v[blocks * 32 + b * 2], &h, 2);
        }
        uint8_t* p = upload(v);
        K::fused_gr_q8_planar_register(p, (int64_t) blocks);
        return p;
    }

    void read(int T, bool apply, Inject kind, int copy = 0) {
        K::FusedGrArgs a[kMaxT];
        for (int k = 0; k < T; ++k) {
            float* o = out;
            auto take = [&](int n) { float* p = o + (size_t) k * n; o += (size_t) kMaxT * n; return p; };
            a[k].R = a[k].R_out = R + (size_t) k * D;
            a[k].apply = apply;
            a[k].bo_prev = bo + (size_t) k * N;
            a[k].inj_prev = inj + (size_t) k * HC;
            a[k].w_norm = w_norm;
            a[k].q8_down = down[(size_t) copy];
            a[k].q8_up = up[(size_t) copy];
            a[k].w_inject = kind == Inject::bf16 ? w_inject : nullptr;
            a[k].q8_inject = kind == Inject::q8 ? inject : nullptr;
            a[k].rs = take(HC);
            a[k].inject_out = take(HC);
            a[k].mixed = take(N);
            a[k].q8_mixed = reinterpret_cast<uint8_t*>(take(N / 32 * 9));
            a[k].lo = take(LR);
        }
        K::fused_gr_read_multi(a, T, scratch, st);
    }

    std::vector<uint32_t> get_outputs(int mma, int T, bool apply, Inject kind) {
        ck(cudaMemcpy(R, R_in, (size_t) kMaxT * D * 4, cudaMemcpyDeviceToDevice), "R");
        ck(cudaMemset(out, 0, (out_floats + (size_t) kMaxT * LR) * 4), "out");
        K::fused_gr_set_q8_mma(mma);
        read(T, apply, kind);
        ck(cudaStreamSynchronize(st), "read");
        std::vector<uint32_t> v((size_t) kMaxT * D + out_floats);
        ck(cudaMemcpy(v.data(), R, (size_t) kMaxT * D * 4, cudaMemcpyDeviceToHost), "get R");
        ck(cudaMemcpy(v.data() + (size_t) kMaxT * D, out, out_floats * 4, cudaMemcpyDeviceToHost), "get out");
        return v;
    }

    double time_us(int mma, int T) {
        K::fused_gr_set_q8_mma(mma);
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        double best = 1e9;
        for (int rep = 0; rep < 3; ++rep) {
            for (int i = 0; i < 5; ++i) read(T, true, Inject::bf16, i % kColdCopies);
            cudaEventRecord(e0, st);
            for (int i = 0; i < 60; ++i) read(T, true, Inject::bf16, (i + 5) % kColdCopies);
            cudaEventRecord(e1, st);
            ck(cudaEventSynchronize(e1), "time");
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            best = std::fmin(best, 1000.0 * ms / 60);
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        return best;
    }
};

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    const int only_t = bench && argc > 2 ? std::atoi(argv[2]) : 0;
    int bad = 0, checked = 0;
    std::set<std::tuple<int64_t, int64_t, int64_t>> seen;
    for (size_t i = 0; i < strata::core::kCompiledGeometries.size(); ++i) {
        const auto& g = strata::core::kCompiledGeometries[i];
        if (g.hc == 0 || !seen.insert({g.n_embd, g.hc, g.hc_lr}).second) continue;
        strata::core::set_kernel_shape((int) i, g);
        Rig rig(g);
        for (int T = 1; T <= kMaxT; ++T) {
            if (only_t != 0 && T != only_t) continue;
            long long diff = 0;
            for (bool apply : {false, true})
                for (Inject kind : {Inject::none, Inject::bf16, Inject::q8}) {
                    const auto a = rig.get_outputs(0, T, apply, kind), b = rig.get_outputs(1, T, apply, kind);
                    for (size_t j = 0; j < a.size(); ++j) diff += a[j] != b[j];
                    // outputs that are all zero would agree whatever ran
                    size_t set = 0;
                    for (size_t j = (size_t) kMaxT * rig.D; j < a.size(); ++j) set += a[j] != 0;
                    if (set < (size_t) T * rig.N) ++diff;
                    ++checked;
                }
            std::printf("n_embd %d hc %d lr %d, %d tokens: %lld outputs differ %s", rig.N, rig.HC, rig.LR, T, diff,
                        diff == 0 ? "ok" : "FAIL");
            if (bench) std::printf("   planar %6.1f us   tensor cores %6.1f us", rig.time_us(0, T), rig.time_us(1, T));
            std::printf("\n");
            bad += diff != 0;
        }
    }
    std::printf("gr_q8_mma_parity: %s (%d cases)\n", bad ? "FAILED" : "ok", checked);
    return bad != 0;
}
