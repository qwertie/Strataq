// src/models/qwen38/kernels/qsa_dense_attn_parity.cpp - dense decode attention (no selection, qsa_cells.hpp) against
// the same attention over the selection 0 .. width-1 (GPU, no model).
//
// A dense query runs a grid of a few blocks a multiprocessor, each block going over the chunks under the query's width
// (qsa_decode_attn.cu, for_each_chunk); a selection runs a block per chunk of the capacity.  Both compute every chunk
// with the same arithmetic, so the outputs must be BITWISE the same: one query, a batch, the slots form, for fp16 and
// int8 pools, with a width long enough that the dense blocks take many chunks each and a capacity far past every
// width; then again with shorter widths over the dense scratch the first pass left.  Prints what it compared; exit 1
// on any difference.
#include "strata/models/qwen38/kernels/kv_units.hpp"
#include "strata/models/qwen38/kernels/qsa.hpp"
#include "strata/models/qwen38/kernels/qsa_decode_attn.hpp"
#include "strata/models/qwen38/prefill/kernels.hpp"

#include <cuda_runtime.h>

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

template <class T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset");
    return p;
}

template <class T> T* upload(const std::vector<T>& h) {
    T* d = dalloc<T>(h.size());
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}

/// Records one comparison of two device buffers of `n` floats.
void expect_same(const char* what, const float* a, const float* b, size_t n) {
    std::vector<float> x(n), y(n);
    ck(cudaMemcpy(x.data(), a, n * sizeof(float), cudaMemcpyDeviceToHost), "download");
    ck(cudaMemcpy(y.data(), b, n * sizeof(float), cudaMemcpyDeviceToHost), "download");
    const bool same = std::memcmp(x.data(), y.data(), n * sizeof(float)) == 0;
    std::printf("  %-34s %s\n", what, same ? "identical" : "DIFFERENT");
    g_fail += same ? 0 : 1;
}

template <class T> T* get_writable(const T* x) { return const_cast<T*>(x); }

/// Gets a layer's K/V in units of format `f` (one allocation, block b at unit b) holding `cells` cells of K and V.
k::QsaAttnPools make_pools(k::KvFormat f, const k::QsaShapes& s, int64_t blocks, const float* K, const float* V,
                           int64_t cells) {
    const k::KvUnitLayout u = k::kv_unit_layout(s, f);
    uint8_t* base = dalloc<uint8_t>((size_t) (u.bytes * blocks));
    const int64_t* units = upload(k::kv_unit_table({base}, u.bytes * blocks, u.bytes, blocks));
    const k::QsaAttnPools p = k::kv_unit_pools(u, f, units);
    strata::prefill::kv_append(K, V, cells, 0, nullptr, s.page_size, get_writable(p.k_pool), get_writable(p.v_pool),
                               get_writable(p.k_q), get_writable(p.v_q), get_writable(p.k_scale),
                               get_writable(p.v_scale), nullptr, nullptr, nullptr, units);
    ck(cudaDeviceSynchronize(), "append");
    return p;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const k::QsaShapes s = k::qsa_real_shapes();
    const int H = (int) s.n_head_kv, D = (int) s.head_dim, NH = (int) s.n_head;
    // the longest width spans 375 chunks of 64 cells, more than the dense grid has blocks on any card measured so far;
    // the second pass's shorter widths leave the first pass's partials past them in the dense scratch
    const int cells = 24000, nq = 3;
    const int widths[2][nq] = {{cells, 9001, 301}, {cells / 3, 4500, 77}};
    const int64_t cap = 65536, blocks = cap / s.page_size + 2;
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> K((size_t) cells * H * D), V(K.size()), q((size_t) nq * NH * D);
    for (std::vector<float>* x : {&K, &V, &q})
        for (float& v : *x)
            v = nd(rng);
    std::vector<int32_t> ids((size_t) nq * cap);
    for (size_t i = 0; i < ids.size(); ++i)
        ids[i] = (int32_t) (i % cap);   // every row the selection 0 .. cap-1, of which a query reads its width
    const float *d_K = upload(K), *d_V = upload(V), *d_q = upload(q);
    const int32_t* d_ids = upload(ids);
    int32_t* d_steps = dalloc<int32_t>((size_t) nq * k::kStepCount);
    const size_t scratch_floats = (size_t) (k::qsa_decode_attn_scratch_floats(cap, s) * nq);
    float* scratch[2] = {dalloc<float>(scratch_floats), dalloc<float>(scratch_floats)};
    const size_t out = (size_t) nq * NH * D;
    float* attn[2] = {dalloc<float>(out), dalloc<float>(out)};
    const int32_t* selections[2] = {d_ids, nullptr};   // [0]: the selection 0 .. width-1, [1]: dense

    for (const k::KvFormat f : {k::kKvF16, k::kKvInt8}) {
        const k::QsaAttnPools p = make_pools(f, s, blocks, d_K, d_V, cells);
        k::QsaAttnSlotPools sp;
        for (int z = 0; z < nq; ++z)
            sp.p[z] = p;
        for (int pass = 0; pass < 2; ++pass) {
            std::printf("%s, %s widths:\n", f == k::kKvF16 ? "fp16" : "int8", pass == 0 ? "long" : "shorter");
            std::vector<int32_t> steps((size_t) nq * k::kStepCount);
            for (int z = 0; z < nq; ++z) {
                k::qsa_step_fill(&steps[(size_t) z * k::kStepCount], widths[pass][z] - 1, s);
                steps[(size_t) z * k::kStepCount + k::kStepWidth] = widths[pass][z];
            }
            ck(cudaMemcpy(d_steps, steps.data(), steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "steps");
            // the reference's scratch is poisoned before each call, and so is the dense one in the first pass: a
            // partial the dense call reads but did not write shows as a difference
            const auto run = [&](const char* what, size_t n_out, auto&& call) {
                bool ran = true;
                for (int i = 0; i < 2; ++i) {
                    if (i == 0 || pass == 0)
                        ck(cudaMemset(scratch[i], 0xff, scratch_floats * sizeof(float)), "poison");
                    ran = call(selections[i], scratch[i], attn[i]) && ran;
                }
                if (ran)
                    expect_same(what, attn[0], attn[1], n_out);
                else
                    std::printf("  %-34s not run on this device\n", what);
            };
            run("decode attention, one query", (size_t) NH * D, [&](const int32_t* sel, float* scr, float* a) {
                k::qsa_decode_attn_step(d_q, p, sel, d_steps, cap, s, scr, a, nullptr);
                return true;
            });
            run("decode attention, a batch", out, [&](const int32_t* sel, float* scr, float* a) {
                k::qsa_decode_attn_batch(d_q, p, sel, d_steps, cap, s, scr, a, nq, nullptr);
                return true;
            });
            run("decode attention, slots", out, [&](const int32_t* sel, float* scr, float* a) {
                return k::qsa_decode_attn_slots(d_q, sp, sel, d_steps, cap, s, scr, a, nq, nullptr);
            });
            ck(cudaDeviceSynchronize(), "attention");
        }
    }
    std::printf("qsa_dense_attn_parity: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
