// src/common/kernels/cpu/relu_expert.cpp - see include/strata/common/kernels/cpu/relu_expert.hpp.
#include "strata/common/kernels/cpu/relu_expert.hpp"

#include "strata/common/kernels/cpu/mxfp4_rows.hpp"
#include "strata/common/kernels/cpu/q8f.hpp"

#include <algorithm>
#include <cmath>

namespace strata::kernels::cpu {
namespace {

constexpr int kMxfp4 = 39;
constexpr int kRowsPerTask = 128;   ///< the rows of a matrix one thread takes at a time
constexpr int kTokensPerCall = 8;   ///< the activations the row kernels take at once

bool describe_matrix(int type, int n_in, int n_out, size_t row_bytes, CpuMatrix& m, std::string& err) {
    if (type != kMxfp4 && !(q8f_supported(type) && n_in % 256 == 0)) {
        err = "the CPU has no kernel for experts of ggml type " + std::to_string(type);
        return false;
    }
    m = {type, n_in, n_out, row_bytes, type == kMxfp4 ? mx_act_bytes(n_in) : q8f_bytes(n_in)};
    return true;
}

void quantize(const CpuMatrix& m, const float* x, uint8_t* act) {
    if (m.type == kMxfp4)
        mx_quant(x, m.n_in, act);
    else
        q8f_quant_q8_1(x, m.n_in, act);   // (the GPU's rounding)
}

/// out[i][r] = row r of `weights` . act[i] for rows r in [r0, r1).
void multiply_rows(const CpuMatrix& m, const uint8_t* weights, const std::vector<const void*>& act,
                   const std::vector<float*>& out, int r0, int r1) {
    for (size_t i = 0; i < act.size(); i += kTokensPerCall) {
        const int n = (int) std::min<size_t>(kTokensPerCall, act.size() - i);
        if (m.type != kMxfp4) {
            q8f_rows(m.type, weights, m.row_bytes, m.n_in, &act[i], n, &out[i], r0, r1);
            continue;
        }
        float* rows[kTokensPerCall];
        for (int t = 0; t < n; ++t)
            rows[t] = out[i + (size_t) t] + r0;
        mx_rows(weights, m.row_bytes, m.n_in, r0, r1, &act[i], n, rows);
    }
}

/// Runs fn(task) for every task below `n` on the pool's threads.
template <class Fn> void for_each_task(ExpertPool& pool, size_t n, Fn&& fn) {
    pool.run_range((int) n, [](void* f, int task) { (*(Fn*) f)((size_t) task); }, &fn);
}

}  // namespace

bool describe_relu_expert(int up_type, int down_type, int n_embd, int n_ff, size_t up_row, size_t down_row, float limit,
                          CpuReluExpert& e, std::string& err) {
    e.limit = limit;
    e.down_off = up_row * (size_t) n_ff;
    return describe_matrix(up_type, n_embd, n_ff, up_row, e.up, err) &&
           describe_matrix(down_type, n_ff, n_embd, down_row, e.down, err);
}

void compute_relu_experts(ExpertPool& pool, const CpuReluExpert& e, const float* x, int n_tok,
                          const std::vector<ReluExpertJob>& jobs) {
    // every token's input, then every job's inner values, as the rows' activations
    std::vector<uint8_t> x_act((size_t) n_tok * e.up.act_bytes);
    for_each_task(pool, (size_t) n_tok, [&](size_t t) {
        quantize(e.up, x + t * (size_t) e.up.n_in, &x_act[t * e.up.act_bytes]);
    });
    struct Products {
        std::vector<const void*> x_act, h_act;
        std::vector<float*> h;
    };
    struct Entry {
        float* h;
        uint8_t* act;
    };
    size_t n_entries = 0;
    for (const ReluExpertJob& job : jobs)
        n_entries += job.tokens.size();
    const size_t inner = (size_t) e.up.n_out;
    std::vector<float> h(n_entries * inner);
    std::vector<uint8_t> h_act(n_entries * e.down.act_bytes);
    std::vector<Products> products(jobs.size());
    std::vector<Entry> entries;
    for (size_t j = 0; j < jobs.size(); ++j)
        for (int t : jobs[j].tokens) {
            entries.push_back({&h[entries.size() * inner], &h_act[entries.size() * e.down.act_bytes]});
            products[j].x_act.push_back(&x_act[(size_t) t * e.up.act_bytes]);
            products[j].h.push_back(entries.back().h);
            products[j].h_act.push_back(entries.back().act);
        }
    const auto multiply_all = [&](const CpuMatrix& m, auto&& multiply_job) {
        const size_t slices = (size_t) (m.n_out + kRowsPerTask - 1) / kRowsPerTask;
        for_each_task(pool, jobs.size() * slices, [&](size_t task) {
            const int r0 = (int) (task % slices) * kRowsPerTask;
            multiply_job(task / slices, r0, std::min(r0 + kRowsPerTask, m.n_out));
        });
    };
    multiply_all(e.up, [&](size_t j, int r0, int r1) {
        multiply_rows(e.up, jobs[j].weights, products[j].x_act, products[j].h, r0, r1);
    });
    for_each_task(pool, entries.size(), [&](size_t i) {
        for (size_t k = 0; k < inner; ++k) {
            const float v = entries[i].h[k] > 0.0f ? e.limit * std::tanh(entries[i].h[k] / e.limit) : 0.0f;
            entries[i].h[k] = v * v;
        }
        quantize(e.down, entries[i].h, entries[i].act);
    });
    multiply_all(e.down, [&](size_t j, int r0, int r1) {
        multiply_rows(e.down, jobs[j].weights + e.down_off, products[j].h_act, jobs[j].out, r0, r1);
    });
}

}  // namespace strata::kernels::cpu
