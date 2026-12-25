// src/models/nemochonk/cpu_experts.cpp - see include/strata/models/nemochonk/cpu_experts.hpp.
#include "strata/models/nemochonk/cpu_experts.hpp"

#include "strata/models/common/kernels/cpu_lane_kernels.hpp"

#include <algorithm>
#include <cstdio>
#include <map>

namespace strata::nemochonk {
namespace {

constexpr int kSlots = 2;       ///< requests under way at once: a layer waits for its answer before the next layer asks
constexpr size_t kAtOnce = 8;   ///< the experts whose weights are held at once, at most

}  // namespace

bool CpuExperts::start(const Weights& weights, core::ExpertSource& source, int max_tokens, int device,
                       std::string& err) {
    const Geometry& g = weights.geometry();
    n_expert_ = (int) g.n_expert;
    k_ = (int) g.n_expert_used;
    dim_ = (int) g.latent_dim;
    source_ = &source;
    experts_.resize(g.layers.size());
    for (size_t l = 0; l < g.layers.size(); ++l) {
        const kernels::NativeExpertLayout& e = weights.layers()[l].moe.expert;
        if (g.layers[l].ff == FeedForward::Moe &&
            !kernels::cpu::describe_relu_expert(e.gu_type, e.d_type, (int) e.n_embd, (int) e.n_ff, e.gu_row, e.d_row,
                                                e.relu_limit, experts_[l], err))
            return false;
    }
    if (!box_.init(kSlots, max_tokens, k_, dim_, false, err))
        return false;
    pool_ = std::make_unique<kernels::cpu::ExpertPool>();
    lane_.add(&box_);
    lane_.start([this](const models::LaneRequest& r, models::LaneAnswer& a) { serve(r, a); }, {}, device);
    return true;
}

void CpuExperts::publish(int layer, const float* x, const int32_t* ids, const float* w, const int32_t* on_gpu,
                         int n_tok, void* stream) {
    ++seq_;
    models::lane_publish(box_.device(seq_), x, (size_t) dim_, ids, nullptr, w, on_gpu, n_expert_, n_tok, k_, dim_,
                         layer, 0, seq_, stream);
}

void CpuExperts::add_answer(float* out, int n_tok, void* stream) {
    models::lane_wait_add(box_.device(seq_), seq_, out, (size_t) dim_, n_tok, dim_, stream);
}

void CpuExperts::serve(const models::LaneRequest& r, models::LaneAnswer& answer) {
    std::map<int32_t, std::vector<int>> entries;   // by expert
    for (int i = 0; i < r.tokens * r.k; ++i)
        if (!r.gpu[i] && r.ids[i] >= 0 && r.ids[i] < n_expert_)
            entries[r.ids[i]].push_back(i);
    if (entries.empty())
        return;
    size_t n_rows = 0;
    std::vector<int32_t> experts;
    for (const auto& [expert, of_expert] : entries) {
        experts.push_back(expert);
        n_rows += of_expert.size();
    }
    rows_.assign(n_rows * (size_t) r.dim, 0.0f);
    source_->begin_layer(r.layer, experts.data(), (int64_t) experts.size());
    float* row = rows_.data();
    for (size_t at = 0; at < experts.size(); at += kAtOnce) {
        const std::vector<int64_t> now(experts.begin() + (ptrdiff_t) at,
                                       experts.begin() + (ptrdiff_t) std::min(at + kAtOnce, experts.size()));
        source_->prefetch(r.layer, now.data(), (int64_t) now.size());
        std::vector<kernels::cpu::ReluExpertJob> jobs;
        for (int64_t expert : now) {
            const uint8_t* const weights = source_->blob(r.layer, expert);
            if (!weights) {   // (its rows are left out)
                std::fprintf(stderr, "error: strata-nemochonk: expert %d of layer %d could not be read\n", (int) expert,
                             r.layer);
                continue;
            }
            jobs.push_back({weights, {}, {}});
            for (int i : entries[(int32_t) expert]) {
                jobs.back().tokens.push_back(i / r.k);
                jobs.back().out.push_back(row);
                answer.add(i / r.k, row, r.w[i]);
                row += r.dim;
            }
        }
        kernels::cpu::compute_relu_experts(*pool_, experts_[(size_t) r.layer], r.x, r.tokens, jobs);
        computed_.fetch_add((int64_t) jobs.size(), std::memory_order_relaxed);
    }
}

}  // namespace strata::nemochonk
