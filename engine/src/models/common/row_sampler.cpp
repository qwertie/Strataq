// src/models/common/row_sampler.cpp - see include/strata/models/common/row_sampler.hpp.
#include "strata/models/common/row_sampler.hpp"

#include "strata/base/gpu/runtime.hpp"
#include "strata/common/sample/row_runs.hpp"
#include "strata/common/sample/sampler_params.hpp"
#include "strata/common/serve/penalty_history.hpp"

#include <algorithm>

namespace strata::models {

RowSampler::~RowSampler() {
    core::gpu_free(picks_);
    core::gpu_free(history_);
    core::gpu_host_free(drafts_);
}

void RowSampler::start_request(int session, const serve::Sampling& sampling) {
    if (sampling_.size() <= (size_t) session)
        sampling_.resize((size_t) session + 1);
    sampling_[(size_t) session] = sample::get_sampler_params(sampling);
}

bool RowSampler::wants_drawn_drafts(int session) const {
    const kernels::SamplerParams& p = get_sampling(session);
    return rule_.kind == kernels::DraftRule::Speculative && !p.greedy && p.temperature > 0;
}

bool RowSampler::pick(const std::vector<spec::StepRow>& rows, const float* logits, std::vector<int32_t>& picks,
                      void* stream, std::string& err) {
    size_t longest = 0;
    spec::for_each_window(rows, [&](size_t first, size_t) {
        longest = std::max(longest, get_history_length(rows, first));
    });
    if (!make_room(longest, stream)) {
        err = "the GPU has no room to draw tokens";
        return false;
    }
    const bool ok = spec::for_each_window(rows, [&](size_t first, size_t end) {
        const size_t n = end - first, length = get_history_length(rows, first);
        int32_t* const on_gpu = length > 0 ? history_ + first * longest : nullptr;
        if (length > 0) {
            std::vector<int32_t> tokens, history(n * length);
            for (size_t r = first; r < end; ++r)
                tokens.push_back(rows[r].token);
            kernels::penalty_rows(histories_[first]->data(), (int64_t) histories_[first]->size(), tokens.data(),
                                  (int) n, (int) length, history.data());
            if (!core::gpu_copy(on_gpu, history.data(), history.size() * sizeof(int32_t))) {
                err = "the GPU did not take the tokens to penalize";
                return false;
            }
        }
        kernels::SamplerParams sampling = sampling_.at((size_t) rows[first].session);
        sampling.counter = sample::get_row_counter(rows[first].pos);
        if (judge_drafts(rows, first, end, logits, on_gpu, length, sampling, stream))
            return true;
        kernels::sample_tokens(logits + first * vocab_, (int) n, (int) vocab_, on_gpu, (int) length, sampling,
                               picks_ + first, stream);
        return true;
    });
    drawn_.clear();
    if (!ok)
        return false;
    picks.resize(rows.size());
    if (core::gpu_stream_synchronize(stream) && core::gpu_copy(picks.data(), picks_, rows.size() * sizeof(int32_t)))
        return true;
    err = "the GPU failed in a decode step";
    return false;
}

bool RowSampler::judge_drafts(const std::vector<spec::StepRow>& rows, size_t first, size_t end, const float* logits,
                              const int32_t* history, size_t length, const kernels::SamplerParams& sampling,
                              void* stream) {
    if (end - first < 2 || rule_.kind == kernels::DraftRule::Exact || sampling.greedy || sampling.temperature <= 0)
        return false;
    for (size_t r = first; r + 1 < end; ++r)
        drafts_[r] = rows[r + 1].token;
    int listed = 0;   // the leading guesses that the drafter drew
    const auto drawn = drawn_.find(rows[first].session);
    if (drawn != drawn_.end() && drawn->second.pos == rows[first].pos) {
        const std::vector<int32_t>& tokens = drawn->second.tokens;
        while (first + (size_t) listed + 1 < end && (size_t) listed < tokens.size() &&
               tokens[(size_t) listed] == drafts_[first + (size_t) listed])
            ++listed;
    }
    kernels::SamplerParams p = sampling;
    p.draft_rule = rule_;
    return kernels::sample_tokens_spec(logits + first * vocab_, (int) (end - first), (int) vocab_, history,
                                       (int) length, p, drafts_on_gpu_ + first,
                                       listed > 0 ? drawn->second.lists : nullptr, listed, picks_ + first, stream);
}

size_t RowSampler::get_history_length(const std::vector<spec::StepRow>& rows, size_t first) const {
    return first < histories_.size() && histories_[first]
               ? (size_t) sampling_.at((size_t) rows[first].session).penalty_last_n : 0;
}

bool RowSampler::make_room(size_t history, void* stream) {
    if (!picks_)
        picks_ = (int32_t*) core::gpu_alloc(max_rows_ * sizeof(int32_t));
    if (void* on_gpu = nullptr; !drafts_) {
        drafts_ = (int32_t*) core::gpu_host_alloc_mapped(max_rows_ * sizeof(int32_t), &on_gpu);
        drafts_on_gpu_ = (int32_t*) on_gpu;
    }
    if (history * max_rows_ > history_room_) {
        core::gpu_stream_synchronize(stream);
        core::gpu_free(history_);
        history_ = (int32_t*) core::gpu_alloc(history * max_rows_ * sizeof(int32_t));
        history_room_ = history_ ? history * max_rows_ : 0;
    }
    return picks_ && drafts_ && (history == 0 || history_);
}

}  // namespace strata::models
