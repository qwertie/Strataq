// include/strata/models/common/row_sampler.hpp - draws the token after each row of a paged engine's step, each
// conversation by its own request's sampling.
#pragma once

#include "strata/common/kernels/sampler.hpp"
#include "strata/common/serve/request.hpp"
#include "strata/common/spec/step.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::models {

class RowSampler {
public:
    /// `vocab`: the scores of a row; `max_rows`: the most rows of a step.
    RowSampler(int64_t vocab, int max_rows) : vocab_((size_t) vocab), max_rows_((size_t) max_rows) {}
    ~RowSampler();
    RowSampler(const RowSampler&) = delete;
    RowSampler& operator=(const RowSampler&) = delete;

    /// Sets how the tokens of `session` are drawn from now on.
    void start_request(int session, const serve::Sampling& sampling);
    /// Sets the consumed tokens of each row's conversation in the next step (PagedModel::set_step_histories).
    void set_histories(const std::vector<const std::vector<int32_t>*>& histories) { histories_ = histories; }

    /// Draws the token after each of `rows` from its scores at `logits` + row * vocab (on the GPU), into `picks`, and
    /// waits for the GPU.
    bool pick(const std::vector<spec::StepRow>& rows, const float* logits, std::vector<int32_t>& picks, void* stream,
              std::string& err);

private:
    /// Gets how many of the tokens before each row of the window that starts at row `first` are penalized.
    size_t get_history_length(const std::vector<spec::StepRow>& rows, size_t first) const;
    /// Makes the buffers to draw a step's tokens, with `history` penalized tokens for each.
    bool make_room(size_t history, void* stream);

    const size_t vocab_, max_rows_;
    std::vector<kernels::SamplerParams> sampling_;         ///< per session
    std::vector<const std::vector<int32_t>*> histories_;   ///< per row
    int32_t *picks_ = nullptr, *history_ = nullptr;        ///< on the GPU
    size_t history_room_ = 0;
};

}  // namespace strata::models
