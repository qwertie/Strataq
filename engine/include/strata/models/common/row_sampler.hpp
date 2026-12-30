// include/strata/models/common/row_sampler.hpp - draws the token after each row of a paged engine's step, each
// conversation by its own request's sampling.
#pragma once

#include "strata/common/kernels/sampler.hpp"
#include "strata/common/serve/request.hpp"
#include "strata/common/spec/step.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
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

    /// Sets which guesses pick keeps (draft_rule.hpp).  Until then a guess stays when the drawn token is the same.
    void set_draft_rule(kernels::DraftRule rule) { rule_ = rule; }
    /// Tells whether a drafter should draw its guesses for `session` (set_draft_lists) instead of taking the likeliest.
    bool wants_drawn_drafts(int session) const;
    const kernels::SamplerParams& get_sampling(int session) const { return sampling_.at((size_t) session); }
    /// Tells that a drafter drew `tokens`, the guesses after `session`'s token at `pos` in the next step, from the
    /// distributions at `lists` (on the GPU; as kernels::spec_draft_sample writes them, one after the other).
    void set_draft_lists(int session, int64_t pos, std::vector<int32_t> tokens, const int32_t* lists) {
        drawn_[session] = {pos, std::move(tokens), lists};
    }

    /// Draws the token after each of `rows` from its scores at `logits` + row * vocab (on the GPU), into `picks`, and
    /// waits for the GPU.
    bool pick(const std::vector<spec::StepRow>& rows, const float* logits, std::vector<int32_t>& picks, void* stream,
              std::string& err);

private:
    /// Gets how many of the tokens before each row of the window that starts at row `first` are penalized.
    size_t get_history_length(const std::vector<spec::StepRow>& rows, size_t first) const;
    /// Has the window of rows [first, end) judge its guesses by rule_; false when that cannot run here.
    bool judge_drafts(const std::vector<spec::StepRow>& rows, size_t first, size_t end, const float* logits,
                      const int32_t* history, size_t length, const kernels::SamplerParams& sampling, void* stream);
    /// Makes the buffers to draw a step's tokens, with `history` penalized tokens for each.
    bool make_room(size_t history, void* stream);

    const size_t vocab_, max_rows_;
    std::vector<kernels::SamplerParams> sampling_;         ///< per session
    std::vector<const std::vector<int32_t>*> histories_;   ///< per row
    int32_t *picks_ = nullptr, *history_ = nullptr;        ///< on the GPU
    /// Per row, in page-locked RAM: the guess after it, which it judges
    int32_t *drafts_ = nullptr, *drafts_on_gpu_ = nullptr;
    kernels::DraftRule rule_{kernels::DraftRule::Exact};
    struct DrawnDrafts {
        int64_t pos;
        std::vector<int32_t> tokens;
        const int32_t* lists;
    };
    std::map<int, DrawnDrafts> drawn_;                     ///< set_draft_lists', per session
    size_t history_room_ = 0;
};

}  // namespace strata::models
