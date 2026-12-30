// include/strata/models/common/one_gpu_model.hpp - what the PagedModels of Mistral 5 Nano and Muse Glimmer share.
// TextModel draws tokens and fills in the parts of PagedModel that they have no use for.  It refuses pictures; a model
// that reads them overrides prepare_images.  OneGpuModel adds what a model has that runs on one GPU only.
#pragma once

#include "strata/base/gpu/runtime.hpp"
#include "strata/common/serve/paged_model.hpp"
#include "strata/models/common/row_sampler.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::models {

class TextModel : public serve::PagedModel {
public:
    /// `vocab`: the scores of a row; `max_rows`: the most rows of a step.
    TextModel(int64_t vocab, int max_rows) : vocab_(vocab), sampler_(vocab, max_rows) {}

    void start_request(int session, const serve::RequestStart& r) override {
        sampler_.start_request(session, r.sampling);
    }
    void set_step_histories(const std::vector<const std::vector<int32_t>*>& histories) override {
        sampler_.set_histories(histories);
    }
    void set_draft_rule(kernels::DraftRule) override {}   // (a guess stays when the sampler picks the same token)

    bool attach_hop(serve::PagedCard&, std::string& err) override {
        err = "this engine's cards compute only their own layers' experts";
        return false;
    }
    void set_hop_holders(const int32_t*) override {}
    void report_hops() const override {}

    bool prepare_images(const serve::Command& request, const std::vector<int64_t>&,
                        std::vector<core::ConversationImageKey>&, std::string& err) override {
        if (!request.find("pictures"))
            return true;
        err = "this engine cannot read pictures yet";
        return false;
    }
    void attach_images(const serve::PagedParts&) override {}

protected:
    RowSampler& sampler() { return sampler_; }
    /// Draws the token after each of `rows` from the step's scores at `logits` (on the GPU), into `picks`.
    bool pick_tokens(const std::vector<spec::StepRow>& rows, const float* logits, std::vector<int32_t>& picks,
                     void* stream, std::string& err) {
        if (!sampler_.pick(rows, logits, picks, stream, err))
            return false;
        const size_t vocab = (size_t) vocab_;
        for (size_t r = 0; r < rows.size(); ++r)
            note_logprobs(rows[r].session, rows[r].pos, picks[r], vocab_, [&](float* out) {
                return core::gpu_copy(out, logits + r * vocab, vocab * sizeof(float));
            });
        return true;
    }

private:
    const int64_t vocab_;
    RowSampler sampler_;
};

class OneGpuModel : public TextModel {
public:
    using TextModel::TextModel;

    bool set_card_layers(const serve::PagedCard&, std::string& err) override {
        err = "this engine runs on one GPU";
        return false;
    }
    bool can_run_layers(int64_t lb, int64_t le) const override { return lb == 0 && le == facts.n_layers; }
    core::RegionSpan get_gpu_span(const serve::PagedCard&) const override { return {}; }
    core::RegionSpan get_ram_span(int64_t, int64_t) const override { return {}; }
};

}  // namespace strata::models
