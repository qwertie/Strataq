// src/models/nemochonk/drafter.cpp - the part of Model (include/strata/models/nemochonk/model.hpp) that guesses tokens
// with the model's drafter (DrafterWeights).  A token's row in the drafter's cache depends only on the token and on the
// hidden state before it, so the drafter reads tokens that the model has run without running its own layer.
#include "strata/models/nemochonk/model.hpp"

#include "strata/base/gpu/on_device.hpp"
#include "strata/base/gpu/runtime.hpp"
#include "strata/common/kernels/elementwise.hpp"
#include "strata/common/kernels/sampler.hpp"
#include "strata/common/kernels/spec_prob.hpp"
#include "strata/common/kernels/top_prob.hpp"

#include <algorithm>
#include <utility>

namespace strata::nemochonk {

void Model::note_tokens(const ConversationState& c, const int32_t* tokens, int n, int64_t first, int row,
                        PictureRows pictures) {
    const core::OnDevice on(device_);
    const DrafterWeights& w = *weights_.drafter();
    const size_t N = (size_t) geometry().n_embd;
    copy_rows(hidden_, c.last_hidden, 1);
    copy_rows(hidden_ + N, reads_prompt_ ? x_ : window_hidden_ + (size_t) row * N, n);
    join(tokens, n, pictures);
    copy_rows(x_, joined_, n);
    normalize(x_, w.layer.mixer.norm, n);
    store_mqa({{c.drafter, first, 0, n}}, w.layer.mqa);
    copy_rows(c.last_hidden, hidden_ + (size_t) n * N, 1);
}

int Model::draft(const ConversationState& c, int32_t token, int64_t first, int n, int vocabulary, int32_t* out,
                 const std::function<bool(int, float)>& keep, const std::function<void()>& meanwhile,
                 const kernels::SamplerParams* sampling) {
    const core::OnDevice on(device_);
    const DrafterWeights& w = *weights_.drafter();
    const Geometry& g = geometry();
    const size_t K = (size_t) g.n_expert_used;
    kernels::SamplerParams best;
    best.greedy = true;
    Matrix head = weights_.head();
    head.n_out = std::min(head.n_out, vocabulary);
    copy_rows(hidden_, c.last_hidden, 1);
    int count = 0;
    while (count < n && drafted_ < kDraftRoutes) {
        join(&token, 1);
        copy_rows(x_, joined_, 1);
        normalize(x_, w.layer.mixer.norm, 1);
        run_mqa({{c.drafter, first + count, 0, 1}}, w.layer.mqa);
        copy_rows(routed_x_, joined_, 1);   // the routed experts read what the attention read
        normalize(routed_x_, w.layer.moe.norm, 1);
        const size_t at = (size_t) drafted_++;
        int32_t* const ids = draft_routes_ + at * K;
        start_experts(w.layer.moe, g.layers.size(), 1, ids);
        kernels::add_inplace(joined_, update_, g.n_embd, stream_);
        copy_rows(x_, joined_, 1);
        normalize(x_, w.layer.ff.norm, 1);
        run_dense(w.layer, 1);
        finish_experts(w.layer.moe, g.layers.size(), 1, ids);
        kernels::add_inplace(joined_, update_, g.n_embd, stream_);
        normalize(joined_, w.out_norm, 1);
        copy_rows(hidden_, joined_, 1);     // which the next guess follows
        multiply(head, joined_, logits_, 1);
        if (sampling) {
            host_guess_->sampling = *sampling;
            host_guess_->sampling.penalty_last_n = 0;
            host_guess_->sampling.logit_bias = nullptr;
            host_guess_->pos = (int32_t) first + count;
            // (the likeliest token's probability, not the drawn one's: leaving out unlikely draws would change what the
            // answers are drawn from)
            kernels::spec_draft_sample(logits_, head.n_out, nullptr, nullptr, head.n_out, &guess_->sampling,
                                       &guess_->unused, 0, 0, &guess_->pos, draw_scratch_, &guess_->token,
                                       &guess_->probability, draft_lists_ + at * core::kSpecQStride, false, 1, stream_);
        } else {
            kernels::sample_tokens(logits_, 1, head.n_out, nullptr, 0, best, &guess_->token, stream_);
            kernels::row_top_prob(logits_, 1, head.n_out, &guess_->token, &guess_->probability, stream_);
        }
        if (count == 0 && meanwhile)
            meanwhile();
        if (!wait())
            return -1;
        if (!keep(count, host_guess_->probability))
            break;
        out[count++] = token = host_guess_->token;
    }
    return count;
}

const int32_t* Model::get_draft_lists(int guess) const {
    return draft_lists_ + (size_t) guess * core::kSpecQStride;
}

bool Model::take_draft_routes(std::vector<int32_t>& ids) {
    const core::OnDevice on(device_);
    ids.resize((size_t) std::exchange(drafted_, 0) * (size_t) geometry().n_expert_used);
    return ids.empty() || (wait() && core::gpu_copy(ids.data(), draft_routes_, ids.size() * sizeof(int32_t)));
}

void Model::join(const int32_t* tokens, int n, PictureRows pictures) {
    const DrafterWeights& w = *weights_.drafter();
    const size_t row = (size_t) geometry().n_embd * sizeof(float);
    embed_tokens(tokens, n, mixed_, pictures);
    normalize(mixed_, w.embedding_norm, n);
    copy_rows(joined_, hidden_, n);
    normalize(joined_, w.hidden_norm, n);
    core::gpu_copy_2d_async(wide_, 2 * row, mixed_, row, row, (size_t) n, stream_);
    core::gpu_copy_2d_async((uint8_t*) wide_ + row, 2 * row, joined_, row, row, (size_t) n, stream_);
    multiply(w.join, wide_, joined_, n);
}

void Model::copy_rows(float* to, const float* from, int n) {
    const size_t bytes = (size_t) n * (size_t) geometry().n_embd * sizeof(float);
    core::gpu_copy_2d_async(to, bytes, from, bytes, bytes, 1, stream_);
}

void Model::normalize(float* x, const float* norm, int n) {
    kernels::rms_norm_weighted(x, norm, n, geometry().n_embd, (float) geometry().rms_eps, stream_);
}

}  // namespace strata::nemochonk
