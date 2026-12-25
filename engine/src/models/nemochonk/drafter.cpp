// src/models/nemochonk/drafter.cpp - the part of Model (include/strata/models/nemochonk/model.hpp) that guesses tokens
// with the model's drafter (DrafterWeights).  A token's row in the drafter's cache depends only on the token and on the
// hidden state before it, so the drafter reads tokens that the model has run without running its own layer.
#include "strata/models/nemochonk/model.hpp"

#include "strata/base/gpu/runtime.hpp"
#include "strata/common/kernels/elementwise.hpp"
#include "strata/common/kernels/sampler.hpp"
#include "strata/common/kernels/top_prob.hpp"

#include <algorithm>

namespace strata::nemochonk {

void Model::note_tokens(const ConversationState& c, const int32_t* tokens, int n, int64_t first, int row) {
    const DrafterWeights& w = *weights_.drafter();
    const size_t N = (size_t) geometry().n_embd;
    const bool is_step = row + n <= kWindowTokens;
    copy_rows(hidden_, c.last_hidden, 1);
    copy_rows(hidden_ + N, is_step ? window_hidden_ + (size_t) row * N : x_, n);
    join(tokens, n);
    copy_rows(x_, joined_, n);
    normalize(x_, w.layer.mixer.norm, n);
    store_mqa({{c.drafter, first, 0, n}}, w.layer.mqa);
    copy_rows(c.last_hidden, hidden_ + (size_t) n * N, 1);
}

int Model::draft(const ConversationState& c, int32_t token, int64_t first, int n, int vocabulary, int32_t* out,
                 const std::function<bool(int, float)>& keep, std::vector<int32_t>& experts) {
    const DrafterWeights& w = *weights_.drafter();
    const Geometry& g = geometry();
    const size_t K = (size_t) g.n_expert_used;
    kernels::SamplerParams best;
    best.greedy = true;
    Matrix head = weights_.head();
    head.n_out = std::min(head.n_out, vocabulary);
    copy_rows(hidden_, c.last_hidden, 1);
    int count = 0, ran = 0;
    while (count < n) {
        join(&token, 1);
        copy_rows(x_, joined_, 1);
        normalize(x_, w.layer.mixer.norm, 1);
        run_mqa({{c.drafter, first + count, 0, 1}}, w.layer.mqa);
        copy_rows(routed_x_, joined_, 1);   // the routed experts read what the attention read
        normalize(routed_x_, w.layer.moe.norm, 1);
        kernels::add_inplace(joined_, update_, g.n_embd, stream_);
        copy_rows(x_, joined_, 1);
        normalize(x_, w.layer.ff.norm, 1);
        run_dense(w.layer, 1);
        run_experts(w.layer.moe, g.layers.size(), 1, draft_routes_ + (size_t) count * K);
        kernels::add_inplace(joined_, update_, g.n_embd, stream_);
        normalize(joined_, w.out_norm, 1);
        copy_rows(hidden_, joined_, 1);     // which the next guess follows
        multiply(head, joined_, logits_, 1);
        kernels::sample_tokens(logits_, 1, head.n_out, nullptr, 0, best, &guess_->token, stream_);
        kernels::row_top_prob(logits_, 1, head.n_out, &guess_->token, &guess_->probability, stream_);
        Guess guess;
        if (!wait() || !core::gpu_copy(&guess, guess_, sizeof guess))
            return -1;
        ++ran;
        if (!keep(count, guess.probability))
            break;
        out[count++] = token = guess.token;
    }
    experts.resize((size_t) ran * K);
    return core::gpu_copy(experts.data(), draft_routes_, experts.size() * sizeof(int32_t)) ? count : -1;
}

void Model::join(const int32_t* tokens, int n) {
    const DrafterWeights& w = *weights_.drafter();
    const size_t row = (size_t) geometry().n_embd * sizeof(float);
    embed_tokens(tokens, n, mixed_);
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
