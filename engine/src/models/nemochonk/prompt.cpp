// src/models/nemochonk/prompt.cpp - the part of Model (include/strata/models/nemochonk/model.hpp) that reads a prompt.
//
// A run's tokens go through each layer in chunks, whose size bounds the work buffers.  Only what a token keeps from one
// layer to the next is there for the whole run (TokenRows), and the layer's experts are computed for all of the run's
// tokens together.  So those in RAM, which take the GPU's link longer than anything else, are copied once a run.  (That
// is the design of Basalt-Ampere's prompt passes.)  They are copied and computed on a stream of their own, while the
// GPU runs the mixer and the shared expert of every chunk.
#include "strata/models/nemochonk/model.hpp"

#include "strata/base/gpu/on_device.hpp"
#include "strata/base/gpu/runtime.hpp"
#include "strata/common/kernels/launch_check.hpp"
#include "strata/models/nemochonk/prompt_chunks.hpp"

#include <algorithm>
#include <utility>

namespace strata::nemochonk {

size_t Model::get_prompt_row_bytes() const {
    const Geometry& g = geometry();
    return (size_t) ((g.streams + 1) * g.n_embd + 2 * g.latent_dim + 2 * g.n_expert_used) * sizeof(float);
}

Model::TokenRows Model::lay_out_rows(uint8_t* at, int tokens) const {
    const Geometry& g = geometry();
    float* next = (float*) at;
    const auto take = [&](int64_t floats) { return std::exchange(next, next + (size_t) tokens * (size_t) floats); };
    TokenRows rows;
    rows.streams = take(g.streams * g.n_embd);
    rows.update = take(g.n_embd);
    rows.latent = take(g.latent_dim);
    rows.expert_sums = take(g.latent_dim);
    rows.expert_weights = take(g.n_expert_used);
    rows.expert_ids = (int32_t*) take(g.n_expert_used);
    rows.tokens = tokens;
    return rows;
}

void Model::use_rows(const TokenRows& rows, int row) {
    const Geometry& g = geometry();
    const auto skip = [&](auto* p, int64_t width) { return p + (size_t) row * (size_t) width; };
    rows_ = rows;
    chunk_row_ = row;
    streams_ = skip(rows.streams, g.streams * g.n_embd);
    update_ = skip(rows.update, g.n_embd);
    latent_ = skip(rows.latent, g.latent_dim);
    expert_sums_ = skip(rows.expert_sums, g.latent_dim);
    expert_weights_ = skip(rows.expert_weights, g.n_expert_used);
    expert_ids_ = skip(rows.expert_ids, g.n_expert_used);
}

void Model::lend_prompt_rows(uint8_t* at, int tokens) {
    if (!at)
        wait();
    lent_rows_ = at ? lay_out_rows(at, tokens) : TokenRows{};
}

int Model::get_most_prompt_tokens() const {
    return std::max(max_tokens_, lent_rows_.tokens);
}

bool Model::read(const Window& window, const int32_t* tokens, PictureRows pictures, const float* from, float* to,
                 const PromptRun& prompt) {
    reads_prompt_ = true;
    use_rows(window.n > max_tokens_ ? lent_rows_ : own_rows_, 0);
    std::vector<int> ends;
    for (const PromptRun::Point& p : prompt.points)
        ends.push_back(p.tokens);
    std::vector<Chunk> chunks;
    for (int row = 0; int n : split_into_chunks(window.n, max_tokens_, ends)) {
        chunks.push_back({{window.conversation, window.first + row, 0, n, true}, row});
        row += n;
    }
    kernels::check_arguments(window.n <= rows_.tokens && chunks.size() <= (size_t) kMostChunks, "Model::read");

    const size_t bytes = (size_t) window.n * (size_t) get_hand_off_floats() * sizeof(float);
    pending_ = {};
    if (lb_ == 0)
        for_each_chunk(chunks, [&](const Chunk& c) {
            embed(tokens + c.row, c.window.n, pictures ? pictures + c.row : nullptr);
        });
    else if (!wait() ||   // (queued work may still read host_keep_)
             !core::gpu_copy_2d_async(rows_.streams, bytes, from, bytes, bytes, 1, stream_))
        return false;
    for (int64_t l = lb_; l < le_; ++l) {
        if (prompt.go_on && !prompt.go_on((double) (l - lb_) / (double) (le_ - lb_)))
            return false;
        read_layer(chunks, (size_t) l, prompt);
    }
    if (!runs_end()) {
        for_each_chunk(chunks, [&](const Chunk& c) { get_streams(c.window.n); });
        return core::gpu_copy_2d_async(to, bytes, rows_.streams, bytes, bytes, 1, stream_) && wait();
    }
    for_each_chunk(chunks, [&](const Chunk& c) {
        finish(c.window.n);
        if (!prompt.drafter_reads || !runs_drafter())
            return;
        note_tokens(*window.conversation, tokens + c.row, c.window.n, c.window.first, 0,
                    pictures ? pictures + c.row : nullptr);
        for (const PromptRun::Point& p : prompt.points)
            if (p.tokens == c.get_end())
                copy_rows(p.copy->last_hidden, window.conversation->last_hidden, 1);
    });
    return true;
}

template <class Run> void Model::for_each_chunk(const std::vector<Chunk>& chunks, Run run) {
    const TokenRows rows = rows_;
    const ResidualWrite pending = pending_;
    for (size_t i = 0; i < chunks.size(); ++i) {
        chunk_ = (int) i;
        use_rows(rows, chunks[i].row);
        pending_ = pending;
        if (pending_.update)
            pending_.update = update_;
        run(chunks[i]);
    }
}

void Model::read_layer(const std::vector<Chunk>& chunks, size_t layer, const PromptRun& prompt) {
    const LayerWeights& w = weights_.layers()[layer];
    const Layer kind = geometry().layers[layer];
    const bool has_experts = kind.ff == FeedForward::Moe;
    const int n = chunks.back().get_end();
    if (has_experts) {   // (they read the residual from before the mixer)
        for_each_chunk(chunks, [&](const Chunk& c) {
            step_residual({}, {w.moe.read, w.moe.norm, routed_x_}, c.window.n);
            start_experts(w.moe, layer, c.window.n, expert_ids_);
        });
        core::gpu_event_record(routed_, stream_);
        use_rows(rows_, 0);
        if (needs_cpu(layer))
            ask_cpu(layer, n, expert_ids_);
    }
    for_each_chunk(chunks, [&](const Chunk& c) {
        step_residual({w.mixer.read, w.mixer.norm, x_}, {}, c.window.n);
        run_mixer({c.window}, layer);
        if (kind.mixer == Mixer::Gdp)
            for (const PromptRun::Point& p : prompt.points)
                if (p.tokens == c.get_end())
                    copy_state(p.copy->gdp[layer], c.window.conversation->gdp[layer]);
        write_next(w.mixer);
        if (kind.ff == FeedForward::None)
            return;
        step_residual({w.ff.read, w.ff.norm, x_}, {}, c.window.n);
        run_dense(w, c.window.n);
        write_next(w.ff);
    });
    if (!has_experts)
        return;
    if (is_staged(layer))
        compute_staged_experts(w.moe, layer, n);
    else
        for_each_chunk(chunks, [&](const Chunk& c) { run_grouped_experts(w.moe, layer, c.window.n, expert_ids_); });
    if (needs_cpu(layer))
        cpu_experts_->add_answer(card_, rows_.expert_sums, n, stream_);
    for_each_chunk(chunks, [&](const Chunk& c) { add_expert_sums(w.moe, layer, c.window.n); });
}

void Model::compute_staged_experts(const MoeWeights& w, size_t layer, int n) {
    const Geometry& g = geometry();
    const int K = (int) g.n_expert_used;
    const size_t first = layer * (size_t) g.n_expert;
    core::gpu_event_synchronize(routed_);
    prompt_uses_.resize(places_.size());
    float weight = 1.0f;
    for (int i = n * K - 1; i >= 0; --i) {
        prompt_uses_[first + (size_t) host_ids_[i]] += weight;
        weight *= i % K == 0 ? use_decay_ : 1.0f;
    }
    if (LentExperts* const lender = find_lender(layer))
        lender->compute(layer, n, host_ids_);
    core::gpu_stream_wait_event(experts_stream_, routed_);
    staged_experts_.run(w.expert, host_ids_, n, K, &places_[first], (int) g.n_expert, rows_.latent,
                        rows_.expert_weights, rows_.expert_sums, experts_stream_);
    core::gpu_event_record(computed_, experts_stream_);
    core::gpu_stream_wait_event(stream_, computed_);
}

void Model::copy_state(const ConversationState::Gdp& to, const ConversationState::Gdp& from) {
    const Geometry& g = geometry();
    const auto copy = [&](float* to, const float* from, int64_t floats) {
        const size_t bytes = (size_t) floats * sizeof(float);
        core::gpu_copy_2d_async(to, bytes, from, bytes, bytes, 1, stream_);
    };
    copy(to.state, from.state, g.gdp_state_floats());
    copy(to.history, from.history, g.gdp_conv_channels() * (g.gdp_taps - 1));
}

void Model::prepare_prompt_products() {
    const Geometry& g = geometry();
    bool has_gdp = false, has_mqa = false, has_moe = false;
    reads_prompt_ = true;
    for (size_t l = (size_t) lb_; l < (size_t) le_; ++l) {
        const LayerWeights& w = weights_.layers()[l];
        if (g.layers[l].mixer == Mixer::Gdp && !std::exchange(has_gdp, true)) {
            multiply(w.gdp.alpha, x_, wide_, max_tokens_);
            multiply(w.gdp.beta, x_, wide_, max_tokens_);
        }
        if (g.layers[l].mixer == Mixer::Mqa && !std::exchange(has_mqa, true)) {
            multiply(w.mqa.k, x_, wide_, max_tokens_);
            multiply(w.mqa.index_k, x_, wide_, max_tokens_);
        }
        if (g.layers[l].ff == FeedForward::Moe && !std::exchange(has_moe, true))
            prompt_products_.f32(x_, w.moe.router, wide_, max_tokens_, g.n_expert, g.n_embd);
    }
    reads_prompt_ = false;
}

}  // namespace strata::nemochonk
