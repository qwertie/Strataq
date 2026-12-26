// src/models/nemochonk/model.cpp - see include/strata/models/nemochonk/model.hpp.
#include "strata/models/nemochonk/model.hpp"

#include "strata/base/gpu/runtime.hpp"
#include "strata/common/kernels/bf16_gemv.hpp"
#include "strata/common/kernels/elementwise.hpp"
#include "strata/common/kernels/native_mmvq.hpp"
#include "strata/common/kernels/prefill/moe_f16_relu.hpp"
#include "strata/common/kernels/routing_stats.hpp"
#include "strata/models/common/kernels/gdn_conv.hpp"
#include "strata/models/common/kernels/native_moe.hpp"
#include "strata/models/nemochonk/kernels/gdp.hpp"
#include "strata/models/nemochonk/kernels/router.hpp"

#include <algorithm>
#include <numeric>
#include <utility>

namespace strata::nemochonk {
namespace {

constexpr float kConvEps = 1e-6f;   // of the L2 norm after the convolution (llama.cpp fixes it too)
constexpr size_t kQ81Block = 36;    // bytes of 32 activations
constexpr int kBf16 = 30;           // ggml's type id
constexpr int kGroupedTokens = 128; // whose experts native_expert_grouped computes in one launch
constexpr int kPromptGroupedTokens = 4096;   // run_relu_experts: more of them share an expert's weights
constexpr int kPadding = 64;   // weights after each row that the prompt's product unpacks (Gemm::native)

}  // namespace

Model::~Model() {
    for (void* p : buffers_)
        core::gpu_free(p);
    core::gpu_host_free(host_embeddings_);
    core::gpu_host_free(host_keep_);
    if (stream_)
        core::gpu_stream_destroy(stream_);
}

bool Model::load(const std::string& path, const std::string& drafter, int max_tokens, int64_t context,
                 std::string& err) {
    if (!weights_.load(path, drafter, err))
        return false;
    const Geometry& g = geometry();
    const size_t T = (size_t) std::max(max_tokens, kWindowTokens), N = (size_t) g.n_embd,
                 channels = (size_t) g.gdp_conv_channels(), attention = (size_t) (g.n_head * g.head_dim),
                 widest = std::max({(size_t) g.n_ff, (size_t) g.n_ff_exp, attention, 2 * N}),
                 K = (size_t) g.n_expert_used, experts = (g.layers.size() + 1) * (size_t) g.n_expert;
    // the most entries that native_expert_grouped and run_relu_experts compute at once
    size_t grouped = (size_t) kWindowTokens * K, prompt_grouped = 0;
    for (const LayerWeights& l : weights_.layers()) {
        const bool has_prompt_kernels = prefill::has_relu_expert_kernels(l.moe.expert);
        has_prompt_experts_.push_back(has_prompt_kernels);
        if (has_prompt_kernels)
            prompt_grouped = std::min(T, (size_t) kPromptGroupedTokens) * K;
        else if (l.moe.router)
            grouped = std::min(T, (size_t) kGroupedTokens) * K;
    }
    has_prompt_experts_.push_back(false);   // the drafter's, one token at a time
    const size_t entries = std::max(grouped, prompt_grouped);
    max_tokens_ = (int) T;
    const auto add_inputs = [&](GdpInputs& in, size_t n) {
        return add_buffer(in.raw, n * channels) && add_buffer(in.qkv, n * channels) &&
               add_buffer(in.decay, n * (size_t) g.gdp_heads) &&
               add_buffer(in.beta, n * (size_t) (kGdpUpdates * g.gdp_heads));
    };
    void *embeddings_on_gpu = nullptr, *keep_on_gpu = nullptr;
    stream_ = core::gpu_stream_create();
    host_embeddings_ = (uint8_t*) core::gpu_host_alloc_mapped(T * weights_.get_embedding_bytes(), &embeddings_on_gpu);
    host_keep_ = (int32_t*) core::gpu_host_alloc_mapped(kWindowTokens * sizeof(int32_t), &keep_on_gpu);
    host_embeddings_on_gpu_ = (uint8_t*) embeddings_on_gpu;
    host_keep_on_gpu_ = (int32_t*) keep_on_gpu;
    uint8_t *find = nullptr, *attend = nullptr, *expert = nullptr;
    bool ok = stream_ && host_embeddings_ && host_keep_ && add_buffer(row_ids_, T) &&
              add_buffer(streams_, T * (size_t) g.streams * N) && add_buffer(x_, T * N) &&
              add_buffer(routed_x_, T * N) && add_buffer(update_, T * N) && add_buffer(wide_, T * widest) &&
              add_buffer(mixed_, T * widest) &&
              add_buffer(small_, T * std::max((size_t) g.n_expert, (size_t) (2 * g.head_dim + g.idx_key_dim))) &&
              add_buffer(x_q8_, T * widest / 32 * kQ81Block) && add_buffer(x_f16_, T * widest) &&
              add_inputs(prompt_inputs_, T) &&
              add_buffer(cells_, T * kTopK) && add_buffer(expert_ids_, T * K) && add_buffer(expert_weights_, T * K) &&
              add_buffer(expert_out_, entries * (size_t) g.latent_dim) &&
              add_buffer(logits_, (size_t) kWindowTokens * (size_t) g.n_vocab) &&
              add_buffer(find, get_find_cells_scratch_bytes(context, (int) T)) &&
              add_buffer(attend, get_attend_scratch_bytes((int) T)) &&
              add_buffer(expert, kernels::native_expert_scratch_bytes((int64_t) grouped, g.n_ff_exp)) &&
              add_buffer(expert_inner_, prompt_grouped * (size_t) g.n_ff_exp) &&
              add_buffer(groups_.expert, entries) && add_buffer(groups_.start, entries + 1) &&
              add_buffer(groups_.entry, entries) && add_buffer(groups_.token, entries) &&
              add_buffer(groups_.count, 1) && add_buffer(groups_.tile_count, 1) &&
              add_buffer(groups_.tile, (size_t) kernels::count_most_tiles((int64_t) entries, g.n_expert)) &&
              add_buffer(addresses_, experts) && add_buffer(on_gpu_, experts) &&
              add_buffer(window_routes_, g.layers.size() * (size_t) kWindowTokens * K);
    if (weights_.drafter())
        ok = ok && add_buffer(window_hidden_, (size_t) kWindowTokens * N) && add_buffer(hidden_, (T + 1) * N) &&
             add_buffer(joined_, T * N) && add_buffer(guess_, 1) &&
             add_buffer(draft_routes_, (size_t) kWindowTokens * K);
    find_scratch_ = find;
    attend_scratch_ = attend;
    expert_scratch_ = expert;
    step_inputs_.resize(g.layers.size());
    for (size_t l = 0; ok && l < g.layers.size(); ++l)
        ok = g.layers[l].mixer != Mixer::Gdp || add_inputs(step_inputs_[l], kWindowTokens);
    int64_t largest = 0;   // matrix that a prompt's product unpacks
    for (const LayerWeights& l : weights_.layers())
        for (const Matrix& m : {l.gdp.qkv, l.gdp.out, l.mqa.q, l.mqa.out, l.ff_up, l.ff_down, l.moe.latent_up})
            largest = std::max(largest, (int64_t) m.n_out * (m.n_in + kPadding));
    if (const auto* drafter = weights_.drafter())
        largest = std::max(largest, (int64_t) drafter->join.n_out * (drafter->join.n_in + kPadding));
    if (ok && !prompt_products_.init(stream_, largest, err))
        return false;
    std::vector<int32_t> ids(T);
    std::iota(ids.begin(), ids.end(), 0);
    const std::vector<int32_t> no_routes(g.layers.size() * (size_t) kWindowTokens * K, -1);
    if (!ok || !core::gpu_copy(row_ids_, ids.data(), T * sizeof(int32_t)) ||
        !core::gpu_copy(window_routes_, no_routes.data(), no_routes.size() * sizeof(int32_t))) {
        err = "the GPU has no room for the working buffers of " + std::to_string(T) + " tokens";
        return false;
    }
    prepare_prompt_products();
    return true;
}

template <class T> bool Model::add_buffer(T*& p, size_t count) {
    p = (T*) core::gpu_alloc(count * sizeof(T));
    if (!p)
        return false;
    buffers_.push_back(p);
    buffer_bytes_ += count * sizeof(T);
    return true;
}

void Model::prepare_prompt_products() {
    const Geometry& g = geometry();
    bool has_gdp = false, has_mqa = false, has_moe = false;
    for (size_t l = 0; l < g.layers.size(); ++l) {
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
}

bool Model::set_expert_addresses(const std::vector<const uint8_t*>& at, std::string& err) {
    const Geometry& g = geometry();
    const size_t layers = g.layers.size() + (weights_.drafter() != nullptr);
    std::vector<int32_t> on_gpu;
    lacks_experts_.assign(g.layers.size() + 1, false);
    for (size_t i = 0; i < at.size(); ++i) {
        on_gpu.push_back(at[i] ? 0 : -1);
        if (!at[i] && i / (size_t) g.n_expert < layers)
            lacks_experts_[i / (size_t) g.n_expert] = true;
    }
    if (at.size() == layers * (size_t) g.n_expert && wait() &&
        core::gpu_copy(addresses_, at.data(), at.size() * sizeof(at[0])) &&
        core::gpu_copy(on_gpu_, on_gpu.data(), on_gpu.size() * sizeof(int32_t)))
        return true;
    err = "the table of the experts' places could not be written";
    return false;
}

void Model::run(const std::vector<Window>& windows, const int32_t* tokens) {
    const int n = count_tokens(windows);
    embed(tokens, n);
    for (size_t l = 0; l < geometry().layers.size(); ++l)
        run_layer(windows, l);
    finish(n);
    if (weights_.drafter() && n <= kWindowTokens)
        copy_rows(window_hidden_, x_, n);
}

void Model::embed(const int32_t* tokens, int n) {
    embed_tokens(tokens, n, x_);
    residual_init(streams_, x_, n, stream_);
    pending_ = {};
}

void Model::embed_tokens(const int32_t* tokens, int n, float* out) {
    wait();   // queued work may still read host_embeddings_
    weights_.copy_embeddings(tokens, n, host_embeddings_);
    kernels::iq_embed_rows(weights_.get_embedding_type(), host_embeddings_on_gpu_, weights_.get_embedding_bytes(),
                           row_ids_, n, geometry().n_embd, out, stream_);
}

void Model::run_layer(const std::vector<Window>& windows, size_t layer) {
    const int n = count_tokens(windows);
    const LayerWeights& w = weights_.layers()[layer];
    const Layer kind = geometry().layers[layer];
    // the routed experts read the residual from before the mixer
    step_residual({w.mixer.read, w.mixer.norm, x_},
                  kind.ff == FeedForward::Moe ? ResidualRead{w.moe.read, w.moe.norm, routed_x_} : ResidualRead{}, n);
    if (kind.mixer == Mixer::Gdp) {
        run_gdp(windows, layer);
    } else {
        std::vector<CacheRows> caches;
        for (const Window& win : windows)
            caches.push_back({win.conversation->mqa[layer], win.first, win.row, win.n});
        run_mqa(caches, w.mqa);
    }
    write_next(w.mixer);
    if (kind.ff == FeedForward::None)
        return;
    step_residual({w.ff.read, w.ff.norm, x_}, {}, n);
    run_dense(w, n);
    if (kind.ff == FeedForward::Moe)
        run_experts(w.moe, layer, n, n <= kWindowTokens ? window_routes_ + layer * (size_t) (kWindowTokens *
                                                              geometry().n_expert_used) : expert_ids_);
    write_next(w.ff);
}

void Model::finish(int n) { step_residual({weights_.head_read(), weights_.head_norm(), x_}, {}, n); }

float* Model::get_streams(int n) {
    if (pending_.update)
        step_residual({}, {}, n);
    return streams_;
}

void Model::step_residual(const ResidualRead& read, const ResidualRead& read2, int n) {
    residual_step(streams_, pending_, read, read2, (float) geometry().rms_eps, n, stream_);
    pending_ = {};
}

void Model::run_gdp(const std::vector<Window>& windows, size_t layer) {
    const Geometry& g = geometry();
    const GdpWeights& w = weights_.layers()[layer].gdp;
    const int n = count_tokens(windows), heads = (int) g.gdp_heads, key_heads = heads * (int) (1 + kGdpUpdates);
    const GdpInputs in = n > kWindowTokens ? prompt_inputs_ : step_inputs_[layer];
    multiply(w.qkv, x_, in.raw, n);
    multiply(w.alpha, nullptr, wide_, n);
    kernels::gdn_gate(wide_, w.dt, w.decay, in.decay, n, heads, stream_);
    multiply(w.beta, nullptr, in.beta, n);
    kernels::sigmoid_inplace(in.beta, (int64_t) n * w.beta.n_out, stream_);
    multiply(w.gate, nullptr, wide_, n);
    for (const Window& win : windows) {
        const ConversationState::Gdp& c = win.conversation->gdp[layer];
        const GdpInputs own = skip_rows(in, win.row);
        const size_t outputs = (size_t) win.row * (size_t) w.gate.n_out;
        kernels::gdn_conv_l2_multi(c.history, own.raw, w.conv, own.qkv, (int) g.gdp_conv_channels(), key_heads,
                                   kConvEps, win.n, stream_);
        gdp_scan(c.state, {own.qkv, own.decay, own.beta, wide_ + outputs}, w.norm, (float) g.rms_eps, mixed_ + outputs,
                 win.n, win.keep, stream_);
        if (win.keep)
            commit_history(c, own.raw, win.n, win.row);
    }
    multiply(w.out, mixed_, update_, n);
}

void Model::keep_tokens(const ConversationState& c, int n, int row) {
    for (size_t l = 0; l < geometry().layers.size(); ++l) {
        if (geometry().layers[l].mixer != Mixer::Gdp)
            continue;
        const GdpInputs in = skip_rows(step_inputs_[l], row);
        gdp_scan(c.gdp[l].state, {in.qkv, in.decay, in.beta, nullptr}, nullptr, 0.0f, nullptr, n, true, stream_);
        commit_history(c.gdp[l], in.raw, n, row);
    }
}

void Model::commit_history(const ConversationState::Gdp& c, const float* raw, int n, int row) {
    host_keep_[row] = n;   // (run waited for the kernels that read the last one)
    kernels::gdn_conv_commit(c.history, raw, (int) geometry().gdp_conv_channels(), host_keep_on_gpu_ + row, stream_);
}

Model::GdpInputs Model::skip_rows(const GdpInputs& in, int row) const {
    const Geometry& g = geometry();
    const int64_t channels = row * g.gdp_conv_channels(), heads = row * g.gdp_heads;
    return {in.raw + channels, in.qkv + channels, in.decay + heads, in.beta + kGdpUpdates * heads};
}

void Model::store_mqa(const std::vector<CacheRows>& caches, const MqaWeights& w) {
    const Geometry& g = geometry();
    const int n = caches.back().row + caches.back().n;
    const size_t D = (size_t) g.head_dim, I = (size_t) w.index_k.n_out;
    float *const k = small_, *const v = k + (size_t) n * D, *const index_key = v + (size_t) n * D;
    multiply(w.k, x_, k, n);
    multiply(w.v, nullptr, v, n);
    multiply(w.index_k, nullptr, index_key, n);
    normalize_layer(index_key, w.index_k_norm, w.index_k_bias, w.index_k.n_out, (float) g.indexer_eps, index_key, n,
                    stream_);
    for (const CacheRows& c : caches) {
        const size_t row = (size_t) c.row;
        store_cells(c.cache, c.first, k + row * D, v + row * D, index_key + row * I, c.n, stream_);
    }
}

void Model::run_mqa(const std::vector<CacheRows>& caches, const MqaWeights& w) {
    const Geometry& g = geometry();
    const int n = caches.back().row + caches.back().n;
    store_mqa(caches, w);
    multiply(w.q, nullptr, wide_, n);   // (of x_ too)
    const auto searches = [](const CacheRows& c) { return c.first + c.n > kTopK; };
    if (std::any_of(caches.begin(), caches.end(), searches)) {
        float *const query = mixed_, *const heads = small_;   // (k, v and index_key are stored)
        normalize_layer(x_, w.index_q_norm, w.index_q_bias, (int) g.n_embd, (float) g.indexer_eps, update_, n, stream_);
        multiply(w.index_q, update_, query, n);
        // (llama.cpp divides these weights by sqrt(512), which does not change the cells found)
        multiply_f32(w.index_heads, x_, (int) g.n_embd, (int) g.idx_heads, heads, n, stream_);
        for (const CacheRows& c : caches)
            if (searches(c))
                find_cells(c.cache.index, c.first, query + (size_t) c.row * (size_t) w.index_q.n_out,
                           heads + (int64_t) c.row * g.idx_heads, cells_ + (size_t) c.row * kTopK, c.n, find_scratch_,
                           stream_);
    }
    for (const CacheRows& c : caches) {
        const size_t row = (size_t) c.row, width = (size_t) w.q.n_out;
        attend(c.cache.kv, c.first, wide_ + row * width, searches(c) ? cells_ + row * kTopK : nullptr,
               mixed_ + row * width, c.n, attend_scratch_, stream_);
    }
    multiply(w.out, mixed_, update_, n);
}

void Model::run_dense(const LayerWeights& w, int n) {
    multiply(w.ff_up, x_, wide_, n);
    apply_activation(wide_, (int64_t) n * w.ff_up.n_out, stream_);
    multiply(w.ff_down, wide_, update_, n);
}

void Model::run_experts(const MoeWeights& w, size_t layer, int n, int32_t* ids) {
    const Geometry& g = geometry();
    const int K = (int) g.n_expert_used, latent = (int) g.latent_dim;
    if (n > kWindowTokens)
        prompt_products_.f32(routed_x_, w.router, small_, n, g.n_expert, g.n_embd);
    else
        multiply_f32(w.router, routed_x_, (int) g.n_embd, (int) g.n_expert, small_, n, stream_);
    route_experts(small_, w.router_bias, g.expert_scale, ids, expert_weights_, n, stream_);
    const bool is_drafter = layer == g.layers.size();
    if (!is_drafter)
        kernels::count_routing(ids, n, K, K, (int) layer, stream_);
    multiply(w.latent_down, routed_x_, wide_, n);
    const bool is_prompt = n > kWindowTokens && has_prompt_experts_[layer];
    if (is_prompt)
        kernels::f32_to_f16_bulk(wide_, x_f16_, (int64_t) n * latent, stream_);
    else
        kernels::quantize_q8_1_rows(wide_, n, latent, x_q8_, stream_);
    const bool lacks_some = lacks_experts_[layer], needs_cpu = lacks_some && !is_drafter && cpu_experts_;
    if (needs_cpu)
        cpu_experts_->publish((int) layer, wide_, ids, expert_weights_, on_gpu_ + layer * (size_t) g.n_expert, n,
                              stream_);
    const int most = is_prompt ? kPromptGroupedTokens : kGroupedTokens;
    for (int t = 0; t < n; t += most) {
        const int rows = std::min(most, n - t), entries = rows * K;
        if (lacks_some)   // (the entries the GPU leaves out write no row)
            core::gpu_memset_async(expert_out_, 0, (size_t) entries * (size_t) latent * sizeof(float), stream_);
        kernels::group_experts(ids + (size_t) t * K, entries, K, addresses_ + layer * (size_t) g.n_expert,
                               (int) g.n_expert, groups_, stream_);
        if (is_prompt)
            prefill::run_relu_experts(w.expert, groups_, entries, (int) g.n_expert, x_f16_ + (size_t) t * latent,
                                      expert_inner_, expert_out_, stream_);
        else
            kernels::native_expert_grouped(w.expert, groups_.expert, groups_.start, groups_.count, groups_.entry,
                                           groups_.token, std::min((int64_t) entries, g.n_expert), entries,
                                           x_q8_ + (size_t) t * (size_t) latent / 32 * kQ81Block, expert_scratch_,
                                           expert_out_, stream_);
        kernels::native_moe_combine_multi(expert_out_, expert_weights_ + (size_t) t * K, nullptr,
                                          mixed_ + (size_t) t * (size_t) latent, latent, K, rows, stream_);
    }
    if (needs_cpu)
        cpu_experts_->add_answer(mixed_, n, stream_);
    kernels::rms_norm_weighted(mixed_, w.routed_norm, n, latent, (float) g.rms_eps, stream_);
    multiply(w.latent_up, mixed_, wide_, n);
    kernels::add_inplace(update_, wide_, (int64_t) n * g.n_embd, stream_);
}

bool Model::copy_window_routes(std::vector<int32_t>& ids) const {
    ids.resize(geometry().layers.size() * (size_t) (kWindowTokens * geometry().n_expert_used));
    return wait() && core::gpu_copy(ids.data(), window_routes_, ids.size() * sizeof(int32_t));
}

const float* Model::compute_logits(int token, int n) {
    multiply(weights_.head(), x_ + (size_t) token * (size_t) geometry().n_embd, logits_, n);
    return logits_;
}

void Model::multiply(const Matrix& m, const float* x, float* y, int n) {
    if (n > kWindowTokens) {
        if (x)
            kernels::f32_to_f16_bulk(x, x_f16_, (int64_t) n * m.n_in, stream_);
        prompt_products_.native(x_f16_, m.type, m.rows, y, n, m.n_out, m.n_in);
        return;
    }
    if (x) {
        last_x_ = x;
        is_x_q8_ = false;
    }
    if (m.type == kBf16) {
        kernels::bf16_gemv_fp32_mmvf_multi(last_x_, m.n_in, (const uint16_t*) m.rows, y, m.n_out, m.n_in, m.n_out, n,
                                           stream_);
        return;
    }
    if (!std::exchange(is_x_q8_, true))
        kernels::quantize_q8_1_rows(last_x_, n, m.n_in, x_q8_, stream_);
    // (native_mmvq reads a row once for all tokens; it lacks a few of iq_mmvq's types)
    const auto product = kernels::native_mmvq_supported(m.type) ? kernels::native_mmvq : kernels::iq_mmvq;
    product(m.type, m.rows, x_q8_, y, m.n_in, m.n_out, n, stream_);
}

bool Model::wait() const { return core::gpu_stream_synchronize(stream_); }

}  // namespace strata::nemochonk
