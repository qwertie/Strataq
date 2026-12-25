// src/models/nemochonk/weights.cpp - see include/strata/models/nemochonk/weights.hpp.
#include "strata/models/nemochonk/weights.hpp"

#include "strata/base/settings.hpp"
#include "strata/models/nemochonk/read_geometry.hpp"

#include <stdexcept>

namespace strata::nemochonk {
namespace {

constexpr uint32_t kNvfp4 = 40;

}  // namespace

bool Weights::load(const std::string& path, const std::string& drafter, std::string& err) {
    try {
        err = read_geometry(open(path), geometry_);
        if (!err.empty())
            return false;
        keeps_bf16_ = settings().is_on("keep-bf16", false);
        const Geometry& g = geometry_;
        layers_.resize(g.layers.size());   // (fill writes into it)
        experts_.resize(g.layers.size());
        for (size_t l = 0; l < layers_.size(); ++l)
            place_layer(l, "blk." + std::to_string(l) + ".");
        place_floats(head_read_, "hc_head_read.weight", {g.streams});
        place_floats(head_norm_, "output_norm.weight", {g.n_embd});
        place_matrix(head_, {{"output.weight", g.n_vocab}}, g.n_embd);
        set_embedding("token_embd.weight", g.n_embd, g.n_vocab);
        if (!drafter.empty()) {
            open(drafter);
            place_drafter(drafter_, find_layer_of("nextn.eh_proj.weight"), experts_.emplace_back());
            has_drafter_ = true;
        }
        fill();
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

void Weights::place_layer(size_t layer, const std::string& p) {
    const Geometry& g = geometry_;
    const Layer kind = g.layers[layer];
    LayerWeights& w = layers_[layer];
    place_residual(w.mixer, p, "hc_attn", "attn_norm.weight");
    if (kind.mixer == Mixer::Gdp)
        place_gdp(w.gdp, p);
    else
        place_mqa(w.mqa, p);
    if (kind.ff == FeedForward::None)
        return;
    place_residual(w.ff, p, "hc_ffn", "ffn_norm.weight");
    if (kind.ff == FeedForward::Dense) {
        place_matrix(w.ff_up, {{p + "ffn_up.weight", g.n_ff}}, g.n_embd);
        place_matrix(w.ff_down, {{p + "ffn_down.weight", g.n_embd}}, g.n_ff);
        return;
    }
    place_floats(w.moe.read, p + "hc_moe_read.weight", {g.streams});
    place_experts(w, p, experts_[layer]);
}

void Weights::place_residual(ResidualWeights& w, const std::string& p, const std::string& half,
                             const std::string& norm) {
    const Geometry& g = geometry_;
    place_floats(w.read, p + half + "_read.weight", {g.streams});
    place_floats(w.norm, p + norm, {g.n_embd});
    place_floats(w.mix, p + half + "_mix.weight", {g.streams, g.streams});
    place_floats(w.write, p + half + "_write.weight", {g.streams});
}

void Weights::place_gdp(GdpWeights& w, const std::string& p) {
    const Geometry& g = geometry_;
    const int64_t N = g.n_embd, heads = g.gdp_heads, width = heads * g.gdp_value_dim;
    place_matrix(w.qkv, {{p + "attn_q.weight", heads * g.gdp_key_dim},
                         {p + "attn_k.weight", kGdpUpdates * heads * g.gdp_key_dim},
                         {p + "attn_v.weight", kGdpUpdates * width}}, N);
    place_matrix(w.alpha, {{p + "ssm_alpha.weight", heads}}, N);
    place_matrix(w.beta, {{p + "ssm_beta.weight", kGdpUpdates * heads}}, N);
    place_matrix(w.gate, {{p + "attn_gate.weight", width}}, N);
    place_matrix(w.out, {{p + "attn_output.weight", N}}, width);
    place_floats(w.conv, p + "ssm_conv1d.weight", {g.gdp_taps, g.gdp_conv_channels()});
    place_floats(w.dt, p + "ssm_dt.bias", {heads});
    place_floats(w.decay, p + "ssm_a.weight", {heads});
    place_floats(w.norm, p + "ssm_norm.weight", {width});
}

void Weights::place_mqa(MqaWeights& w, const std::string& p) {
    const Geometry& g = geometry_;
    const int64_t N = g.n_embd;
    const int64_t width = g.n_head * g.head_dim, index_width = g.idx_heads * g.idx_key_dim;
    place_matrix(w.q, {{p + "attn_q.weight", width}}, N);
    place_matrix(w.k, {{p + "attn_k.weight", g.head_dim}}, N);
    place_matrix(w.v, {{p + "attn_v.weight", g.head_dim}}, N);
    place_matrix(w.out, {{p + "attn_output.weight", N}}, width);
    place_matrix(w.index_q, {{p + "indexer.attn_q_b.weight", index_width}}, N);
    place_matrix(w.index_k, {{p + "indexer.attn_k.weight", g.idx_key_dim}}, N);
    place_floats(w.index_heads, p + "indexer.proj.weight", {N, g.idx_heads});
    place_floats(w.index_q_norm, p + "indexer.q_norm.weight", {N});
    place_floats(w.index_q_bias, p + "indexer.q_norm.bias", {N});
    place_floats(w.index_k_norm, p + "indexer.k_norm.weight", {g.idx_key_dim});
    place_floats(w.index_k_bias, p + "indexer.k_norm.bias", {g.idx_key_dim});
}

void Weights::place_experts(LayerWeights& w, const std::string& p, core::ExpertFileLayout& e) {
    const Geometry& g = geometry_;
    const int64_t N = g.n_embd;
    place_matrix(w.ff_up, {{p + "ffn_up_shexp.weight", g.n_ff_exp}}, N);
    place_matrix(w.ff_down, {{p + "ffn_down_shexp.weight", N}}, g.n_ff_exp);
    place_floats(w.moe.norm, p + "ffn_pre_exp_norm.weight", {N});
    place_floats(w.moe.router, p + "ffn_gate_inp.weight", {N, g.n_expert});
    place_floats(w.moe.router_bias, p + "exp_probs_b.bias", {g.n_expert});
    place_floats(w.moe.routed_norm, p + "ffn_routed_norm.weight", {g.latent_dim});
    place_matrix(w.moe.latent_down, {{p + "ffn_latent_down.weight", g.latent_dim}}, N);
    place_matrix(w.moe.latent_up, {{p + "ffn_latent_up.weight", N}}, g.latent_dim);
    const Tensor& up = find(p + "ffn_up_exps.weight", {g.latent_dim, g.n_ff_exp, g.n_expert});
    const Tensor& down = find(p + "ffn_down_exps.weight", {g.n_ff_exp, g.latent_dim, g.n_expert});
    if (up.info->type == kNvfp4 || down.info->type == kNvfp4 ||
        !kernels::native_expert_supported((int) up.info->type, (int) down.info->type, g.latent_dim, g.n_ff_exp))
        throw std::runtime_error(p + "ffn_*_exps are " + up.info->type_name() + " and " +
                                 down.info->type_name() + ", which no kernel of this engine takes together");
    w.moe.expert = kernels::native_relu_expert_layout((int) up.info->type, (int) down.info->type, g.latent_dim,
                                                      g.n_ff_exp, kReluLimit);
    e.n_exp = (int) g.n_expert;
    e.blob = w.moe.expert.bytes;
    const uint64_t up_bytes = w.moe.expert.down_off;
    const auto place_expert = [&](int matrix, const Tensor& t, uint64_t at, uint64_t bytes) {
        e.file[matrix] = (int) t.file_index;
        e.off[matrix] = t.file->data_start() + t.info->offset;
        e.bytes[matrix] = e.stride[matrix] = bytes;
        e.tr[matrix] = at;
    };
    place_expert(1, up, 0, up_bytes);
    place_expert(2, down, up_bytes, e.blob - up_bytes);
}

void Weights::place_drafter(DrafterWeights& w, const std::string& p, core::ExpertFileLayout& experts) {
    const int64_t N = geometry_.n_embd;
    place_floats(w.embedding_norm, p + "nextn.enorm.weight", {N});
    place_floats(w.hidden_norm, p + "nextn.hnorm.weight", {N});
    place_floats(w.out_norm, p + "nextn.shared_head_norm.weight", {N});
    place_matrix(w.join, {{p + "nextn.eh_proj.weight", N}}, 2 * N);
    place_floats(w.layer.mixer.norm, p + "attn_norm.weight", {N});
    place_floats(w.layer.ff.norm, p + "ffn_norm.weight", {N});
    place_mqa(w.layer.mqa, p);
    place_experts(w.layer, p, experts);
}

}  // namespace strata::nemochonk
