// include/strata/models/nemochonk/read_geometry.hpp - reads a NemoChonk model's shape (geometry.hpp) from its GGUF
// metadata and checks it against the sizes this engine's kernels take.
#pragma once

#include "strata/common/artifact/gguf_reader.hpp"
#include "strata/models/nemochonk/geometry.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::nemochonk {

/// Fills `g` from the metadata shard `f`.  Returns "" or the first problem, naming its key: every key is required,
/// and one with a value this engine has no kernels for is refused (NemoChonk-Flash-422B's sizes, say).
inline std::string read_geometry(const GgufFile& f, Geometry& g);

// ---- implementation

namespace detail {

inline const std::string kPrefix = "nemochonk.";

/// Reads a per-layer list of `blocks` integers.
inline std::string read_layer_list(const GgufFile& f, const char* key, int64_t blocks, std::vector<int64_t>& out) {
    const MetaValue* v = f.get(kPrefix + key);
    if (!v)
        return "missing " + kPrefix + key;
    if (v->type != MetaType::ARRAY || (int64_t) v->items.size() != blocks)
        return kPrefix + key + " must list one entry for each of the " + std::to_string(blocks) + " blocks";
    out.clear();
    for (const MetaValue& item : v->items)
        out.push_back((int64_t) item.u);
    return {};
}

/// Tells what block `block` is made of from its entries in the three per-layer lists.
inline std::string get_layer(const Geometry& g, int64_t block, int64_t kv_heads, int64_t n_ff, int64_t n_ff_exp,
                             Layer& layer) {
    const std::string at = "[" + std::to_string(block) + "] = ";
    if (kv_heads != 0 && kv_heads != 1)
        return kPrefix + "attention.head_count_kv" + at + std::to_string(kv_heads) + ", it must be 0 (GDP) or 1 (MQA)";
    if (n_ff != 0 && n_ff_exp != 0)
        return kPrefix + "feed_forward_length" + at + std::to_string(n_ff) + ", but the block has experts too";
    if (n_ff != 0 && n_ff != g.n_ff)
        return kPrefix + "feed_forward_length" + at + std::to_string(n_ff) + ", the kernels take " +
               std::to_string(g.n_ff);
    if (n_ff_exp != 0 && n_ff_exp != g.n_ff_exp)
        return kPrefix + "expert_feed_forward_length" + at + std::to_string(n_ff_exp) + ", the kernels take " +
               std::to_string(g.n_ff_exp);
    layer.mixer = kv_heads ? Mixer::Mqa : Mixer::Gdp;
    layer.ff = n_ff_exp ? FeedForward::Moe : n_ff ? FeedForward::Dense : FeedForward::None;
    return {};
}

inline std::string read_layers(const GgufFile& f, Geometry& g) {
    int64_t blocks = 0;
    std::string err;
    if (!read_positive_int(f, kPrefix + "block_count", blocks, true, err) ||
        !read_positive_int(f, kPrefix + "nextn_predict_layers", g.n_mtp_layers, false, err))
        return err;
    if (g.n_mtp_layers >= blocks)
        return kPrefix + "nextn_predict_layers = " + std::to_string(g.n_mtp_layers) +
               " leaves no trunk in block_count = " + std::to_string(blocks);
    std::vector<int64_t> kv_heads, n_ff, n_ff_exp;
    err = read_layer_list(f, "attention.head_count_kv", blocks, kv_heads);
    if (err.empty())
        err = read_layer_list(f, "feed_forward_length", blocks, n_ff);
    if (err.empty())
        err = read_layer_list(f, "expert_feed_forward_length", blocks, n_ff_exp);
    for (int64_t b = 0; b < blocks && err.empty(); ++b) {
        Layer layer;
        err = get_layer(g, b, kv_heads[(size_t) b], n_ff[(size_t) b], n_ff_exp[(size_t) b], layer);
        const bool is_mtp = b >= blocks - g.n_mtp_layers;
        if (!is_mtp)
            g.layers.push_back(layer);
        else if (err.empty() && (layer.mixer != Mixer::Mqa || layer.ff != FeedForward::Moe))
            err = kPrefix + "block_count: MTP block " + std::to_string(b) + " is not an MQA and MoE block";
    }
    return err;
}

/// Checks the values that choose between formulas; the kernels compute one of each.
inline std::string check_formulas(const GgufFile& f) {
    const MetaValue* bias = f.get(kPrefix + "router_bias_space");
    if (!bias || bias->s != "score")
        return kPrefix + "router_bias_space must be \"score\" (the router's bias is added after the sigmoid)";
    const MetaValue* norm = f.get(kPrefix + "expert_weights_norm");
    if (!norm || norm->u == 0)
        return kPrefix + "expert_weights_norm must be true";
    const int64_t sigmoid = 2;   // llama.cpp's LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID
    const MetaValue* gating = f.get(kPrefix + "expert_gating_func");
    if (!gating || (int64_t) gating->u != sigmoid)
        return kPrefix + "expert_gating_func must be 2 (sigmoid)";
    // a floor under GDP's decay, which only the Flash model has
    if (f.get(kPrefix + "ssm.decay_min"))
        return kPrefix + "ssm.decay_min is set: the GDP kernels have no decay floor";
    return {};
}

}  // namespace detail

inline std::string read_geometry(const GgufFile& f, Geometry& g) {
    g = Geometry{};
    const MetaValue* arch = f.get("general.architecture");
    if (!arch)
        return "missing general.architecture";
    if (arch->s != "nemochonk")
        return "architecture is '" + arch->s + "', this engine requires 'nemochonk'";

    // the kernels are compiled for these sizes, which are Geometry's defaults
    const struct {
        const char* key;
        int64_t compiled;
    } sizes[] = {
        {"embedding_length", g.n_embd},
        {"hyper_connection.count", g.streams},
        {"ssm.group_count", g.gdp_heads},
        {"ssm.time_step_rank", g.gdp_heads},
        {"ssm.state_size", g.gdp_key_dim},
        {"ssm.inner_size", g.gdp_heads * g.gdp_value_dim},
        {"ssm.conv_kernel", g.gdp_taps},
        {"attention.head_count", g.n_head},
        {"attention.key_length", g.head_dim},
        {"attention.value_length", g.head_dim},
        {"attention.indexer.head_count", g.idx_heads},
        {"attention.indexer.key_length", g.idx_key_dim},
        {"attention.indexer.top_k", g.idx_top_k},
        {"moe_latent_size", g.latent_dim},
        {"expert_shared_count", 1},
    };
    std::string err;
    for (const auto& size : sizes) {
        int64_t value = 0;
        if (!read_positive_int(f, detail::kPrefix + size.key, value, true, err))
            return err;
        if (value != size.compiled)
            return detail::kPrefix + size.key + " = " + std::to_string(value) + ", the kernels take " +
                   std::to_string(size.compiled);
    }
    if (!read_positive_int(f, detail::kPrefix + "vocab_size", g.n_vocab, true, err) ||
        !read_positive_int(f, detail::kPrefix + "expert_count", g.n_expert, true, err) ||
        !read_positive_int(f, detail::kPrefix + "expert_used_count", g.n_expert_used, true, err))
        return err;
    if (g.n_expert_used > g.n_expert)
        return detail::kPrefix + "expert_used_count = " + std::to_string(g.n_expert_used) + " is more than the " +
               std::to_string(g.n_expert) + " experts";

    double scale = 0;
    const struct {
        const char* key;
        double* out;
    } numbers[] = {{"attention.layer_norm_rms_epsilon", &g.rms_eps},
                   {"attention.layer_norm_epsilon", &g.indexer_eps},
                   {"expert_weights_scale", &scale}};
    for (const auto& number : numbers) {
        const MetaValue* v = f.get(detail::kPrefix + number.key);
        if (!v || !v->is_num() || !(v->num() > 0))
            return detail::kPrefix + number.key + " must be a positive number";
        *number.out = v->num();
    }
    g.expert_scale = (float) scale;

    err = detail::check_formulas(f);
    return err.empty() ? detail::read_layers(f, g) : err;
}

}  // namespace strata::nemochonk
