// include/strata/models/nemochonk/geometry.hpp - the shape of a Mistral 5 NemoChonk model (GGUF architecture
// `nemochonk`), which read_geometry.hpp reads from a file.
//
// A layer is a mixer, then a feed-forward half that some layers lack:
//   - the mixer is GDP (Gated Delta Product: Qwen's recurrent GDN layer with kGdpUpdates state updates a token
//     instead of one, and value heads half as wide as its key heads) or MQA (attention with one K/V head and no
//     position encoding, over the kTopK cells an indexer picks);
//   - the feed-forward half is dense or MoE. The routed experts work in a narrower "latent" space, which one matrix
//     leads into and another out of, and read the residual from before the mixer; the shared expert reads it from
//     after the mixer.
// Every matrix pair has the activation relu(kReluLimit * tanh(x / kReluLimit))^2 between them, without a gate matrix.
//
// The layer kinds follow no interval (Qwen's do), so each layer has its own entry.
//
// Dependency-free on purpose: the kernels include it.
#pragma once

#include <cstdint>
#include <vector>

namespace strata::nemochonk {

/// Facts of the architecture that a GGUF does not state (llama.cpp's nemochonk.cpp fixes them too).
inline constexpr int64_t kGdpUpdates = 3;     ///< state updates (Householder products) per token
inline constexpr float kReluLimit = 16.0f;    ///< what the activation levels off towards, before it is squared

/// The id of [IMG], the token that stands at each of a picture's rows in a prompt.  (The server looks it up in the
/// tokenizer.)
inline constexpr int64_t kImageToken = 10;

enum class Mixer { Gdp, Mqa };
enum class FeedForward { None, Dense, Moe };

struct Layer {
    Mixer mixer = Mixer::Gdp;
    FeedForward ff = FeedForward::None;
};

/// The defaults are NemoChonk-Nano-95B's; the GGUF key each field is read from is named beside it.
struct Geometry {
    int64_t n_embd = 3072;            ///< embedding_length
    int64_t n_vocab = 262144;         ///< vocab_size
    int64_t streams = 3;              ///< hyper_connection.count: the residual's streams
    double rms_eps = 1e-5;            ///< attention.layer_norm_rms_epsilon
    double indexer_eps = 1e-6;        ///< attention.layer_norm_epsilon: the indexer's layer norms

    int64_t gdp_heads = 24;           ///< ssm.group_count (= ssm.time_step_rank)
    int64_t gdp_key_dim = 128;        ///< ssm.state_size: a head's query and key width
    int64_t gdp_value_dim = 64;       ///< ssm.inner_size / gdp_heads
    int64_t gdp_taps = 4;             ///< ssm.conv_kernel

    int64_t n_head = 16;              ///< attention.head_count: MQA's query heads
    int64_t head_dim = 256;           ///< attention.key_length (= attention.value_length)
    int64_t idx_heads = 4;            ///< attention.indexer.head_count
    int64_t idx_key_dim = 128;        ///< attention.indexer.key_length
    int64_t idx_top_k = 2048;         ///< attention.indexer.top_k

    int64_t n_ff = 12288;             ///< feed_forward_length: the dense layers' inner width
    int64_t n_expert = 512;           ///< expert_count
    int64_t n_expert_used = 10;       ///< expert_used_count
    int64_t latent_dim = 768;         ///< moe_latent_size
    int64_t n_ff_exp = 4096;          ///< expert_feed_forward_length: a routed or the shared expert's inner width
    float expert_scale = 3.16f;       ///< expert_weights_scale

    std::vector<Layer> layers;        ///< the trunk's (block_count less nextn_predict_layers)
    int64_t n_mtp_layers = 0;         ///< nextn_predict_layers: MTP drafter blocks after the trunk

    int64_t n_layers() const { return (int64_t) layers.size(); }
    int64_t count_layers(Mixer mixer) const {
        return count([=](const Layer& l) { return l.mixer == mixer; });
    }
    int64_t count_layers(FeedForward ff) const {
        return count([=](const Layer& l) { return l.ff == ff; });
    }
    /// Channels of GDP's convolution: the queries of one read and the keys and values of kGdpUpdates updates.
    int64_t gdp_conv_channels() const {
        return gdp_heads * (gdp_key_dim + kGdpUpdates * (gdp_key_dim + gdp_value_dim));
    }
    /// Values of one GDP layer's recurrent state.
    int64_t gdp_state_floats() const { return gdp_heads * gdp_key_dim * gdp_value_dim; }

private:
    template <class Matches> int64_t count(Matches matches) const {
        int64_t n = 0;
        for (const Layer& l : layers)
            n += matches(l);
        return n;
    }
};

}  // namespace strata::nemochonk
