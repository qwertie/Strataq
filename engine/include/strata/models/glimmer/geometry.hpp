// include/strata/models/glimmer/geometry.hpp - the shape of a Muse Glimmer model (GGUF architecture `muse-glimmer`),
// which read_geometry.hpp reads from a file.
//
// Every layer is attention, then a dense SwiGLU feed-forward.  Each half normalizes the residual, computes its update,
// normalizes that too and adds it.  32 query heads share 2 key and value heads; queries and keys are normalized, and a
// sigmoid gate made from the layer's input scales what the attention gives.  Three of four layers attend to the last
// `window` tokens only, and turn queries and keys by their position (RoPE); the others see all tokens and have no
// position encoding.
//
// Dependency-free on purpose: the kernels include it.
#pragma once

#include <cstdint>
#include <vector>

namespace strata::glimmer {

/// llama.cpp's muse-glimmer.cpp fixes it too: the eps of the norms of the updates.
inline constexpr float kUpdateEps = 1e-8f;

/// The defaults are Muse-Glimmer-1.5-30B's; the GGUF key each field is read from is named beside it.
struct Geometry {
    int64_t n_embd = 6656;            ///< embedding_length
    int64_t n_vocab = 202048;         ///< the embedding's rows
    int64_t n_ff = 19968;             ///< feed_forward_length
    int64_t n_head = 32;              ///< attention.head_count
    int64_t n_head_kv = 2;            ///< attention.head_count_kv
    int64_t head_dim = 128;           ///< attention.key_length (= attention.value_length)
    int64_t window = 2048;            ///< attention.sliding_window: the tokens a windowed layer sees, with its own
    double rope_base = 500000;        ///< rope.freq_base
    double rms_eps = 1e-5;            ///< attention.layer_norm_rms_epsilon
    double logit_scale = 0.1961161345243454;   ///< logit_scale
    double logit_cap = 20;            ///< final_logit_softcapping: the scores level off towards it
    std::vector<bool> is_windowed;    ///< per layer: attention.sliding_window_pattern

    int64_t n_layers() const { return (int64_t) is_windowed.size(); }
};

}  // namespace strata::glimmer
