// include/strata/models/nemochonk/weights.hpp - a Mistral 5 NemoChonk model's weights: the dense ones in one GPU
// buffer, and where the files hold the routed experts, which the paged engine's pools read themselves.
#pragma once

#include "strata/common/experts/expert_files.hpp"
#include "strata/common/kernels/iq_kernels.hpp"
#include "strata/models/common/dense_weights.hpp"
#include "strata/models/nemochonk/geometry.hpp"

#include <string>
#include <vector>

namespace strata::nemochonk {

using models::Matrix;

/// How one half of a layer (its mixer or its feed-forward) reads the residual's streams and writes to them
/// (kernels/residual.hpp).
struct ResidualWeights {
    const float *read = nullptr, *norm = nullptr, *mix = nullptr, *write = nullptr;
};

struct GdpWeights {
    Matrix qkv;                  ///< the queries' rows, then the keys' and the values' of every update
    Matrix alpha, beta, gate, out;
    const float *conv = nullptr, *dt = nullptr, *decay = nullptr, *norm = nullptr;
};

struct MqaWeights {
    Matrix q, k, v, out;
    Matrix index_q, index_k;
    const float *index_heads = nullptr;   ///< [4][n_embd]: the weight of each of the indexer's heads
    const float *index_q_norm = nullptr, *index_q_bias = nullptr, *index_k_norm = nullptr, *index_k_bias = nullptr;
};

struct MoeWeights {
    const float *read = nullptr, *norm = nullptr;     ///< the routed experts' own read of the residual
    const float *router = nullptr, *router_bias = nullptr, *routed_norm = nullptr;
    Matrix latent_down, latent_up;
    kernels::NativeExpertLayout expert;   ///< a routed expert's weights in the pools' pages
};

struct LayerWeights {
    ResidualWeights mixer, ff;
    GdpWeights gdp;              ///< Mixer::Gdp's
    MqaWeights mqa;              ///< Mixer::Mqa's
    Matrix ff_up, ff_down;       ///< a dense layer's, or the shared expert's
    MoeWeights moe;              ///< FeedForward::Moe's
};

/// The drafter: one MQA layer with experts, which reads the next token's embedding and the hidden state before it and
/// makes the hidden state that the model's own head scores for the token after.
struct DrafterWeights {
    const float *embedding_norm = nullptr, *hidden_norm = nullptr, *out_norm = nullptr;
    Matrix join;                 ///< of an embedding followed by a hidden state
    LayerWeights layer;          ///< its norms and matrices; it has one stream, so nothing to read or write there
};

class Weights : public models::DenseWeights {
public:
    /// Opens the model of GGUF file `path` (any of its parts) and copies its dense weights to the current GPU, BF16
    /// matrices as Q8_0 unless the setting keep-bf16 is on; those of the drafter in GGUF file `drafter` too, unless it
    /// is empty.  False (and `err`) when a weight is missing or no kernel takes it.
    bool load(const std::string& path, const std::string& drafter, std::string& err);

    const Geometry& geometry() const { return geometry_; }
    const std::vector<LayerWeights>& layers() const { return layers_; }
    /// Gets the drafter's weights; null without one.
    const DrafterWeights* drafter() const { return has_drafter_ ? &drafter_ : nullptr; }
    const float* head_read() const { return head_read_; }
    const float* head_norm() const { return head_norm_; }
    const Matrix& head() const { return head_; }
    /// Gets where the routed experts of each layer are in get_file_paths, those of the drafter's layer last; a layer
    /// without experts has 0 of them.
    const std::vector<core::ExpertFileLayout>& get_expert_files() const { return experts_; }

private:
    // Each gives a place to the tensors whose names start with `p`.

    void place_layer(size_t layer, const std::string& p);
    void place_residual(ResidualWeights& w, const std::string& p, const std::string& half, const std::string& norm);
    void place_gdp(GdpWeights& w, const std::string& p);
    void place_mqa(MqaWeights& w, const std::string& p);
    /// Places a layer's shared expert and what its routed experts need beside their own weights, whose places in the
    /// files go to `e`.
    void place_experts(LayerWeights& w, const std::string& p, core::ExpertFileLayout& e);
    void place_drafter(DrafterWeights& w, const std::string& p, core::ExpertFileLayout& experts);

    Geometry geometry_;
    std::vector<LayerWeights> layers_;
    DrafterWeights drafter_;
    bool has_drafter_ = false;
    const float *head_read_ = nullptr, *head_norm_ = nullptr;
    Matrix head_;
    std::vector<core::ExpertFileLayout> experts_;
};

}  // namespace strata::nemochonk
