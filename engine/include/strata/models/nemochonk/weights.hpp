// include/strata/models/nemochonk/weights.hpp - a Mistral 5 NemoChonk model's weights: the dense ones in one GPU
// buffer, and where the files hold the routed experts, which the paged engine's pools read themselves.
#pragma once

#include "strata/common/artifact/gguf_reader.hpp"
#include "strata/common/experts/expert_files.hpp"
#include "strata/common/kernels/iq_kernels.hpp"
#include "strata/models/nemochonk/geometry.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::nemochonk {

/// A matrix on the GPU: `n_out` rows of `n_in` weights of ggml type `type`.
struct Matrix {
    const uint8_t* rows = nullptr;
    int type = 0, n_in = 0, n_out = 0;
};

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

class Weights {
public:
    Weights() = default;
    ~Weights();
    Weights(const Weights&) = delete;
    Weights& operator=(const Weights&) = delete;

    /// Opens the model of GGUF file `path` (any of its parts) and copies its dense weights to the current GPU, those
    /// kept as BF16 converted to Q8_0.  False (and `err`) when a weight is missing or no kernel takes it.
    bool load(const std::string& path, std::string& err);

    const Geometry& geometry() const { return geometry_; }
    const std::vector<LayerWeights>& layers() const { return layers_; }
    const float* head_read() const { return head_read_; }
    const float* head_norm() const { return head_norm_; }
    const Matrix& head() const { return head_; }
    /// Copies the embedding rows of `tokens` to `out` as the file holds them (get_embedding_bytes each).
    void copy_embeddings(const int32_t* tokens, int n, uint8_t* out) const;
    size_t get_embedding_bytes() const;
    int get_embedding_type() const { return (int) embedding_->type; }

    uint64_t get_gpu_bytes() const { return gpu_bytes_; }
    std::vector<std::string> get_file_paths() const;
    /// Gets where the routed experts of each layer are in get_file_paths; a layer without experts has 0 of them.
    std::vector<core::ExpertFileLayout> get_expert_files() const;

private:
    struct Tensor {
        const TensorInfo* info = nullptr;
        const GgufFile* file = nullptr;
        size_t file_index = 0;
        const uint8_t* data() const { return file->tensor_data(*info); }
    };
    class Loader;

    std::vector<std::unique_ptr<GgufFile>> files_;
    Geometry geometry_;
    std::vector<LayerWeights> layers_;
    const float *head_read_ = nullptr, *head_norm_ = nullptr;
    Matrix head_;
    const TensorInfo* embedding_ = nullptr;
    const uint8_t* embedding_rows_ = nullptr;
    std::vector<core::ExpertFileLayout> experts_;
    void* memory_ = nullptr;
    uint64_t gpu_bytes_ = 0;
};

}  // namespace strata::nemochonk
