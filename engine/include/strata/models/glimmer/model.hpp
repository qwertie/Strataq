// include/strata/models/glimmer/model.hpp - runs Muse Glimmer on one GPU: a prompt's piece, or a step of a few tokens
// of one or more conversations.
#pragma once

#include "strata/common/kernels/prefill/gemm.hpp"
#include "strata/models/common/dense_weights.hpp"
#include "strata/models/common/kv_rows.hpp"
#include "strata/models/glimmer/geometry.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::glimmer {

using models::Matrix;

/// The most tokens of a step.
inline constexpr int kStepTokens = 8;

struct LayerWeights {
    const float *attention_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *attention_update_norm = nullptr;
    Matrix attention_in;    ///< the rows of the queries, the keys and the values
    Matrix attention_gate;  ///< (a matrix of its own: Unsloth's files often store it in another format)
    Matrix attention_out;
    const float *ff_norm = nullptr, *ff_update_norm = nullptr;
    Matrix ff_in;           ///< the rows of the SwiGLU's gate, then of its other factor
    Matrix ff_out;
};

class Weights final : public models::DenseWeights {
public:
    /// Copies the weights of the GGUF model at `path` to the current GPU.  False (and `err`) when one is missing or no
    /// kernel takes it.
    bool load(const std::string& path, std::string& err);

    const Geometry& geometry() const { return geometry_; }
    const std::vector<LayerWeights>& layers() const { return layers_; }
    const float* head_norm() const { return head_norm_; }
    const Matrix& head() const { return head_; }

private:
    Geometry geometry_;
    std::vector<LayerWeights> layers_;
    const float* head_norm_ = nullptr;
    Matrix head_;
};

/// `n` tokens of one conversation, from its position `first` on.
struct Window {
    const std::vector<models::KvRows>* kv = nullptr;   ///< per layer: the conversation's cells, a row a token
    int64_t first = 0;
    int n = 0;
};

class Model {
public:
    Model() = default;
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    /// Loads the GGUF model at `path` and makes the work buffers for runs of up to `max_tokens` tokens, all on the
    /// current GPU.  False (and `err`) when it cannot.
    bool load(const std::string& path, int max_tokens, std::string& err);

    const Geometry& geometry() const { return weights_.geometry(); }
    const Weights& weights() const { return weights_; }
    uint64_t get_gpu_bytes() const { return weights_.get_gpu_bytes() + buffer_bytes_; }

    /// Runs `tokens`, those of `windows` one after the other, and stores their cells.  More than kStepTokens take
    /// kernels made for prompts, which round differently.
    void run(const std::vector<Window>& windows, const int32_t* tokens);
    /// Gets the scores of every vocabulary token to follow token `token` + i of the last run, for i < `n` (at most
    /// kStepTokens): rows of Geometry::n_vocab floats on the GPU, valid until the next call.
    const float* compute_logits(int token, int n);

    /// Waits for the queued work.
    bool wait() const;
    void* stream() const { return stream_; }

    // the steps of run, for the comparison with llama.cpp (layer_compare.cpp)

    /// Starts a run: puts the tokens' embeddings into the residual.
    void start(const std::vector<Window>& windows, const int32_t* tokens);
    void run_layer(const std::vector<Window>& windows, size_t layer);
    /// Gets the residual of the last run, [n][n_embd] on the GPU.
    float* get_residual() const { return residual_; }

private:
    void run_attention(const std::vector<Window>& windows, size_t layer);
    void run_feed_forward(const LayerWeights& w);
    /// y = m * x for the run's tokens.
    void multiply(const Matrix& m, const float* x, float* y, int n);
    /// Adds the normalized `update` to the residual.
    void add_update(const float* update, const float* norm);

    template <class T> bool add_buffer(T*& p, size_t count);
    /// Makes a page-locked buffer that the GPU reads at `on_gpu`.
    template <class T> bool add_host_buffer(T*& p, T*& on_gpu, size_t count);

    Weights weights_;
    prefill::Gemm prompt_products_;
    void* stream_ = nullptr;
    int max_tokens_ = 0, n_ = 0;   ///< the most tokens of a run, and those of the last one
    std::vector<void*> buffers_, host_buffers_;
    uint64_t buffer_bytes_ = 0;
    uint8_t *host_embeddings_ = nullptr, *embeddings_ = nullptr;   ///< the rows of a run's tokens
    float *host_angles_ = nullptr, *angles_ = nullptr;             ///< append_angles' of a run's tokens
    int32_t* row_ids_ = nullptr;                                   ///< 0, 1, 2, ..

    // [max_tokens][..]
    float *residual_ = nullptr, *x_ = nullptr;   ///< [n_embd]: the latter normalized, or an update
    float* wide_ = nullptr;                      ///< what attention_in or ff_in gives
    float* inner_ = nullptr;                     ///< the queries, then the attention's gate; the SwiGLU's output
    float* attended_ = nullptr;
    uint8_t* x_q8_ = nullptr;                    ///< a product's input as q8_1 blocks, or
    uint16_t* x_f16_ = nullptr;                  ///< as FP16, for a prompt's piece
    uint8_t* attend_scratch_ = nullptr;
    float* logits_ = nullptr;
};

}  // namespace strata::glimmer
