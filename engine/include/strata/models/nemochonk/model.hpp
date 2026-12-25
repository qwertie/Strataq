// include/strata/models/nemochonk/model.hpp - runs Mistral 5 NemoChonk on one GPU: tokens of one conversation at a
// time, a prompt's piece or a window of a few tokens of which some may be guesses.
#pragma once

#include "strata/models/nemochonk/cpu_experts.hpp"
#include "strata/models/nemochonk/kernels/attention.hpp"
#include "strata/models/nemochonk/kernels/feed_forward.hpp"
#include "strata/models/nemochonk/kernels/residual.hpp"
#include "strata/models/nemochonk/weights.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::nemochonk {

/// The most tokens of a step's windows together, whose last ones may be taken back (Model::run with `keep` false).
inline constexpr int kWindowTokens = 8;

/// Where one conversation's state is on the GPU, by layer.
struct ConversationState {
    struct Gdp {
        float* state = nullptr;     ///< Geometry::gdp_state_floats
        float* history = nullptr;   ///< the convolution's inputs of the last 3 tokens, [channels][3]
    };
    std::vector<Gdp> gdp;        ///< a GDP layer's
    std::vector<MqaCache> mqa;   ///< an MQA layer's
};

class Model {
public:
    Model() = default;
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    /// Loads the dense weights of the GGUF model at `path` and makes the work buffers for runs of up to `max_tokens`
    /// tokens in conversations of up to `context`, all on the current GPU.  False (and `err`) when it cannot.
    bool load(const std::string& path, int max_tokens, int64_t context, std::string& err);

    const Geometry& geometry() const { return weights_.geometry(); }
    const Weights& weights() const { return weights_; }
    uint64_t get_gpu_bytes() const { return weights_.get_gpu_bytes() + buffer_bytes_; }

    /// Lets the CPU compute the experts that have no address; the model needs it unless all have one.
    void set_cpu_experts(CpuExperts* experts) { cpu_experts_ = experts; }
    /// Sets where the GPU reads each routed expert (layer * n_expert + expert) from now on; null: it cannot.
    bool set_expert_addresses(const std::vector<const uint8_t*>& at, std::string& err);

    /// Runs `tokens`, the conversation's tokens `first` .. `first + n - 1`, and stores their K/V cells.  With `keep`
    /// the recurrent state moves past them; otherwise it stays until keep_tokens, and the tokens take the places
    /// `row` .. `row + n - 1` of the step's kWindowTokens.
    void run(const ConversationState& c, const int32_t* tokens, int n, int64_t first, bool keep, int row = 0);
    /// Moves the recurrent state past the first `n` tokens of the run that took the places from `row` on.
    void keep_tokens(const ConversationState& c, int n, int row = 0);
    /// Gets the scores of every vocabulary token to follow token `token` + i of the last run, for i < `n` (at most
    /// kWindowTokens): rows of Geometry::n_vocab floats on the GPU, valid until the next call.
    const float* compute_logits(int token, int n);
    /// Copies the routed experts of the step's windows to `ids`, [layers][kWindowTokens][n_expert_used] (-1 in the
    /// layers without experts), once the queued work is done.
    bool copy_window_routes(std::vector<int32_t>& ids) const;
    /// Waits for the queued work.
    bool wait() const;
    void* stream() const { return stream_; }

    // the steps of run, for the comparison with llama.cpp (layer_compare.cpp)

    /// Starts a run: puts the tokens' embeddings into the residual's streams.
    void embed(const int32_t* tokens, int n);
    void run_layer(const ConversationState& c, size_t layer, int n, int64_t first, bool keep, int row = 0);
    /// Ends a run: normalizes what compute_logits reads.
    void finish(int n);
    /// Gets the residual's streams, [n][3][n_embd] on the GPU, with the last layer's update applied.
    float* get_streams(int n);

private:
    /// What keep_tokens needs of a window for one GDP layer.
    struct GdpInputs {
        float *raw = nullptr, *qkv = nullptr;    ///< [n][channels]: before and after the convolution
        float *decay = nullptr, *beta = nullptr;
    };
    GdpInputs get_gdp_inputs(size_t layer, bool keep, int row) const;
    void run_gdp(const ConversationState::Gdp& c, size_t layer, int n, bool keep, int row);
    void run_mqa(const MqaCache& c, const MqaWeights& w, int n, int64_t first);
    /// update_ = ff_down * activation(ff_up * x_): a dense layer's feed-forward, or the shared expert's.
    void run_dense(const LayerWeights& w, int n);
    /// Adds the routed experts' output for routed_x_ to update_.
    void run_experts(const MoeWeights& w, size_t layer, int n, int32_t* ids);
    /// y = m * x for `n` rows; `x` null: for the x of the last call.
    void multiply(const Matrix& m, const float* x, float* y, int n);
    /// Applies the pending write to the streams and makes the reads.
    void step_residual(const ResidualRead& read, const ResidualRead& read2, int n);
    void write_next(const ResidualWeights& w) { pending_ = {w.mix, w.write, update_}; }

    template <class T> bool add_buffer(T*& p, size_t count);

    Weights weights_;
    void* stream_ = nullptr;
    int max_tokens_ = 0;
    std::vector<void*> buffers_;
    uint64_t buffer_bytes_ = 0;
    uint8_t* host_embeddings_ = nullptr;   ///< page-locked: the rows of a run's tokens
    uint8_t* host_embeddings_on_gpu_ = nullptr;
    int32_t* host_keep_ = nullptr;         ///< page-locked: keep_tokens' count
    int32_t* host_keep_on_gpu_ = nullptr;
    int32_t* row_ids_ = nullptr;           ///< 0, 1, 2, ..
    ResidualWrite pending_;                ///< the write that the next step_residual applies

    // [max_tokens][..]
    float *streams_ = nullptr, *x_ = nullptr, *routed_x_ = nullptr, *update_ = nullptr;
    float *wide_ = nullptr, *mixed_ = nullptr;   ///< inner values of a layer
    float *small_ = nullptr;                     ///< the attention's K, V and index key; the routed layers' logits
    uint8_t* x_q8_ = nullptr;                    ///< the last product's input as q8_1 blocks
    GdpInputs prompt_inputs_;                    ///< of the layer that runs, with `keep`
    std::vector<GdpInputs> window_inputs_;       ///< per layer, [kWindowTokens][..]
    int32_t *cells_ = nullptr, *expert_ids_ = nullptr;
    int32_t* window_routes_ = nullptr;           ///< copy_window_routes' ids on the GPU
    float *expert_weights_ = nullptr, *expert_out_ = nullptr, *logits_ = nullptr;
    void *find_scratch_ = nullptr, *attend_scratch_ = nullptr, *expert_scratch_ = nullptr;
    ExpertGroups groups_;
    unsigned long long* addresses_ = nullptr;    ///< [layers][n_expert]
    int32_t* on_gpu_ = nullptr;                  ///< [layers][n_expert]: 0 where `addresses_` has one, else -1
    std::vector<bool> needs_cpu_;                ///< per layer: an expert has no address
    CpuExperts* cpu_experts_ = nullptr;
};

}  // namespace strata::nemochonk
