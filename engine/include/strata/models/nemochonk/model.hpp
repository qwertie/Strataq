// include/strata/models/nemochonk/model.hpp - runs Mistral 5 NemoChonk on one GPU: a piece of one conversation's prompt,
// or a step of a few tokens of several conversations, of which some may be guesses.
#pragma once

#include "strata/common/kernels/expert_groups.hpp"
#include "strata/common/kernels/prefill/gemm.hpp"
#include "strata/models/nemochonk/cpu_experts.hpp"
#include "strata/models/nemochonk/kernels/attention.hpp"
#include "strata/models/nemochonk/kernels/feed_forward.hpp"
#include "strata/models/nemochonk/kernels/residual.hpp"
#include "strata/models/nemochonk/weights.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace strata::nemochonk {

/// The most tokens of a step's windows together, whose last ones may be taken back (Window::keep).
inline constexpr int kWindowTokens = 8;

/// Where one conversation's state is on the GPU, by layer.
struct ConversationState {
    struct Gdp {
        float* state = nullptr;     ///< Geometry::gdp_state_floats
        float* history = nullptr;   ///< the convolution's inputs of the last 3 tokens, [channels][3]
    };
    std::vector<Gdp> gdp;        ///< a GDP layer's
    std::vector<MqaCache> mqa;   ///< an MQA layer's
    // the drafter's, null without one
    MqaCache drafter;               ///< its layer's rows
    float* last_hidden = nullptr;   ///< [n_embd]: the hidden state after the last token that note_tokens saw
};

/// The tokens of one conversation in a run: the run's tokens `row` .. `row + n - 1`, which are the conversation's from
/// `first` on.
struct Window {
    const ConversationState* conversation;
    int64_t first;
    int row, n;
    bool keep;   ///< whether the recurrent state moves past them; otherwise it stays until Model::keep_tokens
};

class Model {
public:
    Model() = default;
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    /// Loads the dense weights of the GGUF model at `path` and of its drafter at `drafter` (empty: none), and makes the
    /// work buffers for runs of up to `max_tokens` tokens in conversations of up to `context`, all on the current GPU.
    /// False (and `err`) when it cannot.
    bool load(const std::string& path, const std::string& drafter, int max_tokens, int64_t context, std::string& err);

    const Geometry& geometry() const { return weights_.geometry(); }
    const Weights& weights() const { return weights_; }
    uint64_t get_gpu_bytes() const { return weights_.get_gpu_bytes() + buffer_bytes_; }

    /// Lets the CPU compute the experts that have no address; the model needs it unless all have one.
    void set_cpu_experts(CpuExperts* experts) { cpu_experts_ = experts; }
    /// Sets where the GPU reads each routed expert (layer * n_expert + expert, the drafter's layer last) from now on;
    /// null: it cannot.  The drafter goes without the experts that have none.
    bool set_expert_addresses(const std::vector<const uint8_t*>& at, std::string& err);

    /// Runs the `tokens` of `windows`, which follow one another, and stores their K/V cells.  More than kWindowTokens
    /// are one conversation's, with `keep`, and take kernels made for prompts, which round differently.  What a token
    /// gets does not depend on the other windows.
    void run(const std::vector<Window>& windows, const int32_t* tokens);
    /// Moves the recurrent state past the first `n` tokens of the last run's window that started at `row`.
    void keep_tokens(const ConversationState& c, int n, int row = 0);
    /// Gets the scores of every vocabulary token to follow token `token` + i of the last run, for i < `n` (at most
    /// kWindowTokens): rows of Geometry::n_vocab floats on the GPU, valid until the next call.
    const float* compute_logits(int token, int n);
    /// Copies the routed experts of the step's windows to `ids`, [layers][kWindowTokens][n_expert_used] (-1 in the
    /// layers without experts), once the queued work is done.
    bool copy_window_routes(std::vector<int32_t>& ids) const;
    // The drafter (src/models/nemochonk/drafter.cpp), which guesses the tokens after the conversation's next one.

    /// Lets the drafter read `tokens`, the conversation's tokens `first` .. `first + n - 1`: the last run's from `row`
    /// on.
    void note_tokens(const ConversationState& c, const int32_t* tokens, int n, int64_t first, int row = 0);
    /// Guesses up to `n` tokens after `token`, which follows the last one noted and is at `first`, into `out`: the best
    /// of the tokens below `vocabulary`.  Stops after guess i when `keep(i, its probability)` is false, leaving that
    /// one out.  Gets how many, or -1 when the GPU failed.  `experts` gets the drafter's experts that the guesses used.
    int draft(const ConversationState& c, int32_t token, int64_t first, int n, int vocabulary, int32_t* out,
              const std::function<bool(int, float)>& keep, std::vector<int32_t>& experts);

    /// Waits for the queued work.
    bool wait() const;
    void* stream() const { return stream_; }

    // the steps of run, for the comparison with llama.cpp (layer_compare.cpp)

    /// Starts a run: puts the tokens' embeddings into the residual's streams.
    void embed(const int32_t* tokens, int n);
    void run_layer(const std::vector<Window>& windows, size_t layer);
    /// Ends a run: normalizes what compute_logits reads.
    void finish(int n);
    /// Gets the residual's streams, [n][3][n_embd] on the GPU, with the last layer's update applied.
    float* get_streams(int n);

private:
    /// What keep_tokens needs of a step for one GDP layer.
    struct GdpInputs {
        float *raw = nullptr, *qkv = nullptr;    ///< [n][channels]: before and after the convolution
        float *decay = nullptr, *beta = nullptr;
    };
    static int count_tokens(const std::vector<Window>& windows) { return windows.back().row + windows.back().n; }
    /// Gets `in` from the run's token `row` on.
    GdpInputs skip_rows(const GdpInputs& in, int row) const;
    void run_gdp(const std::vector<Window>& windows, size_t layer);
    /// Queues the store of the convolution's history after the first `n` tokens of `raw`, a window's that starts at
    /// `row`.
    void commit_history(const ConversationState::Gdp& c, const float* raw, int n, int row);
    /// Puts the embeddings of `tokens` into `out`, [n][n_embd].
    void embed_tokens(const int32_t* tokens, int n, float* out);
    /// The tokens of a run that one cache of an MQA layer holds.
    struct CacheRows {
        MqaCache cache;
        int64_t first;
        int row, n;
    };
    /// Stores the rows of a run's tokens, whose layer input is x_, in the caches.
    void store_mqa(const std::vector<CacheRows>& caches, const MqaWeights& w);
    void run_mqa(const std::vector<CacheRows>& caches, const MqaWeights& w);
    /// Puts what the drafter's layer reads for `n` tokens into joined_: each one's embedding joined with the hidden
    /// state before it, in hidden_.
    void join(const int32_t* tokens, int n);
    /// Queues a copy of `n` rows of n_embd floats.
    void copy_rows(float* to, const float* from, int n);
    void normalize(float* x, const float* norm, int n);
    /// update_ = ff_down * activation(ff_up * x_): a dense layer's feed-forward, or the shared expert's.
    void run_dense(const LayerWeights& w, int n);
    /// Adds the routed experts' output for routed_x_ to update_.
    void run_experts(const MoeWeights& w, size_t layer, int n, int32_t* ids);
    /// y = m * x for `n` rows; `x` null: for the x of the last call, which has not changed since.
    void multiply(const Matrix& m, const float* x, float* y, int n);
    /// Applies the pending write to the streams and makes the reads.
    void step_residual(const ResidualRead& read, const ResidualRead& read2, int n);
    void write_next(const ResidualWeights& w) { pending_ = {w.mix, w.write, update_}; }

    template <class T> bool add_buffer(T*& p, size_t count);
    /// Makes the GPU maker's library load its kernels for a prompt's small products, which takes it 0.2 s at the first
    /// ones on Strix Halo.
    void prepare_prompt_products();

    Weights weights_;
    prefill::Gemm prompt_products_;
    void* stream_ = nullptr;
    int max_tokens_ = 0;
    std::vector<void*> buffers_;
    uint64_t buffer_bytes_ = 0;
    uint8_t* host_embeddings_ = nullptr;   ///< page-locked: the rows of a run's tokens
    uint8_t* host_embeddings_on_gpu_ = nullptr;
    int32_t* host_keep_ = nullptr;         ///< page-locked, [kWindowTokens]: commit_history's counts, by `row`
    int32_t* host_keep_on_gpu_ = nullptr;
    int32_t* row_ids_ = nullptr;           ///< 0, 1, 2, ..
    ResidualWrite pending_;                ///< the write that the next step_residual applies

    // [max_tokens][..]
    float *streams_ = nullptr, *x_ = nullptr, *routed_x_ = nullptr, *update_ = nullptr;
    float *wide_ = nullptr, *mixed_ = nullptr;   ///< inner values of a layer
    float *small_ = nullptr;                     ///< the attention's K, V and index key; the routed layers' logits
    uint8_t* x_q8_ = nullptr;                    ///< the last product's input as q8_1 blocks, or
    uint16_t* x_f16_ = nullptr;                  ///< as FP16, for a prompt's piece
    const float* last_x_ = nullptr;              ///< that input
    bool is_x_q8_ = false;                       ///< whether x_q8_ has it already
    GdpInputs prompt_inputs_;                    ///< of the layer that runs, for a prompt's piece
    std::vector<GdpInputs> step_inputs_;         ///< per layer, [kWindowTokens][..]
    int32_t *cells_ = nullptr, *expert_ids_ = nullptr;
    int32_t* window_routes_ = nullptr;           ///< copy_window_routes' ids on the GPU
    float *expert_weights_ = nullptr, *expert_out_ = nullptr, *logits_ = nullptr;
    void *find_scratch_ = nullptr, *attend_scratch_ = nullptr, *expert_scratch_ = nullptr;
    uint16_t* expert_inner_ = nullptr;           ///< run_relu_experts' inner values
    kernels::ExpertGroups groups_;
    unsigned long long* addresses_ = nullptr;    ///< [layers + 1][n_expert]
    int32_t* on_gpu_ = nullptr;                  ///< [layers + 1][n_expert]: 0 where `addresses_` has one, else -1
    std::vector<bool> lacks_experts_;            ///< per layer: an expert has no address
    std::vector<bool> has_prompt_experts_;       ///< per layer: prefill::run_relu_experts takes its experts
    CpuExperts* cpu_experts_ = nullptr;

    // the drafter's
    float* window_hidden_ = nullptr;             ///< [kWindowTokens][n_embd]: the hidden states of a step's tokens
    float* hidden_ = nullptr;                    ///< [max_tokens + 1][n_embd]
    float* joined_ = nullptr;                    ///< [max_tokens][n_embd]
    struct Guess {
        int32_t token;
        float probability;
    };
    Guess* guess_ = nullptr;                     ///< on the GPU
    int32_t* draft_routes_ = nullptr;            ///< [kWindowTokens][n_expert_used]
};

}  // namespace strata::nemochonk
