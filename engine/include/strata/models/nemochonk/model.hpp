// include/strata/models/nemochonk/model.hpp - runs Mistral 5 NemoChonk on one GPU, or the layers of one card of a layer
// split: a piece of one conversation's prompt, or a step of a few tokens of several conversations, of which some may be
// guesses.
#pragma once

#include "strata/base/gpu/pinned_ring.hpp"
#include "strata/common/kernels/expert_groups.hpp"
#include "strata/common/kernels/prefill/gemm.hpp"
#include "strata/common/kernels/prefill/staged_relu_experts.hpp"
#include "strata/common/kernels/sampler.hpp"
#include "strata/common/kernels/window_limits.hpp"
#include "strata/models/nemochonk/cpu_experts.hpp"
#include "strata/models/nemochonk/kernels/attention.hpp"
#include "strata/models/nemochonk/kernels/feed_forward.hpp"
#include "strata/models/nemochonk/kernels/residual.hpp"
#include "strata/models/nemochonk/lent_experts.hpp"
#include "strata/models/nemochonk/weights.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace strata::nemochonk {

/// The most tokens of a step's windows together, whose last ones may be taken back (Window::keep).
inline constexpr int kWindowTokens = kernels::kWindowMaxT;

/// Where one conversation's state is on the GPU, by layer (null for another card's).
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

/// The pictures of a run's tokens.  Each token has a pointer to the row of a picture that the run reads instead of the
/// token's embedding (n_embd floats in RAM, which must stay there until the queued work is done), or a null pointer if
/// it is no picture's.  Without pictures the whole array may be null.
using PictureRows = const float* const*;

/// How Model::run reads a prompt's tokens, beside what it does for a step.
struct PromptRun {
    /// Where to copy the conversation's recurrent state after the run's first `tokens` tokens: memory that the GPU can
    /// write, complete once Model::wait returns.
    struct Point {
        int tokens;
        const ConversationState* copy;
    };
    std::vector<Point> points;    ///< in rising order
    bool drafter_reads = false;   ///< whether the drafter reads the tokens too (Model::note_tokens)
    /// Gets the share of the layers that are done, before each; false stops the run, which then fails and leaves the
    /// conversation's recurrent state somewhere in between.
    std::function<bool(double)> go_on;
};

/// The members that use the GPU may be called with any GPU current.
class Model {
public:
    Model() = default;
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    /// Opens the GGUF model at `path` and its drafter at `drafter` (empty: none).  False (and `err`) when it cannot.
    bool open(const std::string& path, const std::string& drafter, std::string& err) {
        return weights_.open(path, drafter, err);
    }
    /// Loads the dense weights of layers [lb, le), and makes the work buffers for runs of up to `max_tokens` tokens in
    /// conversations of up to `context`, all on GPU `device`.  Runs of up to `most_tokens` need lend_prompt_rows too.
    /// False (and `err`) when it cannot.
    bool load(int64_t lb, int64_t le, int max_tokens, int64_t context, int device, std::string& err,
              int most_tokens = 0);
    /// Makes it run layers [lb, le) from now on.  Whether the last layer is among them must not change.  False (and
    /// `err`), with the layers it had, when the GPU has no room for their dense weights.
    bool set_layers(int64_t lb, int64_t le, std::string& err);

    const Geometry& geometry() const { return weights_.geometry(); }
    const Weights& weights() const { return weights_; }
    int device() const { return device_; }
    uint64_t get_gpu_bytes() const { return weights_.get_gpu_bytes() + get_buffer_bytes(); }
    uint64_t get_buffer_bytes() const { return buffer_bytes_ + staged_experts_.get_gpu_bytes(); }

    /// Tells whether it runs the drafter, which goes with the last layer.
    bool runs_drafter() const { return runs_end() && weights_.drafter(); }

    /// Lets the CPU compute the experts that the GPU does not, as card `card` of `experts`; the model needs it unless
    /// the GPU can read them all.  `takes_ram`: in a step also those in RAM, while the GPU runs the rest of the layer,
    /// instead of the GPU reading them over its link.
    void set_cpu_experts(CpuExperts* experts, size_t card, bool takes_ram) {
        cpu_experts_ = experts;
        card_ = card;
        cpu_takes_ram_ = takes_ram;
    }
    /// Lets other GPUs compute the experts they hold (LentExperts::set_addresses), each those of layers of its own.
    void set_lenders(std::vector<LentExperts*> lenders) { lenders_ = std::move(lenders); }
    /// Sets where the GPU can read each routed expert (layer * n_expert + expert, the drafter's layer last) from now
    /// on, and which of the others are `lent` (empty: none).  The drafter goes without the experts that are nowhere.
    bool set_expert_places(std::vector<prefill::ExpertPlace> places, std::string& err, std::vector<uint8_t> lent = {});
    /// Sets how much each token lets the uses that take_prompt_uses gets fade.
    void set_use_decay(float decay) { use_decay_ = decay; }
    /// Gets how often each of those experts was routed to by prompts since the last call, an earlier token's uses
    /// faded; empty when nothing counted.
    std::vector<float> take_prompt_uses() { return std::exchange(prompt_uses_, {}); }

    /// Lends it the GPU memory `at`, get_prompt_row_bytes() a token, for prompt runs of up to `tokens` tokens; null:
    /// takes it back, once the queued work is done.
    void lend_prompt_rows(uint8_t* at, int tokens);
    size_t get_prompt_row_bytes() const;
    /// Gets the most tokens that a prompt run can have now.
    int get_most_prompt_tokens() const;

    /// Runs the `tokens` of `windows`, which follow one another, and stores their K/V cells.  More than kWindowTokens
    /// are one conversation's, with `keep`, and take kernels made for prompts, which round differently.  They run in
    /// chunks of up to load's `max_tokens`, layer by layer, so that each layer's experts are read once for all of them.
    /// What a token gets does not depend on the other windows.  `pictures`: for the card that starts with the first
    /// layer.
    ///
    /// In a layer split, the cards run the same tokens one after another through page-locked memory: a card that does
    /// not start with the first layer takes the residual from `from` (get_hand_off_floats a token), and one that does
    /// not end with the last writes it to `to` and returns once it is there.  False when the GPU failed at that.
    /// `from` may be written again only after wait(): the GPU may not have read it when run returns.
    bool run(const std::vector<Window>& windows, const int32_t* tokens, PictureRows pictures = nullptr,
             const float* from = nullptr, float* to = nullptr, const PromptRun& prompt = {});
    int64_t get_hand_off_floats() const { return geometry().streams * geometry().n_embd; }
    /// Moves the recurrent state past the first `n` tokens of the last run's window that started at `row`.
    void keep_tokens(const ConversationState& c, int n, int row = 0);
    /// Gets the scores of every vocabulary token to follow token `token` + i of the last run (of its last chunk, for a
    /// prompt), for i < `n` (at most kWindowTokens): rows of Geometry::n_vocab floats on the GPU, valid until the next
    /// call.
    const float* compute_logits(int token, int n);
    /// Copies the routed experts of the step's windows to `ids`, [layers][kWindowTokens][n_expert_used] (-1 in the
    /// layers without experts; other cards' layers mean nothing), once the queued work is done.
    bool copy_window_routes(std::vector<int32_t>& ids) const;

    // The drafter (src/models/nemochonk/drafter.cpp), which guesses the tokens after the conversation's next one, on
    // the card with the last layer.

    /// Lets the drafter read `tokens`, the conversation's tokens `first` .. `first + n - 1`: the last step's from
    /// `row` on.  (A prompt's run does it itself: PromptRun.)
    void note_tokens(const ConversationState& c, const int32_t* tokens, int n, int64_t first, int row = 0,
                     PictureRows pictures = nullptr);
    /// Guesses up to `n` tokens after `token`, which follows the last one noted and is at `first`, into `out`, of the
    /// tokens below `vocabulary`: the likeliest ones, or with `sampling` ones drawn by it, whose distributions
    /// get_draft_lists then has.  Stops after guess i when `keep(i, the likeliest token's probability)` is false,
    /// leaving that one out.  Runs `meanwhile()` while the GPU computes the first guess.  Gets how many, or -1 when
    /// the GPU failed.
    int draft(const ConversationState& c, int32_t token, int64_t first, int n, int vocabulary, int32_t* out,
              const std::function<bool(int, float)>& keep, const std::function<void()>& meanwhile,
              const kernels::SamplerParams* sampling = nullptr);
    /// Gets how many guesses the drafter computed since take_draft_routes.
    int count_drafted() const { return drafted_; }
    /// Gets the distributions that guess `guess` of those (0: the first) and the ones after it were drawn from, on the
    /// GPU (kernels::spec_draft_sample's lists).
    const int32_t* get_draft_lists(int guess) const;
    /// Copies the drafter's experts that the guesses since the last call used to `ids`, once the queued work is done.
    bool take_draft_routes(std::vector<int32_t>& ids);

    /// Waits for the queued work.
    bool wait() const;
    void* stream() const { return stream_; }

    // the steps of run, for the comparison with llama.cpp (layer_compare.cpp)

    /// Starts a run: puts the tokens' embeddings into the residual's streams.
    void embed(const int32_t* tokens, int n, PictureRows pictures = nullptr);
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

    // A prompt's run (src/models/nemochonk/prompt.cpp)

    /// What a run keeps of each token from one half of a layer to the next, [tokens][..].
    struct TokenRows {
        float *streams = nullptr, *update = nullptr;        ///< [3][n_embd] and [n_embd]
        float *latent = nullptr, *expert_sums = nullptr;    ///< [latent_dim]: the routed experts' input, their output
        float* expert_weights = nullptr;                    ///< [n_expert_used]
        int32_t* expert_ids = nullptr;
        int tokens = 0;
    };
    /// Lays rows for `tokens` tokens out in `at`, get_prompt_row_bytes() a token.
    TokenRows lay_out_rows(uint8_t* at, int tokens) const;
    /// Makes streams_, update_ and the others the rows of `rows` from `row` on.
    void use_rows(const TokenRows& rows, int row);
    /// Tokens that take the prompt's kernels together: `window`'s row is 0, and the run's is `row`.
    struct Chunk {
        Window window;
        int row;
        int get_end() const { return row + window.n; }
    };
    bool read(const Window& window, const int32_t* tokens, PictureRows pictures, const float* from, float* to,
              const PromptRun& prompt);
    void read_layer(const std::vector<Chunk>& chunks, size_t layer, const PromptRun& prompt);
    /// Runs `run(chunk)` for each chunk with its rows in use and the write pending that is so for all of them.
    template <class Run> void for_each_chunk(const std::vector<Chunk>& chunks, Run run);
    /// Queues the experts of the whole run, whose `n` tokens are routed, for staged_experts_ and the lender.
    void compute_staged_experts(const MoeWeights& w, size_t layer, int n);
    bool runs_end() const { return le_ == geometry().n_layers(); }
    /// Gets `in` from the run's token `row` on.
    GdpInputs skip_rows(const GdpInputs& in, int row) const;
    /// Computes update_ from x_ with the layer's mixer.
    void run_mixer(const std::vector<Window>& windows, size_t layer);
    void run_gdp(const std::vector<Window>& windows, size_t layer);
    /// Queues the store of the convolution's history after the first `n` tokens of `raw`, a window's that starts at
    /// `row`.
    void commit_history(const ConversationState::Gdp& c, const float* raw, int n, int row);
    /// Puts the embeddings of `tokens`, or the pictures' rows in their place, into `out`, [n][n_embd].
    void embed_tokens(const int32_t* tokens, int n, float* out, PictureRows pictures);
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
    void join(const int32_t* tokens, int n, PictureRows pictures = nullptr);
    /// Queues a copy of `n` rows of n_embd floats.
    void copy_rows(float* to, const float* from, int n);
    void normalize(float* x, const float* norm, int n);
    /// update_ = ff_down * activation(ff_up * x_): a dense layer's feed-forward, or the shared expert's.
    void run_dense(const LayerWeights& w, int n);
    /// Routes the tokens by routed_x_ into `ids`, and in a step has the CPU and the lender start on their experts.  That
    /// comes before the layer's mixer, so that they compute while the GPU runs the mixer and the shared expert.
    void start_experts(const MoeWeights& w, size_t layer, int n, int32_t* ids);
    /// Queues the request to the CPU for its experts of the `n` tokens.
    void ask_cpu(size_t layer, int n, const int32_t* ids);
    /// Computes the GPU's experts of a step and adds the output of all of them to update_.
    void finish_experts(const MoeWeights& w, size_t layer, int n, const int32_t* ids);
    /// Adds the lender's outputs to expert_sums_, and what the layer makes of those to update_.
    void add_expert_sums(const MoeWeights& w, size_t layer, int n);
    /// Computes the GPU's experts into expert_sums_, a prompt's for some of its tokens at a time.
    void run_grouped_experts(const MoeWeights& w, size_t layer, int n, const int32_t* ids);
    void copy_state(const ConversationState::Gdp& to, const ConversationState::Gdp& from);
    bool is_staged(size_t layer) const { return reads_prompt_ && has_staged_experts_[layer]; }
    /// Gets the GPU that lends experts of `layer`, or null.
    LentExperts* find_lender(size_t layer) const {
        const auto it = std::find_if(lenders_.begin(), lenders_.end(), [=](LentExperts* l) { return l->lends(layer); });
        return it == lenders_.end() ? nullptr : *it;
    }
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
    int device_ = 0;
    int64_t lb_ = 0, le_ = 0;   ///< it runs layers [lb_, le_)
    prefill::Gemm prompt_products_;
    prefill::StagedReluExperts staged_experts_;
    void* stream_ = nullptr;
    void* experts_stream_ = nullptr;   ///< staged_experts_', beside the rest of the layer
    int max_tokens_ = 0;               ///< of a chunk
    bool reads_prompt_ = false;        ///< whether the run is a prompt's, with the kernels for one
    std::vector<void*> buffers_;
    uint64_t buffer_bytes_ = 0;
    uint8_t* host_embeddings_ = nullptr;   ///< page-locked: the rows of a run's tokens
    uint8_t* host_embeddings_on_gpu_ = nullptr;
    int32_t* host_keep_ = nullptr;         ///< page-locked, [kWindowTokens + kMostChunks]: commit_history's counts, by
                                           ///< `row` in a step and by chunk in a prompt
    int32_t* host_keep_on_gpu_ = nullptr;
    int32_t* row_ids_ = nullptr;           ///< 0, 1, 2, ..
    ResidualWrite pending_;                ///< the write that the next step_residual applies

    static constexpr int kMostChunks = 64;       ///< of a prompt's run
    TokenRows own_rows_, lent_rows_;             ///< of max_tokens_, and lend_prompt_rows'
    TokenRows rows_;                             ///< the ones that the run uses
    int chunk_ = 0, chunk_row_ = 0;              ///< the chunk that runs, and its first token in the run
    // rows_' from chunk_row_ on (TokenRows)
    float *streams_ = nullptr, *update_ = nullptr, *latent_ = nullptr, *expert_weights_ = nullptr,
          *expert_sums_ = nullptr;
    int32_t* expert_ids_ = nullptr;
    // [max_tokens][..]
    float *x_ = nullptr, *routed_x_ = nullptr;
    float *wide_ = nullptr, *mixed_ = nullptr;   ///< inner values of a layer
    float *small_ = nullptr;                     ///< the attention's K, V and index key; the routed layers' logits
    uint8_t* x_q8_ = nullptr;                    ///< the last product's input as q8_1 blocks, or
    uint16_t* x_f16_ = nullptr;                  ///< as FP16, for a prompt's piece
    const float* last_x_ = nullptr;              ///< that input
    bool is_x_q8_ = false;                       ///< whether x_q8_ has it already
    GdpInputs prompt_inputs_;                    ///< of the layer that runs, for a prompt's piece
    std::vector<GdpInputs> step_inputs_;         ///< per layer, [kWindowTokens][..]
    int32_t* cells_ = nullptr;
    int32_t* window_routes_ = nullptr;           ///< copy_window_routes' ids on the GPU
    float *expert_out_ = nullptr, *logits_ = nullptr;
    void *find_scratch_ = nullptr, *attend_scratch_ = nullptr, *expert_scratch_ = nullptr;
    uint16_t* expert_inner_ = nullptr;           ///< run_relu_experts' inner values
    kernels::ExpertGroups groups_;
    /// Which experts the GPU computes, and where they are.
    struct ExpertTable {
        unsigned long long* at = nullptr;   ///< [layers + 1][n_expert]; 0: not the GPU's
        int32_t* on_gpu = nullptr;          ///< [layers + 1][n_expert]: 0 when this or another GPU computes it, else -1
        std::vector<bool> lacks;            ///< per layer: an expert is not the GPU's
        std::vector<bool> needs_cpu;        ///< per layer: an expert is no GPU's
    };
    ExpertTable step_experts_, prompt_experts_;
    const ExpertTable& get_table() const { return reads_prompt_ ? prompt_experts_ : step_experts_; }
    /// Tells whether the CPU has a part in the experts of `layer` in this run (never in the drafter's).
    bool needs_cpu(size_t layer) const {
        return cpu_experts_ && layer < geometry().layers.size() && get_table().needs_cpu[layer];
    }
    std::vector<unsigned long long> host_tables_;   ///< what set_expert_places copies to both
    core::PinnedRing table_uploads_;
    std::vector<prefill::ExpertPlace> places_;   ///< set_expert_places'
    std::vector<bool> has_prompt_experts_;       ///< per layer: prefill::run_relu_experts takes its experts
    std::vector<bool> has_staged_experts_;       ///< per layer: staged_experts_ takes them
    int32_t* host_ids_ = nullptr;                ///< page-locked: a prompt's expert_ids_, for staged_experts_
    void* routed_ = nullptr;                     ///< an event: host_ids_ is complete
    void* computed_ = nullptr;                   ///< an event: staged_experts_' sums are complete
    std::vector<float> prompt_uses_;             ///< take_prompt_uses'
    float use_decay_ = 1.0f;
    std::vector<LentExperts*> lenders_;
    CpuExperts* cpu_experts_ = nullptr;
    size_t card_ = 0;                            ///< in cpu_experts_
    bool cpu_takes_ram_ = false;

    // the drafter's
    float* window_hidden_ = nullptr;             ///< [kWindowTokens][n_embd]: the hidden states of a step's tokens
    float* hidden_ = nullptr;                    ///< [max_tokens + 1][n_embd]
    float* joined_ = nullptr;                    ///< [max_tokens][n_embd]
    struct Guess {
        int32_t token;
        float probability;
        // what spec_draft_sample reads
        kernels::SamplerParams sampling;
        int32_t pos;
        int32_t unused;   ///< (its place for the tokens to penalize)
    };
    /// In RAM, where the GPU writes it: a copy would wait for the experts that are copied to RAM just then (2 ms).
    Guess* host_guess_ = nullptr;
    Guess* guess_ = nullptr;                     ///< host_guess_, for the GPU
    static constexpr int kDraftRoutes = 2 * kWindowTokens;   ///< the most guesses between two take_draft_routes
    int32_t* draft_routes_ = nullptr;            ///< [kDraftRoutes][n_expert_used]
    int32_t* draft_lists_ = nullptr;             ///< [kDraftRoutes][core::kSpecQStride]
    void* draw_scratch_ = nullptr;
    int drafted_ = 0;                            ///< the guesses since take_draft_routes
};

}  // namespace strata::nemochonk
