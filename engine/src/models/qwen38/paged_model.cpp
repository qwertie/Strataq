#include "strata/base/gpu/runtime_calls.hpp"
#include "strata/base/settings.hpp"
#include "strata/common/kernels/routing_stats.hpp"
#include "strata/common/serve/protocol.hpp"
#include "strata/base/gpu/managed_memory.hpp"
// src/models/qwen38/paged_model.cpp - strata-qwen4: Qwen3.8 on the shared paged engine (paged_model.hpp): its start
// and its side of the engine's model interface (strata/common/serve/paged_model.hpp).
#include "strata/models/qwen38/ngram/row_read_ahead.hpp"
#include "strata/models/qwen38/paged_model.hpp"

#include "strata/base/gpu/device.hpp"
#include "strata/base/gpu/memory_info.hpp"
#include "strata/base/gpu/on_device.hpp"
#include "strata/base/gpu/gfx_arch.hpp"
#include "strata/common/artifact/gguf_reader.hpp"
#include "strata/common/experts/auto_cache.hpp"
#include "strata/base/gpu/runtime.hpp"
#include "strata/base/gpu/traffic.hpp"
#include "strata/models/common/card_stage.hpp"
#include "strata/models/common/empty_part.hpp"
#include "strata/models/common/prompt_images.hpp"
#include "strata/models/common/read_number_tokens.hpp"
#include "strata/common/experts/card_rules.hpp"
#include "strata/common/experts/expert_files.hpp"
#include "strata/common/experts/expert_pages.hpp"
#include "strata/common/experts/expert_profile.hpp"
#include "strata/common/experts/expert_swaps.hpp"
#include "strata/common/experts/ram_experts.hpp"
#include "strata/common/experts/split_walk.hpp"
#include "strata/common/kernels/cpu/expert_layout.hpp"
#include "strata/common/kernels/mrope.hpp"
#include "strata/common/kernels/prefill/gemm.hpp"
#include "strata/common/sample/sampler_params.hpp"
#include "strata/common/serve/paged_engine.hpp"
#include "strata/common/serve/paged_model.hpp"
#include "strata/common/serve/penalty_history.hpp"
#include "strata/common/state/checkpoint_retention.hpp"
#include "strata/common/state/prompt_checkpoint.hpp"
#include "strata/common/state/restore_points.hpp"
#include "strata/common/state/state_bytes.hpp"
#include "strata/models/qwen38/rewind_checkpoint.hpp"
#include "strata/models/qwen38/conversation.hpp"
#include "strata/models/qwen38/conversation_drafter.hpp"
#include "strata/models/qwen38/conversation_pages.hpp"
#include "strata/models/qwen38/conversation_snapshot.hpp"
#include "strata/models/qwen38/kernels/verify_kernels.hpp"
#include "strata/models/qwen38/lent_window.hpp"
#include "strata/models/qwen38/model.hpp"
#include "strata/models/qwen38/options.hpp"
#include "strata/models/qwen38/prefill/kernels.hpp"
#include "strata/models/qwen38/session_identity.hpp"
#include "strata/models/qwen38/stage_reserve.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <utility>
#include <vector>


namespace strata::qwen38 {
namespace {

using strata::serve::PagedCard;
using strata::serve::PagedCards;
using strata::serve::PagedParts;
using strata::serve::PagedSettings;

/// The program's name, which starts its stderr lines.
const std::string kProgram = "strata-qwen4";

/// The milliseconds the CPU pool takes for one routed expert of a decode step, from RAM, against which a hop to
/// another card is weighed (--remote-experts auto, card_rules' is_hop_cheaper): the Strix Halo's pool computed 70,349
/// experts in 2,449 ms and 43,808 in 1,550 ms (two stages, 6 requests each, the reads from the SSD not counted).
constexpr double kCpuExpertMs = 0.035;
/// With drafting or a layer split (batch groups), the verify windows' graphs kept for the most recent row layouts
/// (the old engine's --batch-mtp).
constexpr size_t kWindowGraphs = 64;
/// The largest chunk a prompt is read in with `--prefill auto` or no --prefill: the old engine's auto ceiling.
constexpr int64_t kPromptCeiling = 8192;
/// And where larger ones were measured (get_prompt_ceiling).
constexpr int64_t kLargePromptCeiling = 16384;
/// PagedModelFacts::points_while_reading: a chat's prompt asks for up to three, and each takes 118 MB meanwhile.
constexpr int kPointsInRead = 3;

/// Qwen3.8's side of one of the engine's cards (PagedCard of the same index): its prompt path and verify windows,
/// which hand their rows to the next card's.  Card 0 runs on the Model's own cache and session and the Conversation's
/// windows, a later card on one of Model::stages.
struct ModelCard {
    GpuStage* stage = nullptr;                    ///< null for card 0
    /// the hand-offs its verify windows take their rows from (null for card 0) and give them to (null for the last)
    const float* hand_in = nullptr;
    float* hand_out = nullptr;
    strata::core::ExpertCache* cache = nullptr;   ///< the expert cache whose slots are the pool's pages
    strata::core::SessionState* own = nullptr;    ///< the engine's own session on it (the rope table and PLE it lends)
    void* cs = nullptr;                           ///< its stream, as the session functions take it
    strata::core::Verifier* ver = nullptr;
    strata::prefill::Prefill* sp = nullptr;
    int32_t* d_res = nullptr;                     ///< the residency table on its device
    /// One card or gpu-experts-only: the host addresses of the experts its pool lacks, on its device (null: none;
    /// Verifier::set_host_experts)
    unsigned long long* d_host = nullptr;
    /// computes the experts of other cards' layers its pool holds (PagedCard::lent) that a verify window of their own
    /// card routes to
    strata::core::PeerExperts hop;
};
using ModelCards = std::deque<ModelCard>;   ///< (a deque, as PagedCards)

using Checkpoint = RewindCheckpoint;

/// Holds one card's session and page-pool state; only the lead card owns the conversation's host checkpoints.
struct Part final : strata::serve::PagedPart {
    std::vector<Checkpoint> checks; ///< Only the first card retains the chain shared by all cards.
    bool checkpoint_enabled = true; ///< The current request's ckpt key.
    int64_t pin = 0; ///< The current request's shared prefix, or zero.
    /// Start of the latest prompt segment, or INT64_MAX before a read: a point captured at resume is not a turn.
    int64_t read_from = INT64_MAX;
    std::vector<int32_t> image_positions; ///< rotary coordinates retained with paused state
    const Model& m;
    const ModelCard& card;              ///< its card's model side, whose stream and verify windows it uses
    int dev = 0;                        ///< its card's device
    strata::core::SessionState ss;
    void* mem = nullptr;                ///< `ss`'s memory (without the state the pages hold)
    ConversationPages pages;            ///< given at the conversation's first request
    /// where its GDN state was when the card's verify windows' graphs last saw it (their graphs hold the address)
    const float* gdn_seen = nullptr;

    bool image_table_ready = false; ///< Whether all cards have this conversation's current coordinates.
    int32_t* image_table = nullptr; ///< Stable coordinates for this card's indexer graph launches.
    Part(const Model& model, const ModelCard& on_card, int device) : m(model), card(on_card), dev(device) {}
    ~Part() override {
        const strata::core::OnDevice on(dev);
        strata::core::gpu_free(image_table);
        strata::core::session_release(ss);
        (void) strata::core::release_device(mem);
    }

    bool is_ready() const override { return pages.is_ready(); }
    bool init(strata::core::PagePool& pool, strata::core::ConversationId id, std::string& err) override {
        if (!pages.init(m.g, ss, pool, id, dev, err))
            return false;
        return note_gdn_place(err);
    }
    bool reserve(int64_t tokens, std::string& err) override { return pages.reserve(tokens, err); }
    bool can_reserve_without_growth(int64_t tokens) const override {
        return pages.can_reserve_without_growth(tokens);
    }
    void truncate(int64_t tokens) override {
        std::erase_if(checks, [tokens](const Checkpoint& c) { return c.pos > tokens; });
        pages.truncate(tokens);
    }
    void release() override {
        checks.clear();
        pages.release();
    }
    bool refresh(std::string& err) override { return pages.refresh(ss, err) && note_gdn_place(err); }
    void clear_state() override {
        const strata::core::OnDevice on(dev);
        strata::core::session_zero(ss, m.g, nullptr, card.cs);
        (void) gpu::synchronize_stream((cudaStream_t) card.cs);
    }
    void set_layers(int64_t lb, int64_t le) override {
        strata::core::session_set_layers(ss, m.g, lb, le);
        gdn_seen = nullptr;
    }
    uint64_t bytes() const override { return pages.bytes(); }
    strata::core::ConversationId id() const override { return pages.id(); }
    int64_t get_pool_tokens(int64_t tokens) const override { return pages.get_pool_tokens(tokens); }

    /// Drops the card's verify windows' graphs when its GDN state is elsewhere than when they last saw it.
    bool note_gdn_place(std::string& err) {
        const bool moved = gdn_seen != nullptr && gdn_seen != ss.gdn_state;
        gdn_seen = ss.gdn_state;
        const strata::core::OnDevice on(dev);
        return !moved || card.ver->drop_batch_graphs(err);
    }
};

/// Gets the Part a PagedPart of this model is.
Part& get_part(strata::serve::PagedPart& part) { return static_cast<Part&>(part); }

/// The GPUs that lend experts to the one that runs the model (take_lenders), in the order of the engine's cards.
using Lenders = std::deque<LentWindow>;

/// Qwen3.8 for the paged engine: the Model and its Conversation (card 0's prompt path and verify windows), the cards'
/// stages, the layer split's CPU routing and the MTP drafter.  GPUs that only lend experts to one that runs every layer
/// come first among the engine's cards and have no ModelCard: "card k" below is the k-th that runs layers.
class PagedQwen final : public strata::models::CardPipelineModel {
public:
    /// `drafter`: null when drafting is off; `sessions`: the conversations the engine holds (its batch slots and
    /// "main").
    PagedQwen(Model& m, Conversation& conv, PagedCards& cards, ModelCards& model_cards, Lenders& lent,
              SplitDrive& split,
              const strata::core::RamExperts& ram, const strata::core::ExpertFiles& files,
              ConversationDrafter* drafter, int sessions, int prompt_rows);

    bool prepare_images(const strata::serve::Command& request, const std::vector<int64_t>& ids,
                        std::vector<strata::core::ConversationImageKey>& images, std::string& err) override;
    void attach_images(const PagedParts& parts) override {
        Part& lead = get_lead(parts);
        lead.image_positions = std::move(pending_positions_);
        lead.image_table_ready = false;
    }
    PagedParts make_parts(PagedCard& card, size_t first, size_t count, std::string& err) override;
    bool get_card_layout(const PagedCard& card, int64_t lb, int64_t le, strata::core::StateLayout& layout,
                         std::string& err) const override;
    uint64_t get_gpu_keep(const PagedCard& card) const override;
    uint64_t get_drafter_weight_bytes(const PagedCard& card) const override;
    std::vector<strata::core::ExpertKey> get_card_ranking(int64_t lb, int64_t le, int64_t& max_experts) const override;
    std::vector<int32_t>& get_residency() override { return m_.host_res; }
    bool publish_residency(const PagedCard& card, const std::vector<const uint8_t*>& host,
                           std::string& err) override;
    std::vector<float>& get_usage() override { return m_.drive.d.usage; }
    int64_t get_cpu_experts() const override { return m_.drive.d.multi_misses; }
    bool set_card_layers(const PagedCard& card, std::string& err) override;
    strata::core::LayerSizes get_layer_sizes(uint64_t page_bytes) const override;
    bool can_run_layers(int64_t lb, int64_t le) const override;
    strata::core::RegionSpan get_gpu_span(const PagedCard& card) const override;
    strata::core::RegionSpan get_ram_span(int64_t lb, int64_t le) const override;
    bool attach_hop(PagedCard& card, std::string& err) override;
    void set_hop_holders(const int32_t* holder) override {
        if (lent_.empty())   // (a lender finds its experts itself)
            split_.holder = holder;
    }
    void report_hops() const override;
    void start_request(int session, const strata::serve::RequestStart& r) override;
    bool save_state(const PagedParts& parts, std::vector<uint8_t>& state, std::string& err) const override;
    bool restore_state(const std::vector<uint8_t>& state, const PagedParts& parts, const std::vector<int32_t>& live,
                       int64_t kept, std::string& err) const override;
    bool keeps_rewind_branch(const PagedParts& parts, int64_t tokens) const override;
    bool keep_restore_point(const PagedParts& parts, const std::vector<int64_t>& ids, int64_t tokens, bool shared,
                            std::string& err) override;
    bool keeps_checkpoints(const PagedParts& parts) const override {
        return get_lead(parts).checkpoint_enabled;
    }
    std::vector<int64_t> get_rewind_points(const PagedParts& parts) const override;
    uint64_t get_host_state_bytes(const PagedParts& parts) const override {
        const auto& checks = get_lead(parts).checks;
        uint64_t bytes = checks.capacity() * sizeof(Checkpoint);
        for (const auto& checkpoint : checks)
            bytes += strata::core::get_owned_vector_bytes(checkpoint.state) +
                     strata::core::get_owned_vector_bytes(checkpoint.recurrent);
        return bytes;
    }
    bool rewind(const PagedParts& parts, int64_t tokens, std::string& err) override;
    bool get_session_identity(strata::core::SessionFileIdentity& id, std::string& err) const override {
        strata::core::SessionIdentityBuilder config(get_session_config_fingerprint(m_));
        // Rewind payloads belong to the header; GPU page sections hold only the active recurrence.
        config.u64("paged state layout", 4);
        config.u64("rewind slots", (uint64_t) m_.o.prompt_cache);
        id.config = config.digest();
        return get_session_model_fingerprint(m_, &files_, id.model, err);
    }
    void forget_drafts(int session) override { drafter_->forget(session); }
    int64_t get_prompt_chunk(int64_t tokens, bool alone) const override {
        const int64_t chunk = conv_.sp.chunk();
        // a layer split overlaps its cards only inside one read: Prefill::run waits for every stage at its end
        const bool whole = conv_.sp.is_layer_major_on() ? tokens >= 2 * chunk : cards_.size() > 1 && tokens > chunk;
        return alone && whole ? tokens : chunk;
    }
    int64_t get_prompt_ceiling() const override { return m_.o.prefill_chunk; }
    void expect_prompt(const std::vector<int64_t>& ids, int64_t from) override {
        if (rows_ahead_)
            rows_ahead_->start(ids, from, (int64_t) ids.size() - 1);
    }
    bool raise_prompt_ceiling(int64_t chunk, std::string& err) override;
    strata::serve::PromptBuffers get_prompt_buffers(const PagedCard& card, int64_t chunk,
                                                    int64_t tokens) const override;
    bool lay_out_prompt(const PagedCard& card, int64_t chunk, uint8_t* device, uint8_t* host,
                        std::string& err) override;
    bool read_prompt(const PagedParts& parts, const std::vector<int64_t>& ids, int64_t from, int64_t n, bool drafting,
                     const PromptControl& control, int64_t& took, std::string& err) override {
        const bool ok = read_prompt_core(parts, ids, from, n, drafting, control, took, err);
        if (!ok && rows_ahead_)   // (one given up between two chunks waits, a little ahead, for the next `start`)
            rows_ahead_->stop();
        pcie_auto_.mark(m_.drive.d.ms_run, m_.drive.d.multi_misses);   // the prompt's windows are not the decode's
        return ok;
    }
    void set_step_histories(const std::vector<const std::vector<int32_t>*>& histories) override {
        histories_ = histories;
    }
    void expect_repeat_step(const std::vector<int>& rows) override { repeat_rows_ = rows; }
    bool run_rows(const std::vector<strata::spec::StepRow>& rows, std::vector<int32_t>& picks,
                  std::string& err) override {
        std::vector<int> next = std::exchange(repeat_rows_, {});
        // (a window launched early holds every row a step may use; with more than one guess a conversation the rows
        // a step leaves unused cost more GPU time than early launch saves, measured on the Strix Halo)
        const int guesses = strata::settings().int_or("early-launch-guesses", 1);
        if (!can_launch_early(rows, next) ||
            std::any_of(next.begin(), next.end(), [guesses](int n) { return n - 1 > guesses; }))
            next.clear();
        conv_.ver.set_early_next(std::move(next));
        // The drafter's reads must finish before the queued window can overwrite its source buffers.
        if (conv_.ver.has_early() && m_.mtp.stream() && !strata::core::gpu_stream_synchronize(m_.mtp.stream())) {
            err = "the drafter's reads of the last window did not complete";
            return false;
        }
        const bool ok = run_rows(rows, histories_, picks, err);
        count_draft_uses();
        conv_.ver.set_early_next({});
        if (!ok)
            return false;
        refine_pcie_shares();
        apply_plan_settings();
        return true;
    }
    bool reads_ram_experts() const override {
        return std::any_of(cards_.begin(), cards_.end(), [](const ModelCard& mc) {
            return mc.d_host != nullptr && mc.ver->is_gpu_plan() && mc.ver->get_ram_share() > 0;
        });
    }
    bool get_expert_skips(strata::core::ExpertSkips& skips) const override {
        skips = strata::core::get_expert_skips();
        return true;
    }
    void set_expert_skips(const strata::core::ExpertSkips& skips) override { strata::core::set_expert_skips(skips); }
    void set_expert_room(strata::core::ExpertRoom* room) override { m_.drive.d.room = room; }
    int get_experts_per_token() const override { return (int) m_.g.n_expert_used; }
    // (the percent as STRATA_ROUTE_PRIOR's logit bonus: ln(1 + pct/100), the router's probability times 1 + pct/100)
    int get_route_prior_pct() const override {
        return (int) std::lround(std::expm1(strata::core::get_route_prior()) * 100);
    }
    void set_route_prior_pct(int pct) override { strata::core::set_route_prior((float) std::log1p(pct / 100.0)); }
    bool prepare_group(int group, const std::vector<strata::spec::StepRow>& rows, std::string& err) override;
    bool finish_group(int group, std::vector<int32_t>& picks, std::string& err) override;
    bool keep_group(int group, const std::vector<strata::spec::StepRow>& rows, const std::vector<int>& kept,
                    bool drafting, std::string& err) override;
    bool keep_rows(const std::vector<strata::spec::StepRow>& rows, const std::vector<int>& kept, bool drafting,
                   std::string& err) override;
    int propose(strata::serve::PagedPart& last, int session, int32_t, int64_t, int n, int32_t* out,
                std::string& err, strata::spec::DraftContext* draft) override;
    bool switch_drafter(bool on, std::string& err) override;
    void set_draft_rule(strata::kernels::DraftRule rule) override { conv_.ver.set_draft_rule(rule); }
    bool wait_state(std::string& err) override;
    void describe(strata::Json& info) const override;
    void end_request() override;

private:
    /// Tells whether `card` runs no layers, but computes experts of the others'.
    bool is_lender(const PagedCard& card) const { return card.index < lent_.size(); }
    /// Gets which of `cards_` is `card`, which is no lender; and the engine's card of cards_[k].
    size_t get_model_index(const PagedCard& card) const { return card.index - lent_.size(); }
    PagedCard& get_paged_card(size_t k) const { return pcards_[lent_.size() + k]; }
    /// Gets a conversation's part on card `k`, and on the first one, which owns its host checkpoints.
    Part& get_card_part(const PagedParts& parts, size_t k) const { return get_part(*parts[lent_.size() + k]); }
    Part& get_lead(const PagedParts& parts) const { return get_card_part(parts, 0); }
    /// One card's part of the state a restore point keeps, taken while the other cards may be at other positions.
    using PartState = strata::core::RunningStateCopy;
    /// Saved states of the cards' parts; null where a part's live state is to be read.
    using PartStates = std::vector<const PartState*>;
    /// Copies card part `p`'s share of the state to `out`. Synchronizes its device.
    bool save_part_state(const Part& p, int64_t at, PartState& out, std::string& err) const;
    /// Copies the small state beside the page-pool regions, independent of the current layer cut (from `saved`
    /// where it has a part's).
    bool save_running_state(const PagedParts& parts, std::vector<uint8_t>& state, std::string& err,
                            const PartStates* saved = nullptr) const;
    /// Does keep_restore_point, taking the parts' states from `saved` where it has them.
    /// `whole`: `saved` holds the state of the one card that runs all layers, which the point may take over.
    bool keep_restore_point_from(const PagedParts& parts, const std::vector<int64_t>& ids, int64_t tokens,
                                 bool shared, const PartStates* saved, std::string& err, PartState* whole = nullptr);
    /// Keeps a restore point at `tokens` after a layer split's stopped read: the earlier cards' parts from the
    /// oldest entry of their `ahead` queues (none kept unless each is at `tokens`), the last card's live.
    void keep_read_by_all(const PagedParts& parts, const std::vector<int64_t>& ids, int64_t tokens,
                          const std::vector<std::deque<PartState>>& ahead);
    /// Restores the small state and the indexer's partially written pooled row.
    bool restore_running_state(const std::vector<uint8_t>& state, const PagedParts& parts,
                               const std::vector<int32_t>& live, std::string& err) const;
    /// Copies whole-model recurrent rows between a RAM checkpoint and the current GPU layer ranges (into the
    /// checkpoint from `saved` where it has a part's).
    bool copy_recurrent_state(std::vector<uint8_t>& state, const PagedParts& parts, bool to_gpu,
                              std::string& err, const PartStates* saved = nullptr) const;
    /// Holds the chain layout consumed by both synchronous and pipelined verifier calls.
    struct RowInputs {
        std::array<int, strata::kernels::kVerifyMaxT> sessions{};
        std::array<int32_t, strata::kernels::kVerifyMaxT> tokens{};
        std::array<int64_t, strata::kernels::kVerifyMaxT> positions{};
        int count = 0;
    };
    /// Keeps row arguments, picture coordinates and sampler histories alive through the wave.
    struct Group : RowInputs {
        std::vector<int32_t> picks;
        std::vector<std::vector<int32_t>> histories;
        int32_t* coordinates = nullptr;
        int device = 0;
        ~Group() {
            const strata::core::OnDevice on(device);
            (void) strata::core::release_host(coordinates);
        }
    };
    std::vector<std::unique_ptr<Group>> groups_;
    /// Runs card `k`'s verifier on a prepared Group: its pipeline stage.
    class CardRunner final : public strata::models::CardStage {
    public:
        CardRunner(PagedQwen& model, size_t k) : model_(model), k_(k) {}
        bool launch(int group, std::string& err) override;
        int poll(std::string& err) override;
        bool wait_writes(std::string& err) override { return model_.cards_[k_].ver->wait_commit(err); }

    private:
        PagedQwen& model_;
        const size_t k_;
    };
    /// Tells whether this step's window may launch the next step's early (Verifier::set_early_next), holding up to
    /// next_rows[i] rows for the i-th conversation of `rows`, as far as the conversations go: the setting early-launch
    /// on now, one card, no pictures, and the pages of those rows already held.
    bool can_launch_early(const std::vector<strata::spec::StepRow>& rows, const std::vector<int>& next_rows) const;
    std::vector<int> repeat_rows_;   ///< expect_repeat_step's, for the next decode step's run_rows only
    /// Converts the shared step's chains to the verifier's row arguments.
    static bool get_row_inputs(const std::vector<strata::spec::StepRow>& rows, RowInputs& inputs, std::string& err);
    /// Verifies `rows` in one window. `tails[r]` holds the tokens row r's conversation had read before the row's
    /// window, from which the penalties' recent tokens are taken (get_penalty_histories).
    bool run_rows(const std::vector<strata::spec::StepRow>& rows, const std::vector<const std::vector<int32_t>*>& tails,
                  std::vector<int32_t>& picks, std::string& err);
    /// Notes the LP lines of `picks`, the tokens after `rows`, from `ver`'s head logits (note_logprobs).
    void note_row_logprobs(const strata::core::Verifier& ver, const RowInputs& rows,
                           const std::vector<int32_t>& picks);
    /// Gets this window's rotary coordinates after ensuring its conversations' indexer tables are current.
    bool get_row_coordinates(const std::vector<strata::spec::StepRow>& rows, int32_t* out, std::string& err);
    /// Uploads changed indexer coordinates and, when shared, activates the prompt/drafter table.
    bool activate_images(int session, std::string& err, bool shared = true);
    std::vector<int32_t> pending_positions_;
    std::vector<float> image_rows_;
    std::vector<const float*> image_row_ptrs_;
    std::vector<Part*> leads_;
    std::vector<std::vector<int32_t*>> image_tables_;
    int draft_image_session_ = -1; ///< The conversation whose cell table the drafter currently holds.
    Model& m_;
    Conversation& conv_;   ///< card 0's prompt path and verify windows, shared by every conversation
    PagedCards& pcards_;
    ModelCards& cards_;
    Lenders& lent_;
    SplitDrive& split_;
    const strata::core::RamExperts& ram_;
    const strata::core::ExpertFiles& files_;   ///< the experts on the SSD, which the RAM's pool reads through
    ConversationDrafter* const drafter_;
    std::unique_ptr<strata::ngram::RowReadAhead> rows_ahead_;   ///< null for a model without an n-gram table
    /// Where the drafter finds its experts in the pool, given again to each load (switch_drafter)
    const strata::core::MtpDrafter::PoolExperts* const pool_experts_;
    const uint64_t drafter_bytes_;   ///< the drafter's own GPU memory (its dense weights, K/V table and buffers)
    const int sessions_;
    const int prompt_rows_; ///< The legacy verify width used for short prompt reads.
    uint64_t checkpoint_clock_ = 0; ///< Monotonic recency across active and restored chains.
    std::vector<int32_t> picks_;       ///< the last step's token after each row, for the drafter
    /// The experts that guesses routed to since count_draft_uses.  The adaptive tier's round changes the use counts
    /// while propose runs.
    std::vector<int32_t> draft_routes_;
    /// Counts them as the model's own, so that the adaptive tier brings in the popular ones.
    void count_draft_uses();
    std::vector<const std::vector<int32_t>*> histories_; ///< consumed tokens for the current step
    std::vector<int> history_lengths_; ///< each session's penalty window
    strata::qwen38::PcieAuto pcie_auto_;   ///< refines the cards' PCIe shares in the first decode windows
    /// Feeds a finished decode window to pcie_auto_ and, when it picks a new share, gives every card its own share
    /// for its link against the CPU pool's measured rate (as the older engine's layer split does).
    void refine_pcie_shares();
    /// Applies, for the next window, the live settings of where the missing experts are computed (pcie-frac; on one
    /// card gpu-expert-plan) and gives the cards that plan their own experts their PCIe share
    /// (Verifier::set_ram_share).
    void apply_plan_settings();
    double given_pcie_frac_ = -1.0;   ///< the pcie-frac setting apply_plan_settings last applied (-1: none)
    /// gpu-experts-only: the GPUs plan every missing expert themselves, whatever pcie-frac says
    const bool every_miss_ = strata::settings().is_on("gpu-experts-only", false);
    /// Does read_prompt's work; read_prompt then keeps the prompt's missed experts out of pcie_auto_'s readings.
    bool read_prompt_core(const PagedParts& parts, const std::vector<int64_t>& ids, int64_t from, int64_t n,
                          bool drafting, const PromptControl& control, int64_t& took, std::string& err);
    /// Each layer's dense weights on a card of the split (Model::get_layer_bytes), read once a cut is planned
    mutable std::vector<uint64_t> layer_dense_;
    /// Prevents a cut move when pack metadata could not establish its memory cost.
    mutable bool layer_dense_ok_ = true;
};

std::vector<int> take_lenders(Options& o, PagedSettings& s);
std::string get_split_hop_refusal(const Options& o);
std::string get_default_split_refusal(const Options& o);
std::vector<uint64_t> get_blob_bytes(const Model& m, bool drafter);
uint64_t get_drafter_blob_bytes(const Model& m);
bool has_drafter(const Model& m, const ModelCard& card);
uint64_t get_head_bind_bytes(const Model& m, const ModelCard& card);
int64_t get_pool_max_experts(const Model& m);
PagedCard& add_card(Model& m, Conversation& conv, PagedCards& cards, ModelCards& model_cards, GpuStage* stage);
bool open_pages(Model& m, PagedCard& card, ModelCard& mc, const PagedSettings& s, int64_t max_experts,
                std::string& err);
bool open_lender(Model& m, PagedCards& cards, LentWindow& lent, int device, const PagedSettings& s, std::string& err);
bool open_files(Model& m, strata::core::ExpertFiles& files, std::string& err);
bool open_ram(Model& m, PagedCards& cards, const ModelCards& model_cards, const PagedSettings& s,
              strata::core::ExpertFiles& files, strata::core::RamExperts& ram, std::string& err);
bool init_card_paths(Model& m, Conversation& conv, PagedCards& cards, ModelCards& model_cards, Lenders& lent,
                     SplitDrive& split, int handoff_rows, std::string& err);
void start_lane(Model& m, const ModelCards& model_cards, SplitDrive* split);
/// Tells whether card k's verify windows plan its experts on the GPU (Verifier::set_gpu_plan): always in
/// gpu-experts-only mode; on one card (`split` null) as the setting gpu-expert-plan says (by default not on an
/// integrated GPU, which `dev` names); on a layer split only with no PCIe share, which the GPU's plan does not give a
/// split's cards (their share and peer GPUs: the pool's plan).
bool is_gpu_plan_chosen(const SplitDrive* split, size_t k, int dev);
int64_t get_prompt_ceiling(int device);
std::string get_unsupported_reason(const Model& m);
/// Selects the single-gfx1151 IQ3_S policy; the verifier applies it only to fully resident batch graphs.
bool should_inline_resident_shared(const Model& m);
uint64_t read_size(const std::vector<uint8_t>& bytes, size_t& at);

}  // namespace

int run_paged_engine(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // each protocol line reaches the server as it is printed
    PagedSettings settings;
    if (const int status = strata::serve::take_paged_options(argc, argv, kProgram, settings); status >= 0)
        return status;
    prepare_process(argc, argv);
    Options o;
    bool have_tokens = false;
    if (const int status = parse_options(argc, argv, o, have_tokens); status >= 0) return status;
    // The runtime must not start before set_paged_runtime_env, so infer multi-GPU intent from the launcher's list.
    if (const int listed = count_listed_gpus(); o.layer_split.empty() && listed > 1) {
        if (const std::string why = get_default_split_refusal(o); why.empty())
            o.layer_split = "auto";
        else
            std::fprintf(stderr, "%s: %d GPUs listed, but %s; keeping single-GPU placement\n",
                         kProgram.c_str(), listed, why.c_str());
    }
    const std::string hop_refusal = get_split_hop_refusal(o);
    if (settings.remote_experts == "on" && !hop_refusal.empty()) {
        std::fprintf(stderr, "error: %s: --remote-experts on: %s; use --remote-experts auto or off\n", kProgram.c_str(),
                     hop_refusal.c_str());
        return 2;
    }
    // (early launch needs one GPU and no picture reader: PagedQwen::can_launch_early; --lookahead 0 loads no drafter)
    strata::serve::set_paged_runtime_env(settings, !o.layer_split.empty() && hop_refusal.empty(),
                                         !o.mtp.empty() && settings.step.lookahead != 0 && !o.vision &&
                                             o.layer_split.empty() &&
                                             strata::settings().is_on("early-launch", true));
    const std::vector<int> lenders = take_lenders(o, settings);
    // (the load may turn "auto" in `o` into the numbers it chose)
    const std::string layer_split = o.layer_split;
    prime_gpu_queues(get_main_device(o));
    const bool shared_stream_override = strata::settings().text("sh-stream") != nullptr;
    if (const int status = apply_device_defaults(o); status >= 0) return status;
    const int slots = strata::kernels::kVerifyMaxT;
    if (settings.step.concurrent < 0)
        settings.step.concurrent = strata::serve::get_default_concurrent(o.batch, settings.step.rows);
    // (what a lookup finds has rows of its own, --lookup-rows)
    const auto window_rows = strata::spec::get_window_rows(o.spec >= 2 ? o.spec : strata::kernels::kVerifyNarrowT,
                                                           o.mtp_max_t, 0, settings.lookup_chain);
    if (settings.step.lookahead < 0 && o.spec >= 2 && !o.mtp.empty())
        settings.step.lookahead = window_rows.total - 1;
    strata::serve::set_planned_draft_defaults(settings, !o.mtp.empty());
    if (settings.step.model_lookahead < 0 && window_rows.model > 0)
        settings.step.model_lookahead = window_rows.model - 1;
    if (const std::string why = strata::serve::get_step_settings_problem(settings.step, strata::kernels::kVerifyMaxT);
        !why.empty()) {
        std::fprintf(stderr, "error: strata-qwen4: %s\n", why.c_str());
        return 2;
    }
    bool drafting = settings.step.lookahead > 0 && !o.mtp.empty();
    settings.drafter = settings.drafter && drafting;
    if (settings.step.lookahead > 0 && o.mtp.empty() && settings.suffix_draft == 0 && settings.lookup_chain == 0) {
        std::fprintf(stderr, "error: strata-qwen4: --lookahead needs --mtp or --suffix-draft above 0\n");
        return 2;
    }
    // The paged engine owns the reserve, including its default. This also bypasses model.cpp's automatic
    // 2560 MiB floor on Windows discrete HIP GPUs >= 15 GiB; that floor has not been measured for this engine.
    o.vram_reserve_mib = (int) settings.vram_reserve_mib;
    o.vram_reserve_given = true;
    // The MTP's weights are loaded only with a lookahead; no K/V streaming (the pool replaces it)
    if (!drafting)
        o.mtp.clear();
    o.spec = strata::kernels::kVerifyMaxT;   // the verify windows' room: --rows may change up to it
    o.suffix_draft = 0;   // (else Model takes it for the drafter's rows and adds a lookup's, 8 at most)
    o.kv_resident = 0;
    if (settings.gpu_experts_only)   // (the GPU reads every missing expert in place: no staging room limits them)
        o.pcie_mode = "direct";
    // The engine lends the prompt paths their buffers from the page pools, for each prompt the largest chunk up to
    // --prefill (a ceiling here) that they can lend then
    const bool auto_ceiling = o.prefill_chunk <= 0;
    if (auto_ceiling)
        o.prefill_chunk = kPromptCeiling;
    if (o.resident_budget > 0 && settings.ram_mib < 0)
        settings.ram_mib = (int64_t) (o.resident_budget >> 20);
    if (o.expert_cache_per_layer) {
        std::fprintf(stderr, "error: strata-qwen4: --expert-cache-per-layer: its experts share the page pool\n");
        return 2;
    }
    strata::core::session_set_pool_state(true);
    Model m(o);
    if (settings.ram_mib >= 0)
        m.ram_pool_bytes = settings.ram_mib << 20;
    m.mtp.set_kv_in_pages(true);
    strata::core::MtpDrafter::PoolExperts pool_experts;   // (filled once the drafter's card has its pool)
    m.mtp.set_pool_experts(&pool_experts);
    Conversation conv;
    PagedCards cards;
    ModelCards model_cards;
    Lenders lent;
    m.open_expert_pages = [&](int64_t max_experts, std::string& err) {
        for (const int device : lenders)
            if (!open_lender(m, cards, lent.emplace_back(), device, settings, err))
                return false;
        PagedCard& card = add_card(m, conv, cards, model_cards, nullptr);
        return open_pages(m, card, model_cards.back(), settings,
                          m.auto_cache ? get_pool_max_experts(m) : max_experts, err);
    };
    m.open_stage_pages = [&](GpuStage& st, std::string& err) {
        PagedCard& card = add_card(m, conv, cards, model_cards, &st);
        return open_pages(m, card, model_cards[card.index], settings, get_pool_max_experts(m), err);
    };
    strata::serve::get_protocol().start_status("Reading the model's weights");
    if (const int status = m.load(); status != 0) return status;
    if (auto_ceiling && model_cards.size() == 1)
        m.o.prefill_chunk = get_prompt_ceiling(cards[lent.size()].dev);
    drafting = drafting && !o.mtp.empty();   // (Model::load clears --mtp when the drafter does not load)
    settings.drafter = settings.drafter && drafting;
    if (const int status = m.build_hit_tables(false); status != 0) return status;
    const bool inline_shared = !shared_stream_override && should_inline_resident_shared(m);
    if (inline_shared)
        std::fprintf(stderr, "strata-qwen4: fully resident IQ3_S windows keep shared projections on the main stream\n");
    for (ModelCard& mc : model_cards) {
        mc.ver->set_resident_shared_inline(inline_shared);
        mc.d_res = mc.stage != nullptr ? mc.stage->d_res : m.d_res;
        mc.ver->set_dynamic_residency(true);
        mc.ver->set_batch_self_commit_default(true);
        mc.ver->set_batch_commit_async(drafting && !m.multi_gpu);
        if (has_drafter(m, mc))
            pool_experts = {mc.d_res + m.g.n_layers * m.g.n_expert, mc.cache->device_slot(0), mc.cache->slot_bytes()};
    }
    // the GPU's own plan reads its share of the missing experts through the table (one card; a layer split's cards
    // use the host's plan, but in gpu-experts-only mode)
    for (size_t k = 0; (settings.gpu_experts_only || model_cards.size() == 1) && k < model_cards.size(); ++k) {
        const strata::core::OnDevice on(cards[lent.size() + k].dev);
        ModelCard& mc = model_cards[k];
        mc.d_host = static_cast<unsigned long long*>(
            strata::core::gpu_alloc_zeroed((size_t) (m.g.n_layers * m.g.n_expert) * sizeof(unsigned long long)));
        if (mc.d_host == nullptr) {
            std::fprintf(stderr, "error: strata-qwen4: no room for the host expert table\n");
            return 1;
        }
        mc.ver->set_host_experts(mc.d_host);
    }
    if (const std::string why = get_unsupported_reason(m); !why.empty()) {
        std::fprintf(stderr, "error: strata-qwen4: %s\n", why.c_str());
        return 2;
    }
    if (o.adapt_every != 0 && o.adapt_swaps > 0)   // the routings the adaptive tier counts (the drafter's last)
        m.drive.d.usage.assign((size_t) ((m.g.n_layers + (drafting ? 1 : 0)) * m.g.n_expert), 0.0f);
    std::string err;
    strata::core::ExpertFiles files;
    strata::core::RamExperts ram;
    if (!open_files(m, files, err) || !open_ram(m, cards, model_cards, settings, files, ram, err)) {
        std::fprintf(stderr, "error: strata-qwen4: %s\n", err.c_str());
        return 1;
    }
    m.use_expert_source(ram);
    // With --expert-cache auto the pools take as many experts as their pages fit (get_pool_max_experts), a number not
    // known here; the old engine's auto slot count, sized from CUDA0's free VRAM, stands in for it, so the "nearly
    // every expert is cached" exception can miss pools that hold more.
    if (!settings.expert_skip_hack)
        set_expert_skip_default(m, std::max(o.expert_cache, 0), kProgram.c_str());
    m.set_prompt_pinned_share();
    m.arm_prompt_cpu_share(cards[lent.size()].link.to_gbps);
    ConversationDrafter drafter;
    SplitDrive split;
    // The lane borrows the verifiers, split drive and expert sources until its thread stops.
    struct LaneStop {
        Model& m;
        ~LaneStop() {
            if (m.lane)
                m.lane->stop();
        }
    } lane_stop{m};
    // Live grouping needs up to kVerifyMaxT groups, each starting at group * kVerifyMaxT in the hand-offs.
    const int handoff_rows = strata::kernels::kVerifyMaxT * strata::kernels::kVerifyMaxT;
    if (!init_card_paths(m, conv, cards, model_cards, lent, split, handoff_rows, err)) {
        std::fprintf(stderr, "error: strata-qwen4: %s\n", err.c_str());
        return 1;
    }
    if (drafting && !drafter.init(m, slots, err)) {   // (optional: the engine serves without it, as when it is off)
        std::fprintf(stderr, "strata-qwen4: WARNING: the drafter is off: %s\n", err.c_str());
        settings.drafter = false;
    }
    // Proposals and changing group membership create many layouts; keep only recent captured graphs.
    if (drafting || model_cards.size() > 1)
        for (const ModelCard& mc : model_cards)
            mc.ver->set_batch_graph_limit(kWindowGraphs);
    PagedQwen model(m, conv, cards, model_cards, lent, split, ram, files, drafting ? &drafter : nullptr, slots,
                    window_rows.total);
    model.facts.layer_split = layer_split;
    // (loaded for the pool's layout of the drafter's K/V, and its experts ranked; may be switched on later)
    if (drafting && !settings.drafter && !model.switch_drafter(false, err)) {
        std::fprintf(stderr, "error: strata-qwen4: %s\n", err.c_str());
        return 1;
    }
    const int status = strata::serve::serve_paged_model(model, cards, ram, settings);
    if (const char* path = strata::settings().text("expert-profile-save");
        path != nullptr && status == 0 && strata::settings().is_on("save-expert-profile", true))
        std::fprintf(stderr, "%s: expert profile: %s\n", kProgram.c_str(),
                     strata::core::save_learned_profile(path, m.g.n_layers, m.g.n_expert, model.routed_since_start,
                                                        m.profile_all.empty() ? m.profile : m.profile_all).c_str());
    return status;
}

namespace {

PagedQwen::PagedQwen(Model& m, Conversation& conv, PagedCards& cards, ModelCards& model_cards, Lenders& lent,
                     SplitDrive& split, const strata::core::RamExperts& ram, const strata::core::ExpertFiles& files,
                     ConversationDrafter* drafter, int sessions, int prompt_rows)
    : m_(m), conv_(conv), pcards_(cards), cards_(model_cards), lent_(lent), split_(split), ram_(ram), files_(files),
      drafter_(drafter), pool_experts_(m.mtp.get_pool_experts()),
      drafter_bytes_(drafter != nullptr ? m.mtp.vram_bytes() : 0), sessions_(sessions), prompt_rows_(prompt_rows) {
    const Options& o = m.o;
    facts.name = kProgram;
    facts.n_layers = m.g.n_layers;
    facts.n_expert = m.g.n_expert;
    facts.shared_experts = 1;
    strata::kernels::init_routing_counts((int) facts.n_layers, (int) facts.n_expert, (int) facts.shared_experts);
    facts.context = o.max_context;
    facts.extra_resident_vram = 10ull << 30;
    facts.max_rows = strata::kernels::kVerifyMaxT;
    facts.end_tokens = o.eos_ids;
    facts.has_drafter = drafter != nullptr;
    for (size_t k = 0; k < cards_.size(); ++k)
        stages_.push_back(std::make_unique<CardRunner>(*this, k));
    facts.draft_rule.kind = strata::kernels::DraftRule::Exact;
    // (a shared start is pinned, which needs room for the chain's root and leaf beside it, as for the old engine's pin)
    strata::core::ConversationStateSizes sizes;
    std::string err;
    if (o.prompt_cache >= 3 && strata::core::conversation_state_sizes(m.g, sizes, err))
        facts.restore_points = strata::core::get_restore_point_cap(sizes.gdn, o.prompt_cache);
    if (o.prompt_cache > 0)
        facts.checkpoints = {o.turn_token, o.tail_role_token, o.prompt_cache_root, o.prompt_cache_every};
    facts.keeps_read_start = cards_.size() == 1 && o.prompt_cache > 0;
    facts.points_while_reading = conv.sp.copies_points() && o.prompt_cache > 0 ? kPointsInRead : 0;
    if (m.ss.ple.table != nullptr && strata::settings().is_on("ple-read-ahead", true)) {
        rows_ahead_ = std::make_unique<strata::ngram::RowReadAhead>(m.ple_table, m.ss.ple.consts);
        conv.sp.wait_for_rows = [this](int64_t upto) { rows_ahead_->wait(upto); };
    }
    facts.drafter_label = "MTP";
    facts.plans_drafts = true;
    if (!o.native_shards.empty())
        facts.numbers = strata::models::read_number_tokens(o.native_shards.front());
    facts.kv_quantization = core::qsa_kv_q4() ? "Q4_0" : core::qsa_kv_int8() ? "INT8" : "FP16";
    facts.draft_limits.confidence = (float) o.spec_min_p;
    facts.drafter_start = "--mtp and a --lookahead above 0";
    facts.expert_bytes = get_blob_bytes(m, false);
    if (drafter != nullptr)
        facts.drafter_expert_bytes = get_drafter_blob_bytes(m) * (uint64_t) m.g.n_expert;
    const int64_t pool_experts = get_pool_max_experts(m);
    const auto& ranked = lent.empty() ? m.profile_all : m.profile;
    for (size_t i = 0; i < ranked.size() && (int64_t) i < pool_experts; ++i)
        facts.split_ranking.push_back({ranked[i].first, ranked[i].second});
    facts.gpu_experts = pool_experts;
    facts.adapt_every = o.adapt_every < 0 ? 4 : o.adapt_every;
    facts.adapt_every_beside = o.adapt_every < 0 ? 1 : o.adapt_every;
    facts.adapt_swaps = o.adapt_swaps;
    facts.adapt_min_gain = o.adapt_min_gain;
    facts.adapt_decay = o.adapt_decay;
    std::string name;
    uint64_t total = 0, free = 0;
    bool is_integrated = false;
    strata::core::read_gpu_memory(conv.ver.device(), name, total, free, is_integrated);
    // (cards that split the layers, and a GPU that shares the RAM, stop for the moves: other ways were not measured)
    facts.adapts_while_guessing = facts.adapts_beside_guessing = cards_.size() == 1 && !is_integrated;
    facts.adapts_lent_experts = !lent.empty();
    facts.row_bytes = (uint64_t) m.g.n_embd * sizeof(float);
    facts.cpu_expert_ms = kCpuExpertMs;
    const bool cards_refined = model_cards.size() == 1 || pcie_auto_split_ok();
    if (o.pcie_frac_auto && o.pcie_probe_gbps > 0.0 && o.peer_device < 0 && cards_refined) {
        pcie_auto_.on = true;
        pcie_auto_.link_gbps = o.pcie_probe_gbps;
        double sum = 0.0;
        for (const uint64_t b : facts.expert_bytes)
            sum += (double) b;
        pcie_auto_.blob_bytes = sum / (double) facts.expert_bytes.size();
    }
    given_pcie_frac_ = strata::settings().double_or("pcie-frac", -1.0);   // (the start's, already in o.pcie_frac)
    apply_plan_settings();
}

void PagedQwen::apply_plan_settings() {
    if (const double frac = strata::settings().double_or("pcie-frac", -1.0); frac >= 0.0 && frac != given_pcie_frac_) {
        given_pcie_frac_ = frac;
        pcie_auto_.on = false;
        m_.o.pcie_frac = frac;
        m_.drive.d.pcie_num = get_pcie_num(frac);
        for (size_t k = 0; k < cards_.size(); ++k) {   // (as a --pcie-frac given at the start: every card's share)
            if (cards_[k].stage != nullptr)
                cards_[k].stage->pcie_frac = frac;
            split_.pcie_num[k] = m_.drive.d.pcie_num;
        }
        std::fprintf(stderr, "%s: PCIe share: pcie_frac %.2f (pcie-frac)\n", kProgram.c_str(), frac);
    }
    for (size_t k = 0; k < cards_.size(); ++k) {
        strata::core::Verifier& ver = *cards_[k].ver;
        // (the pool's plan knows no lenders: the CPU would compute their experts too)
        ver.set_gpu_plan(!lent_.empty() ||
                         is_gpu_plan_chosen(cards_.size() > 1 ? &split_ : nullptr, k, ver.device()));
        ver.set_ram_share(every_miss_ ? 256 : m_.drive.d.pcie_num);
    }
}

void PagedQwen::refine_pcie_shares() {
    Options& o = m_.o;
    double tc_us = 0.0, rate = 0.0;
    const double nf = pcie_auto_.window(m_.drive.d.ms_run, m_.drive.d.multi_misses, o.pcie_frac, &tc_us, &rate);
    if (nf < 0.0)
        return;
    std::fprintf(stderr, "%s: PCIe share: the CPU pool takes %.0f us per missed expert (%.1f GB/s of expert bytes), "
                         "the link %.1f GB/s -> pcie_frac %.2f (was %.2f; --pcie-frac N fixes it)\n",
                 kProgram.c_str(), tc_us, rate, pcie_auto_.link_gbps, nf, o.pcie_frac);
    o.pcie_frac = nf;
    m_.drive.d.pcie_num = get_pcie_num(nf);
    if (cards_.size() < 2)
        return;
    split_.pcie_num[0] = m_.drive.d.pcie_num;
    for (size_t k = 1; k < cards_.size(); ++k) {
        GpuStage* stage = cards_[k].stage;
        if (stage == nullptr || !(stage->link_gbps > 0.0))
            continue;
        stage->pcie_frac = get_pcie_share(stage->link_gbps, rate);
        split_.pcie_num[k] = get_pcie_num(stage->pcie_frac);
        std::fprintf(stderr, "%s: PCIe share: %s (link %.1f GB/s) -> pcie_frac %.2f\n", kProgram.c_str(),
                     get_paged_card(k).id.c_str(), stage->link_gbps, stage->pcie_frac);
    }
}

PagedParts PagedQwen::make_parts(PagedCard& card, size_t first, size_t count, std::string& err) {
    using namespace strata::core;
    if (is_lender(card)) {
        PagedParts empty;
        while (empty.size() < count)
            empty.push_back(std::make_unique<strata::models::EmptyPart>());
        return empty;
    }
    ModelCard& mc = cards_[get_model_index(card)];
    const OnDevice on(card.dev);
    // every session on the card reads the engine's own session's rope table there
    const QsaState* rope = &mc.own->qsa_states[mc.own->qsa_primary()];
    // (carved for every layer, as the card's own session: a moved cut changes the layers they are for)
    const uint64_t bytes = session_bytes(m_.g, m_.o.max_context, m_.K, 0, -1, false);
    if (first == 0 && !mc.ver->init_slots(std::vector<SessionState*>((size_t) sessions_, mc.own), err))
        return {};
    image_tables_.resize(cards_.size());
    auto& image_tables = image_tables_[get_model_index(card)];
    PagedParts parts;
    for (size_t i = 0; i < count; ++i) {
        auto part = std::make_unique<Part>(m_, mc, card.dev);
        if (strata::core::allocate_device(&part->mem, bytes,
            {"other", "Device allocations", "Conversation working buffers"}) != cudaSuccess ||
            session_init(m_.g, m_.o.max_context, m_.K, part->mem, part->ss, 0, -1, rope) == 0) {
            char text[160];
            std::snprintf(text, sizeof text, "no room for conversation %zu's session on %s (%.1f MiB)", i,
                          card.id.c_str(), (double) bytes / 1048576.0);
            err = text;
            return {};
        }
        if (m_.o.vision) {
            part->image_table = static_cast<int32_t*>(gpu_alloc_zeroed(m_.mrope_host.size() * sizeof(int32_t)));
            if (!part->image_table) {
                err = "no room for the conversation's image coordinates";
                return {};
            }
            image_tables.push_back(part->image_table);
        }
        session_set_layers(part->ss, m_.g, card.lb, card.le);
        PleRun& ple = part->ss.ple;   // the engine's PLE weights and buffers, with this conversation's history
        ple = mc.own->ple;
        ple.token = &part->ss.ple_token;
        ple.prev = part->ss.ple_prev;
        ple.hist = part->ss.ple_hist;
        session_zero(part->ss, m_.g, nullptr, mc.cs);
        mc.ver->bind_slot((int) (first + i), &part->ss);
        if (get_model_index(card) == 0)
            leads_.push_back(part.get());
        parts.push_back(std::move(part));
    }
    if (gpu::synchronize_stream((cudaStream_t) mc.cs) != cudaSuccess) {
        err = "the conversations' sessions on " + card.id + ": " + err;
        return {};
    }
    mc.ver->set_slot_image_tables({image_tables.begin(), image_tables.end()});
    return parts;
}

/// Gets the bytes of one expert of each of `m`'s layers, then (`drafter`) of its MTP drafter's layer when it has one
/// (--mtp): the pool of the card that runs the drafter keeps its experts as layer n_layers.
std::vector<uint64_t> get_blob_bytes(const Model& m, bool drafter) {
    std::vector<uint64_t> blobs;
    for (int64_t l = 0; l < m.g.n_layers; ++l)
        blobs.push_back(strata::kernels::cpu::expert_layout().blob_bytes(l));
    if (drafter && !m.o.mtp.empty())
        blobs.push_back(get_drafter_blob_bytes(m));
    return blobs;
}

/// Gets the bytes of one expert of `m`'s MTP drafter (--mtp) as its folder stores them.
uint64_t get_drafter_blob_bytes(const Model& m) {
    strata::core::MtpDrafter::ExpertForm form;
    std::string err;
    // (the drafter's load refused a folder whose form cannot be read, and cleared --mtp)
    strata::core::MtpDrafter::read_expert_form(m.o.mtp, m.g, form, err);
    return form.blob_bytes;
}

/// Gets whether `card` runs `m`'s MTP drafter (--mtp), which Model::load_drafter puts on a layer split's last card.
bool has_drafter(const Model& m, const ModelCard& card) {
    return !m.o.mtp.empty() && card.stage == m.get_drafter_stage();
}

/// Gets the most experts the GPUs' page pools admit together: --expert-cache N as given, and with --expert-cache auto
/// every profiled expert, so that each pool takes as many as its pages fit.  The auto slot count the load computes is
/// the old engine's cache, sized from CUDA0's free VRAM in slots of the largest blob before the pools open; used as
/// the pools' cap it left them nearly empty whatever --gpu-mib gave them (546 slots: ~1.5 GiB of 6.6 + 9.5 GiB).
int64_t get_pool_max_experts(const Model& m) {
    if (!m.auto_cache)
        return m.o.expert_cache;
    const int64_t all = m.profile_all.empty() ? (int64_t) m.profile.size() : (int64_t) m.profile_all.size();
    return std::max<int64_t>(all, m.o.expert_cache);
}

/// Tells whether `m`'s MTP drafter is loaded (switched on), so that its card's pool wants the drafter's experts.
bool is_drafting(const Model& m) {
    return !m.o.mtp.empty() && m.mtp.vram_bytes() > 0;
}

/// Gets the experts of the expert profile of layers [lb, le), hottest first.  With a layer split, `max_experts` (the
/// most the GPUs hold: --expert-cache) becomes how many of them are among the profile's first `max_experts`, so that
/// the cards hold the experts one GPU would; without one, they are CUDA0's profile and `max_experts` stays.  The card
/// of the last layers puts the drafter's experts first while it is on (is_drafting), each beyond `max_experts`.
std::vector<strata::core::ExpertKey> get_card_ranking(const Model& m, int64_t lb, int64_t le, int64_t& max_experts) {
    std::vector<strata::core::ExpertKey> ranking;
    if (lb == le) {   // (a card that only lends experts)
        max_experts = 0;
        return ranking;
    }
    if (le == m.g.n_layers && is_drafting(m))
        for (int32_t e = 0; e < (int32_t) m.g.n_expert; ++e)
            ranking.push_back({(int32_t) m.g.n_layers, e});
    const int64_t drafter = (int64_t) ranking.size();
    if (m.profile_all.empty()) {
        for (const auto& [layer, expert] : m.profile)
            ranking.push_back({layer, expert});
        max_experts += drafter;
        return ranking;
    }
    int64_t held = 0;
    for (size_t i = 0; i < m.profile_all.size(); ++i)
        if (const auto [layer, expert] = m.profile_all[i]; layer >= lb && layer < le) {
            ranking.push_back({layer, expert});
            held += (int64_t) i < max_experts;
        }
    max_experts = held + drafter;
    return ranking;
}

/// Gets the regions a conversation keeps in the pool of `card` (whose pool is open; `mc` its model side) when the card
/// runs layers [lb, le): ConversationPages::get_layout's for its session carved for them, and the drafter's K/V region
/// of its pool when it runs the drafter (has_drafter).
bool get_card_layout(const Model& m, const PagedCard& card, const ModelCard& mc, int64_t lb, int64_t le,
                     strata::core::StateLayout& layout, std::string& err) {
    strata::core::SessionState carve = *mc.own;   // (a copy of the description only: the memory stays the session's)
    strata::core::session_set_layers(carve, m.g, lb, le);
    if (!ConversationPages::get_layout(m.g, carve, nullptr, layout, err))
        return false;
    if (has_drafter(m, mc))
        layout.regions.push_back(card.experts.pool().layout().regions.back());
    return true;
}

/// Gets the GPU memory `card`'s pool leaves free for the model besides the engine's reserve and what is allocated
/// there: the drafter's head when the card runs it (has_drafter) and has not bound it.  Before the start (`started`
/// false), also what the start allocates on the card after its pool: the head, and what the old engine measured after
/// its expert cache (kLateAllocMib: the BLAS libraries' handles and workspaces, the modules loaded on first use and
/// the verify windows; on a later stage of a layer split, kStageLateAllocMib and kWindowMib).  (The prompt path's
/// buffers are lent from the pool.)
uint64_t get_gpu_keep(const Model& m, const ModelCard& card, bool started) {
    const int64_t late_mib = started ? 0 : card.stage == nullptr ? strata::core::kLateAllocMib :
        strata::program::split_walk::kStageLateAllocMib + strata::program::stage_reserve::kWindowMib;
    return ((uint64_t) late_mib << 20) +
           (has_drafter(m, card) && (!started || m.mtp.vram_bytes() == 0) ? get_head_bind_bytes(m, card) : 0);
}

/// Gets the GPU memory binding the drafter's head on `card` adds to the drafter's (MtpDrafter::bind_bytes).
uint64_t get_head_bind_bytes(const Model& m, const ModelCard& card) {
    return m.mtp.bind_bytes((card.stage != nullptr ? card.stage->head : m.native_head).row_bytes(), m.n_vocab);
}

/// Gets the default of --prefill for a model on the one card `device`.  Larger chunks copy the missing experts fewer
/// times, but take more memory from the resident ones, which the answer waits for: with Qwen4-35B-A3B on an RTX 3080
/// 20 GB, reading 12,950 tokens and writing 300 took 4.40 s in one chunk and 4.67 s in two (4 starts).
int64_t get_prompt_ceiling(int device) {
    const strata::core::OnDevice on(device);
    std::string name;
    uint64_t total = 0, free = 0;
    bool integrated = false;
    strata::core::read_gpu_memory(device, name, total, free, integrated);
    return total >= (15ull << 30) && strata::prefill::runs_here_as_measured(-1) ? kLargePromptCeiling : kPromptCeiling;
}

/// Gets what card `mc`'s prompt path borrows to read in chunks of `chunk` tokens (Prefill::bytes_needed and
/// host_bytes_needed) while it is the current device; `hand_off`: the card hands its rows to a next one.
strata::serve::PromptBuffers get_prompt_bytes(const Model& m, const ModelCard& mc, int64_t chunk, bool hand_off) {
    return {strata::prefill::Prefill::bytes_needed(m.g, *mc.own, chunk, m.srcp != nullptr),
            strata::prefill::Prefill::host_bytes_needed(chunk, hand_off)};
}

/// Gives card `k` its layers in its prompt path and verify windows (PagedCard::lb and le), as their stage of the layer
/// split, handing their rows on to the next card's.
void set_stage(const PagedCards& cards, const ModelCards& model_cards, size_t k) {
    const PagedCard& card = cards[cards.size() - model_cards.size() + k];
    const ModelCard& mc = model_cards[k];
    const bool last = k + 1 == model_cards.size();
    mc.sp->set_stage(card.lb, card.le, last ? nullptr : model_cards[k + 1].sp);
    mc.ver->set_stage(card.lb, card.le, mc.hand_in, mc.hand_out);
}

bool PagedQwen::get_card_layout(const PagedCard& card, int64_t lb, int64_t le, strata::core::StateLayout& layout,
                                std::string& err) const {
    if (is_lender(card)) {
        layout = strata::models::EmptyPart::get_layout();
        return true;
    }
    return qwen38::get_card_layout(m_, card, cards_[get_model_index(card)], lb, le, layout, err);
}

uint64_t PagedQwen::get_gpu_keep(const PagedCard& card) const {
    return is_lender(card) ? 0 : qwen38::get_gpu_keep(m_, cards_[get_model_index(card)], true);
}

uint64_t PagedQwen::get_drafter_weight_bytes(const PagedCard& card) const {
    return !is_lender(card) && has_drafter(m_, cards_[get_model_index(card)]) ? drafter_bytes_ : 0;
}

std::vector<strata::core::ExpertKey> PagedQwen::get_card_ranking(int64_t lb, int64_t le, int64_t& max_experts) const {
    return qwen38::get_card_ranking(m_, lb, le, max_experts);
}

bool PagedQwen::publish_residency(const PagedCard& card, const std::vector<const uint8_t*>& host,
                                  std::string& err) {
    // (the engine publishes every card at once, between two windows: all get their part of the same shares)
    std::vector<const std::vector<int32_t>*> lent;
    for (size_t s = 0; s < lent_.size(); ++s)
        lent.push_back(&pcards_[s].lent);
    const ExpertShares shares = share_experts(m_.host_res, lent);
    if (is_lender(card)) {
        const std::vector<int32_t>& slots = shares.lent[card.index];
        std::vector<const uint8_t*> at(slots.size());
        for (size_t i = 0; i < at.size(); ++i)
            if (slots[i] != strata::core::kNotResident)
                at[i] = card.experts.pool().page_address((strata::core::PageId) slots[i]);
        return lent_[card.index].set_addresses(std::move(at), err);
    }
    const strata::core::OnDevice on(card.dev);
    if (const cudaError_t e = m_.put_residency(cards_[get_model_index(card)].d_res, shares.main); e != cudaSuccess) {
        err = "the expert residency table of " + card.id + ": " + cudaGetErrorString(e);
        return false;
    }
    if (unsigned long long* d_host = cards_[get_model_index(card)].d_host) {
        const int64_t ne = m_.g.n_expert;
        std::vector<unsigned long long> at((size_t) (m_.g.n_layers * ne), 0);
        for (size_t i = (size_t) (card.lb * ne); i < (size_t) (card.le * ne) && i < host.size(); ++i)
            at[i] = shares.main[i] == strata::kernels::kOnHelper ? 0 : (unsigned long long) host[i];
        // waits for its own DMA as put_residency does: the windows' non-blocking streams would not wait for it
        if (!strata::core::gpu_copy(d_host, at.data(), at.size() * sizeof at[0]) ||
            gpu::synchronize_stream(nullptr) != cudaSuccess) {
            err = "the host expert table of " + card.id + " could not be written";
            return false;
        }
    }
    // the adaptive tier counts a prompt's routings too, which costs a download of its ids per layer: only while the
    // card lacks some of its layers' experts, since the tier can move none in otherwise
    const int64_t ne = m_.g.n_expert;
    const bool lacking = !m_.drive.d.usage.empty() &&
                         std::any_of(m_.host_res.begin() + card.lb * ne, m_.host_res.begin() + card.le * ne,
                                     [](int32_t slot) { return slot < 0; });
    auto& on_routes = cards_[get_model_index(card)].sp->on_routes;
    if (!lacking) {
        on_routes = nullptr;
        return true;
    }
    on_routes = [this](int64_t layer, const int32_t* ids, int64_t n) {
        const float per =
            strata::core::get_prompt_routing_weight(strata::core::kPromptRoutings, m_.g.n_expert_used, n);
        for (int64_t i = 0; i < n; ++i)
            if (ids[i] >= 0 && ids[i] < m_.g.n_expert)
                m_.drive.d.usage[(size_t) (layer * m_.g.n_expert + ids[i])] += per;
    };
    return true;
}

bool PagedQwen::set_card_layers(const PagedCard& card, std::string& err) {
    ModelCard& mc = cards_[get_model_index(card)];
    if (!mc.ver->drop_batch_graphs(err))
        return false;
    {   // the dense weights follow the layers: those of the layers gained load before the others are freed, so that a
        // load that fails leaves the card as it was
        const strata::core::OnDevice on(card.dev);
        strata::core::WeightTable& wt = mc.stage != nullptr ? mc.stage->wt : m_.wt;
        strata::core::NativeDense& dense = mc.stage != nullptr ? mc.stage->dense : m_.native_dense;
        std::map<int64_t, void*>& arenas = mc.stage != nullptr ? mc.stage->layer_arenas : m_.layer_arenas;
        const size_t held = arenas.size();
        if (!m_.load_card_layers(wt, dense, arenas, card.lb, card.le, err)) {
            m_.release_card_layers(wt, dense, arenas, mc.stage != nullptr ? mc.stage->lb : 0,
                                   mc.stage != nullptr ? mc.stage->le
                                                       : m_.split_at.empty() ? m_.g.n_layers : m_.split_at[0]);
            return false;
        }
        const size_t gained = arenas.size() - held;
        m_.release_card_layers(wt, dense, arenas, card.lb, card.le);
        const size_t freed = held + gained - arenas.size();
        if (gained != 0 || freed != 0)
            std::fprintf(stderr, "%s: %s holds the dense weights of layers %lld-%lld (%zu loaded, %zu freed)\n",
                         kProgram.c_str(), card.id.c_str(), (long long) card.lb, (long long) card.le - 1, gained,
                         freed);
    }
    if (mc.stage != nullptr) {
        mc.stage->lb = card.lb;
        mc.stage->le = card.le;
    }
    strata::core::session_set_layers(*mc.own, m_.g, card.lb, card.le);
    set_stage(pcards_, cards_, get_model_index(card));
    split_.end[get_model_index(card)] = card.le;
    m_.split_at.clear();   // (complete once the last card has its layers)
    for (size_t k = 1; k < cards_.size(); ++k)
        m_.split_at.push_back(get_paged_card(k).lb);
    return true;
}

strata::core::LayerSizes PagedQwen::get_layer_sizes(uint64_t page) const {
    const strata::core::ModelGeometry& g = m_.g;
    const std::vector<strata::core::StateRegion>& whole = ram_.pages().pool().layout().regions;   // (every layer's)
    strata::core::LayerSizes sizes;
    sizes.prompt = get_prompt_price();
    std::string err;
    if (layer_dense_.empty() && !m_.get_layer_bytes(strata::core::WeightTable(), layer_dense_, err)) {
        std::fprintf(stderr, "warning: %s: the layers' dense weights could not be priced, so the layer cut stays: %s\n",
                     kProgram.c_str(), err.c_str());
        layer_dense_ok_ = false;
        layer_dense_.assign((size_t) g.n_layers, 0);
    }
    sizes.dense = layer_dense_;
    constexpr size_t fixed = 1;
    for (int64_t l = 0, qsa = 0; l < g.n_layers; ++l) {
        const bool is_qsa = is_qsa_layer(g, l);
        sizes.expert.push_back((strata::kernels::cpu::expert_layout().blob_bytes(l) + page - 1) / page * page);
        sizes.fixed_state.push_back(is_qsa ? 0 : whole[0].unit_bytes / (uint64_t) g.n_gdn_layers());
        sizes.token_bytes.push_back(is_qsa
            ? whole[fixed + (size_t) qsa++].unit_bytes / whole[fixed].unit_tokens() : 0);
    }
    return sizes;
}

bool PagedQwen::can_run_layers(int64_t lb, int64_t le) const {
    // a card needs a GDN layer and a QSA layer
    const int64_t interval = std::max<int64_t>(m_.g.qsa_interval, 1), qsa = le / interval - lb / interval;
    return layer_dense_ok_ && qsa != 0 && qsa != le - lb;
}

strata::core::RegionSpan PagedQwen::get_gpu_span(const PagedCard& card) const {
    if (is_lender(card))
        return strata::models::EmptyPart::get_span();
    return strata::core::get_packed_span(0, card.experts.pool().layout().regions[0].unit_bytes, 1);
}

strata::core::RegionSpan PagedQwen::get_ram_span(int64_t lb, int64_t le) const {
    if (lb == le)
        return strata::models::EmptyPart::get_span();
    const strata::core::ModelGeometry& g = m_.g;
    const int64_t interval = std::max<int64_t>(g.qsa_interval, 1), q0 = lb / interval, q1 = le / interval;
    const uint64_t layer = ram_.pages().pool().layout().regions[0].unit_bytes / (uint64_t) g.n_gdn_layers();
    constexpr size_t fixed = 1;
    return strata::core::get_packed_span((uint64_t) (lb - q0) * layer, (uint64_t) (le - q1 - (lb - q0)) * layer,
                                         fixed + (size_t) q0, le == g.n_layers ? SIZE_MAX : (size_t) (q1 - q0));
}

bool PagedQwen::attach_hop(PagedCard& card, std::string& err) {
    if (!lent_.empty())   // (the start made what computes the experts that a lender holds)
        return true;
    ModelCard& mc = cards_[get_model_index(card)];
    if (!mc.hop.attach(card.dev, *mc.cache, card.lent.data(), m_.g.n_layers, m_.g.n_expert, err))
        return false;
    split_.hop[card.index] = &mc.hop;
    return true;
}

void PagedQwen::report_hops() const {
    if (const strata::core::Verifier& ver = conv_.ver;
        !lent_.empty() && (ver.computed_twice > 0 || strata::settings().is_on("check-lent-experts", false)))
        std::fprintf(stderr, "%s: %s%lld of %lld routed entries so far were computed by both the GPU that runs the "
                     "layers and a lender\n", kProgram.c_str(), ver.computed_twice > 0 ? "error: " : "",
                     (long long) ver.computed_twice, (long long) ver.computed_entries);
    if (m_.o.stats) {
        const auto& d = m_.drive.d;
        std::fprintf(stderr, "strata-qwen4: profile totals: cpu_misses=%lld gpu_hits=%lld cpu_run=%.3f "
                             "plan=%.3f jobs=%.3f ms\n", (long long) d.multi_misses,
                     (long long) d.cache_hits, d.ms_run, d.ms_plan, d.ms_jobs);
        std::fprintf(stderr, "strata-qwen4: file totals: reads=%lld bytes=%llu time=%.3f ms\n",
                     (long long) files_.reads(), (unsigned long long) files_.get_read_bytes(), files_.get_read_ms());
        for (const ModelCard& card : cards_) {
            const auto& v = *card.ver;
            std::fprintf(stderr, "strata-qwen4: verify totals: windows=%lld wait=%.3f pool=%.3f host=%.3f "
                                 "commit=%.3f ms\n", (long long) v.windows, v.ms_wait, v.ms_pool,
                         v.ms_host, v.ms_commit);
            const std::string profile = card.ver->profile_report();
            if (!profile.empty())
                std::fprintf(stderr, "%s\n", profile.c_str());
        }
    }
    for (size_t k = 0; k < cards_.size(); ++k)
        if (const strata::core::PeerExperts& hop = cards_[k].hop; hop.experts() > 0)
            std::fprintf(stderr, "strata-qwen4: so far %s computed %lld experts of other cards' layers (%lld rows) in "
                                 "one hop each layer, %.1f ms waited for\n",
                         get_paged_card(k).id.c_str(), (long long) hop.experts(), (long long) hop.entries(),
                         hop.ms_wait);
}

bool PagedQwen::prepare_images(const strata::serve::Command& request, const std::vector<int64_t>& ids,
                                std::vector<strata::core::ConversationImageKey>& images, std::string& err) {
    pending_positions_.clear();
    image_rows_.clear();
    image_row_ptrs_.clear();
    const std::string* const file = request.find("pictures");
    if (!file)
        return true;
    if (!m_.o.vision) {
        err = "this engine was started without --vision";
        return false;
    }
    pending_positions_.resize(m_.mrope_host.size());
    std::vector<uint64_t> keys;
    for (const auto& [name, value] : request.args)
        if (name == "img_keys")
            keys = strata::serve::parse_hex_list(value);
    constexpr int64_t kImagePad = 248056;   // <|image_pad|>
    return strata::models::read_prompt_images(*file, ids, kImagePad, m_.g.n_embd, keys, &pending_positions_,
                                              image_rows_, image_row_ptrs_, images, err);
}

bool PagedQwen::activate_images(int session, std::string& err, bool shared) {
    if (!m_.o.vision)
        return true;
    Part& lead = *leads_[(size_t) session];
    if (!shared && lead.image_table_ready)
        return true;
    const auto& positions = lead.image_positions.empty() ? m_.mrope_host : lead.image_positions;
    const size_t bytes = positions.size() * sizeof(int32_t);
    // Captured consumers use nonblocking streams, so the cached table must arrive before they launch.
    for (size_t k = 0; k < cards_.size(); ++k) {
        const strata::core::OnDevice on(get_paged_card(k).dev);
        int32_t* table = k == 0 ? m_.d_mrope : cards_[k].stage->mrope;
        strata::kernels::mrope_table_set(table);
        int32_t* cached = image_tables_[k][(size_t) session];
        if ((!lead.image_table_ready && !strata::core::gpu_copy(cached, positions.data(), bytes)) ||
            (shared && (!strata::core::gpu_copy_2d_async(table, bytes, cached, bytes, bytes, 1, nullptr) ||
                        !strata::core::gpu_stream_synchronize(nullptr)))) {
            err = "the image position upload failed";
            return false;
        }
    }
    lead.image_table_ready = true;
    if (shared)
        draft_image_session_ = session;
    return true;
}

void PagedQwen::start_request(int session, const strata::serve::RequestStart& r) {
    strata::kernels::SamplerParams sp = strata::sample::get_sampler_params(r.sampling);
    if (history_lengths_.size() < (size_t) sessions_)
        history_lengths_.resize((size_t) sessions_);
    history_lengths_[(size_t) session] = std::min(sp.penalty_last_n, 4096);
    conv_.ver.set_slot_sampling(session, sp);
    Part& lead = *leads_[(size_t) session];
    lead.checkpoint_enabled = true;
    lead.read_from = INT64_MAX;
    lead.pin = facts.restore_points > 0 ? std::max<int64_t>(0, r.shared_start) : 0;
    for (const auto& [key, value] : r.keys)
        if (key == "ckpt")
            lead.checkpoint_enabled = std::atoi(value.c_str()) != 0;
    if (lead.pin > 0)
        for (Checkpoint& c : lead.checks)
            c.shared = c.pos == lead.pin;
}

// The state beside the pages is every QSA layer's indexer state (tail, dead, block_pos) in the layers' order, its
// size first, then the PLE history of the card that owns layer 1, its size first.
// Image rotary coordinates, when present, follow the history.
bool PagedQwen::save_part_state(const Part& p, int64_t at, PartState& out, std::string& err) const {
    const strata::core::OnDevice on(p.dev);
    out.at = at;
    if (!strata::core::resize_running_copy(p.ss, m_.g, out, err) ||
        !strata::core::conversation_unpaged_save(p.ss, m_.g, out.unpaged, err))
        return false;
    if (!strata::core::gpu_copy(out.gdn.data(), p.ss.gdn_state, out.gdn.size())) {
        err = "the card's recurrent state could not be copied";
        return false;
    }
    strata::core::count_gpu_traffic(p.dev, 0, out.gdn.size());
    return true;
}

bool PagedQwen::save_running_state(const PagedParts& parts, std::vector<uint8_t>& state, std::string& err,
                                   const PartStates* saved) const {
    strata::core::ConversationStateSizes z;
    if (!strata::core::conversation_state_sizes(m_.g, z, err))
        return false;
    std::vector<uint8_t> qsa, ple;
    for (size_t i = 0; i < cards_.size(); ++i) {
        const Part& p = get_card_part(parts, i);
        const strata::core::OnDevice on(p.dev);
        std::vector<uint8_t> one;   // the PLE history, then each of the card's QSA layers' (tail, dead, block_pos)
        if (saved != nullptr && (*saved)[i] != nullptr)
            one = (*saved)[i]->unpaged;
        else if (!strata::core::conversation_unpaged_save(p.ss, m_.g, one, err))
            return false;
        const size_t n = one.size() - (size_t) p.ss.qsa_alloc * (z.tail + z.dead + z.block_pos);
        if (p.ss.layer_lo <= 1 && p.ss.layer_hi > 1) {
            strata::core::append_state_u64(ple, n);
            strata::core::append_state_bytes(ple, one.data(), n);
        }
        qsa.insert(qsa.end(), one.begin() + (std::ptrdiff_t) n, one.end());
    }
    state.clear();
    strata::core::append_state_vector(state, qsa);
    state.insert(state.end(), ple.begin(), ple.end());
    const auto& positions = get_lead(parts).image_positions;
    if (!positions.empty())
        strata::core::append_state_vector(state, positions);
    return true;
}

bool PagedQwen::restore_running_state(const std::vector<uint8_t>& state, const PagedParts& parts,
                              const std::vector<int32_t>& live, std::string& err) const {
    strata::core::ConversationStateSizes z;
    if (!strata::core::conversation_state_sizes(m_.g, z, err))
        return false;
    const size_t per_layer = z.tail + z.dead + z.block_pos;
    size_t at = 0;
    const size_t qsa = read_size(state, at);
    if (qsa > state.size() - at || qsa != (size_t) m_.g.n_qsa_layers() * per_layer) {
        err = "the paused conversation's QSA state is damaged";
        return false;
    }
    const auto qsa_begin = state.begin() + (std::ptrdiff_t) at;
    at += qsa;
    const size_t n = read_size(state, at);
    if (n > state.size() - at) {
        err = "the paused conversation's PLE state is damaged";
        return false;
    }
    const size_t ple_at = at;
    at += n;
    for (size_t k = 0; k < cards_.size(); ++k) {
        Part& p = get_card_part(parts, k);
        const strata::core::OnDevice on(p.dev);
        if ((size_t) (p.ss.qsa_ord0 + p.ss.qsa_alloc) * per_layer > qsa) {
            err = "the paused conversation's running state is damaged";
            return false;
        }
        std::vector<uint8_t> one(state.begin() + (std::ptrdiff_t) ple_at,
                                 state.begin() + (std::ptrdiff_t) (ple_at + n));
        const auto first = qsa_begin + (std::ptrdiff_t) ((size_t) p.ss.qsa_ord0 * per_layer);
        one.insert(one.end(), first, first + (std::ptrdiff_t) ((size_t) p.ss.qsa_alloc * per_layer));
        if (!strata::core::conversation_unpaged_restore(one, p.ss, m_.g, live, err))
            return false;
    }
    Part& lead = get_lead(parts);
    lead.image_table_ready = false;
    auto& positions = lead.image_positions;
    positions.clear();
    if (at < state.size()) {
        const uint64_t n = read_size(state, at);
        if (!m_.o.vision || n == 0 || n % 3 != 0 || n > (state.size() - at) / sizeof(int32_t) ||
            at + n * sizeof(int32_t) != state.size()) {
            err = "the paused conversation's image positions are invalid";
            return false;
        }
        // The table has a cell per position of the context it was saved with (open_pause_file checked that the
        // tokens fit this one): past the prompt each cell is the previous one plus 1 (read_prompt_images), so a
        // longer context continues that run.
        positions.resize(m_.mrope_host.size());
        const size_t kept = std::min((size_t) n, positions.size());
        std::memcpy(positions.data(), state.data() + at, kept * sizeof(int32_t));
        for (size_t i = kept; i < positions.size(); ++i)
            positions[i] = positions[i - 3] + 1;
    }
    return true;
}

bool PagedQwen::save_state(const PagedParts& parts, std::vector<uint8_t>& state, std::string& err) const {
    std::vector<uint8_t> running;
    if (!save_running_state(parts, running, err))
        return false;
    state.clear();
    strata::core::append_state_vector(state, running);
    write_rewind_checkpoints(state, get_lead(parts).checks);
    return true;
}

bool PagedQwen::restore_state(const std::vector<uint8_t>& state, const PagedParts& parts,
                              const std::vector<int32_t>& live, int64_t kept, std::string& err) const {
    strata::core::StateReader reader{state};
    std::vector<uint8_t> running;
    std::vector<Checkpoint> checks;
    reader.take_vector(running);
    strata::core::ConversationStateSizes sizes;
    if (!strata::core::conversation_state_sizes(m_.g, sizes, err))
        return false;
    if (!read_rewind_checkpoints(reader, (uint64_t) m_.o.prompt_cache, live.size(), sizes.gdn, checks) ||
        !reader.ok || reader.at != state.size()) {
        err = "the paused conversation's rewind directory is damaged";
        return false;
    }
    // (the running state after all of `live` has dead rows that would be written past the pages of `kept` tokens)
    if ((size_t) kept == live.size() && !restore_running_state(running, parts, live, err))
        return false;
    get_lead(parts).checks = std::move(checks);
    return true;
}

bool PagedQwen::keeps_rewind_branch(const PagedParts& parts, int64_t tokens) const {
    const auto& checks = get_lead(parts).checks;
    return std::none_of(checks.begin(), checks.end(), [tokens](const Checkpoint& c) {
        return c.pos == tokens && c.turn && !c.shared;
    });
}

std::vector<int64_t> PagedQwen::get_rewind_points(const PagedParts& parts) const {
    std::vector<int64_t> points;
    for (const Checkpoint& c : get_lead(parts).checks)
        points.push_back(c.pos);
    return points;
}

bool PagedQwen::rewind(const PagedParts& parts, int64_t tokens, std::string& err) {
    auto& checks = get_lead(parts).checks;
    Checkpoint* found = strata::core::touch_restore_point(checks, checkpoint_clock_, tokens);
    if (found == nullptr) {
        err = "no checkpoint at token " + std::to_string(tokens);
        return false;
    }
    if (!wait_state(err))
        return false;
    if (!copy_recurrent_state(found->recurrent, parts, true, err))
        return false;
    // The restore needs the token count for the indexer and the final two IDs for the PLE history.
    size_t at = 0;
    const int32_t previous = (int32_t) read_size(found->state, at);
    const int32_t last = (int32_t) read_size(found->state, at);
    std::vector<int32_t> ids((size_t) tokens, 0);
    ids.back() = last;
    if (tokens > 1)
        ids[ids.size() - 2] = previous;
    const std::vector<uint8_t> state(found->state.begin() + (std::ptrdiff_t) at, found->state.end());
    return restore_running_state(state, parts, ids, err);
}

bool PagedQwen::copy_recurrent_state(std::vector<uint8_t>& state, const PagedParts& parts, bool to_gpu,
                                     std::string& err, const PartStates* saved) const {
    strata::core::ConversationStateSizes sizes;
    if (!strata::core::conversation_state_sizes(m_.g, sizes, err))
        return false;
    if (!to_gpu)
        state.resize(sizes.gdn);
    if (state.size() != sizes.gdn) {
        err = "the checkpoint's recurrent state has the wrong size";
        return false;
    }
    const size_t layer_bytes = sizes.gdn / (size_t) m_.g.n_gdn_layers();
    for (size_t i = 0; i < cards_.size(); ++i) {
        Part& p = get_card_part(parts, i);
        const strata::core::OnDevice on(p.dev);
        void* host = state.data() + (size_t) p.ss.gdn_ord0 * layer_bytes;
        const size_t bytes = (size_t) p.ss.gdn_alloc * layer_bytes;
        if (!to_gpu && saved != nullptr && (*saved)[i] != nullptr && (*saved)[i]->gdn.size() == bytes) {
            std::memcpy(host, (*saved)[i]->gdn.data(), bytes);
            continue;
        }
        if (!strata::core::gpu_copy(to_gpu ? p.ss.gdn_state : host, to_gpu ? host : p.ss.gdn_state, bytes)) {
            err = "the checkpoint's recurrent state could not be copied";
            return false;
        }
        strata::core::count_gpu_traffic(p.dev, to_gpu ? bytes : 0, to_gpu ? 0 : bytes);
    }
    return true;
}

bool PagedQwen::keep_restore_point(const PagedParts& parts, const std::vector<int64_t>& ids, int64_t tokens,
                                   bool shared, std::string& err) {
    return keep_restore_point_from(parts, ids, tokens, shared, nullptr, err);
}

bool PagedQwen::keep_restore_point_from(const PagedParts& parts, const std::vector<int64_t>& ids, int64_t tokens,
                                        bool shared, const PartStates* saved, std::string& err, PartState* whole) {
    Part& lead = get_lead(parts);
    if (!lead.checkpoint_enabled)
        return true;
    shared = shared || tokens == lead.pin;
    if (Checkpoint* there = strata::core::touch_restore_point(lead.checks, checkpoint_clock_, tokens)) {
        there->shared = there->shared || shared;
        return true;
    }
    Checkpoint captured;
    captured.turn = tokens > lead.read_from && tokens + 1 < (int64_t) ids.size() &&
        tokens == strata::core::find_prompt_turn_boundary(ids, 0, m_.o.turn_token, m_.o.tail_role_token);
    strata::core::append_state_u64(captured.state, tokens > 1 ? (uint64_t) ids[(size_t) tokens - 2] : UINT64_MAX);
    strata::core::append_state_u64(captured.state, (uint64_t) ids[(size_t) tokens - 1]);
    std::vector<uint8_t> state;
    if (whole != nullptr)
        captured.recurrent = std::move(whole->gdn);
    if (!wait_state(err) || !save_running_state(parts, state, err, saved) ||
        (whole == nullptr && !copy_recurrent_state(captured.recurrent, parts, false, err, saved)))
        return false;
    captured.state.insert(captured.state.end(), state.begin(), state.end());
    const auto pick_victim = [this](const std::vector<strata::core::MarkUse>& u) {
        std::vector<uint64_t> stamps;
        std::vector<int64_t> lengths;
        auto pinned = std::make_unique<bool[]>(u.size());
        for (size_t i = 0; i < u.size(); ++i) {
            stamps.push_back(u[i].used);
            lengths.push_back(u[i].pos);
            pinned[i] = u[i].shared;
        }
        return (int) (m_.o.prompt_cache_spread
            ? strata::core::conv_cache::spread_victim(lengths.data(), stamps.data(), stamps.size(),
                                                      m_.o.prompt_cache, nullptr, pinned.get())
            : strata::core::conv_cache::eviction_victim(stamps.data(), stamps.size(), m_.o.prompt_cache,
                                                        nullptr, pinned.get()));
    };
    if (Checkpoint* saved = strata::core::make_restore_point_room(
            lead.checks, checkpoint_clock_, tokens, shared, (int) m_.o.prompt_cache, pick_victim)) {
        saved->turn = captured.turn;
        saved->state = std::move(captured.state);
        saved->recurrent = std::move(captured.recurrent);
    }
    return true;
}

bool PagedQwen::read_prompt_core(const PagedParts& parts, const std::vector<int64_t>& ids, int64_t from, int64_t n,
                                 bool drafting, const PromptControl& control, int64_t& took, std::string& err) {
    get_lead(parts).read_from = from;
    took = n;
    const auto& on_chunk = control.on_chunk;
    if (!activate_images((int) get_lead(parts).id() - 1, err))
        return false;
    conv_.sp.embd_rows = image_row_ptrs_.empty() ? nullptr : image_row_ptrs_.data();
    for (size_t k = 0; k < cards_.size(); ++k)
        cards_[k].sp->set_session(get_card_part(parts, k).ss);
    std::vector<int32_t> next;   // the drafter's: the token after each of the chunk's
    strata::prefill::Prefill& last = *cards_.back().sp;   // which has the head
    if (n <= m_.o.short_read && image_row_ptrs_.empty()) {
        if (drafting && !drafter_->preserve_pending_rows(cards_.back().ver->final_R_all(), err))
            return false;
        const int session = (int) get_lead(parts).id() - 1;
        int64_t turn = from + n;
        if (m_.o.prompt_cache > 0 && m_.o.turn_token >= 0)
            for (int64_t i = from + n - 1; i > from; --i)
                if (ids[(size_t) i] == m_.o.turn_token) {
                    turn = i;
                    break;
                }
        size_t next_point = 0;
        for (int64_t pos = from; pos < from + n;) {
            int64_t end = pos < turn ? turn : from + n;
            if (next_point < control.points.size())
                end = std::min(end, control.points[next_point].pos);
            const int count = (int) std::min<int64_t>(prompt_rows_, end - pos);
            std::vector<strata::spec::StepRow> rows;
            std::vector<int32_t> picks((size_t) count);
            next.assign(ids.begin() + pos + 1, ids.begin() + pos + count + 1);
            for (int t = 0; t < count; ++t)
                rows.push_back({session, (int32_t) ids[(size_t) (pos + t)], pos + t, t - 1});
            const int64_t recent = history_lengths_[(size_t) session];
            const std::vector<int32_t> tail(ids.begin() + std::max<int64_t>(pos - recent, 0), ids.begin() + pos);
            if (!run_rows(rows, std::vector<const std::vector<int32_t>*>(rows.size(), &tail), picks, err) ||
                !keep_rows(rows, {count}, false, err))
                return false;
            Part& part = get_card_part(parts, cards_.size() - 1);
            if (drafting && !drafter_->read_prompt(nullptr, part.pages, part.ss, cards_.back().ver->final_R_all(),
                    next.data(), count, pos, (int64_t) ids.size(), err))
                return false;
            if (!on_chunk(pos, count, err))
                return false;
            pos += count;
            if (next_point < control.points.size() && control.points[next_point].pos == pos &&
                !keep_restore_point(parts, ids, pos, control.points[next_point++].shared, err))
                return false;
        }
        return true;
    }
    bool refused = false;   // on_chunk asked to stop: every card has read up to the chunk it was given
    last.on_chunk = [&](const float* R_rows, int64_t T, int64_t pos0, std::string& e) -> bool {
        if (drafting) {
            next.assign(ids.begin() + pos0 + 1, ids.begin() + pos0 + T + 1);
            Part& part = get_card_part(parts, cards_.size() - 1);
            if (!drafter_->read_prompt(&last, part.pages, part.ss, R_rows, next.data(), T, pos0, (int64_t) ids.size(),
                                       e))
                return false;
        }
        refused = !on_chunk(pos0, T, e);
        return !refused;
    };
    // A layer split's whole read: the earlier cards run ahead of the last one, so a stop keeps a restore point where
    // the last card stopped, made of the parts of the state each earlier card saved at that chunk's end.
    const bool keep_on_stop = cards_.size() > 1 && n > conv_.sp.chunk() && get_lead(parts).checkpoint_enabled;
    std::mutex ahead_mu;
    std::vector<std::deque<PartState>> ahead(cards_.size() - 1);   // per earlier card, from the oldest chunk end
    int64_t read_by_all = -1;   // the tokens every card has read
    for (size_t k = 0; keep_on_stop && k < cards_.size(); ++k)
        cards_[k].sp->on_stage_chunk = [&, k](int64_t done, std::string& e) {
            if (k < ahead.size()) {
                PartState s;
                if (!save_part_state(get_card_part(parts, k), done, s, e))
                    return false;
                const std::lock_guard<std::mutex> lock(ahead_mu);
                ahead[k].push_back(std::move(s));
                return true;
            }
            const std::lock_guard<std::mutex> lock(ahead_mu);
            read_by_all = done;
            for (std::deque<PartState>& d : ahead)
                while (!d.empty() && d.front().at < done)
                    d.pop_front();
            return true;
        };
    last.on_progress = control.on_progress;
    conv_.sp.should_stop = control.should_stop;
    // A read stopped inside a chunk has overwritten the running state: what it was at `from` becomes a restore point.
    std::optional<PartState> start;
    if (facts.keeps_read_start && from > 0 && image_row_ptrs_.empty() && get_lead(parts).checkpoint_enabled) {
        start.emplace().at = from;
        if (conv_.sp.copies_points())   // (beside the read)
            conv_.sp.start = &*start;
        else if (!save_part_state(get_lead(parts), from, *start, err))
            return false;
    }
    std::vector<PartState> points(control.points.size());   // (facts.points_while_reading: one card has all layers)
    for (size_t i = 0; i < points.size(); ++i) {
        points[i].at = control.points[i].pos;
        conv_.sp.points.push_back(&points[i]);
    }
    bool ok = conv_.read_prompt(ids.data() + from, n, from, err);
    conv_.sp.points.clear();
    conv_.sp.start = nullptr;
    last.on_progress = nullptr;
    conv_.sp.should_stop = nullptr;
    last.on_chunk = nullptr;
    for (ModelCard& card : cards_)
        card.sp->on_stage_chunk = nullptr;
    if (!ok && !(refused && n <= conv_.sp.chunk()))   // (else a layer may have run past the last on_chunk)
        took = -1;
    const PartStates at_start{start ? &*start : nullptr};
    if (std::string why; !ok && !refused && start && start->at >= 0 && err == "cancelled" &&
                         !keep_restore_point_from(parts, ids, from, false, &at_start, why, &*start))
        std::fprintf(stderr, "warning: strata: the stopped prompt's restore point at token %lld was not kept: %s\n",
                     (long long) from, why.c_str());
    if (!ok && keep_on_stop && refused && read_by_all > from)
        keep_read_by_all(parts, ids, read_by_all, ahead);
    // (a read refused after its last chunk has gone past the points too, and its tokens stay)
    std::string why;
    for (size_t i = 0; (ok || (refused && took == n)) && i < points.size(); ++i) {
        const PartStates state{&points[i]};
        if (points[i].at < 0 || keep_restore_point_from(parts, ids, points[i].at, control.points[i].shared, &state, why,
                                                        &points[i]))
            continue;
        if (ok)
            err = why;
        return false;
    }
    return ok;
}

void PagedQwen::keep_read_by_all(const PagedParts& parts, const std::vector<int64_t>& ids, int64_t tokens,
                                 const std::vector<std::deque<PartState>>& ahead) {
    PartStates saved(cards_.size(), nullptr);
    for (size_t k = 0; k < ahead.size(); ++k) {
        if (ahead[k].empty() || ahead[k].front().at != tokens)
            return;
        saved[k] = &ahead[k].front();
    }
    if (std::string err; !keep_restore_point_from(parts, ids, tokens, false, &saved, err))
        std::fprintf(stderr, "warning: strata: the stopped prompt's restore point at token %lld was not kept: %s\n",
                     (long long) tokens, err.c_str());
}

bool PagedQwen::run_rows(const std::vector<strata::spec::StepRow>& rows,
                         const std::vector<const std::vector<int32_t>*>& tails, std::vector<int32_t>& picks,
                         std::string& err) {
    RowInputs inputs;
    if (!get_row_inputs(rows, inputs, err))
        return false;
    const int S = inputs.count;
    if (m_.o.vision) {
        std::vector<int32_t> coordinates((size_t) S * 3);
        if (!get_row_coordinates(rows, coordinates.data(), err))
            return false;
        for (size_t k = 0; k < cards_.size(); ++k) {
            const strata::core::OnDevice on(get_paged_card(k).dev);
            int32_t* table = cards_[k].ver->get_batch_image_table();
            if (!strata::core::gpu_copy(table, coordinates.data(), coordinates.size() * sizeof(int32_t))) {
                err = "the step's image position upload failed";
                return false;
            }
        }
    }
    conv_.ver.set_batch_histories(strata::serve::get_penalty_histories(rows, tails, history_lengths_));
    if (!conv_.run_rows(inputs.sessions.data(), S, inputs.tokens.data(), inputs.positions.data(), picks.data(), err))
        return false;
    for (int r = 0; r < S; ++r)
        if (conv_.ver.nonfinite_in(r))
            picks[(size_t) r] = -1;
    picks_ = picks;
    note_row_logprobs(conv_.ver, inputs, picks);
    return true;
}

bool PagedQwen::prepare_group(int group, const std::vector<strata::spec::StepRow>& rows, std::string& err) {
    if (groups_.size() <= (size_t) group)
        groups_.resize((size_t) group + 1);
    if (!groups_[(size_t) group])
        groups_[(size_t) group] = std::make_unique<Group>();
    Group& g = *groups_[(size_t) group];
    if (!get_row_inputs(rows, g, err))
        return false;
    g.histories = strata::serve::get_penalty_histories(rows, histories_, history_lengths_);
    size_t history_tokens = 0;
    for (const auto& history : g.histories)
        history_tokens += history.size();
    if (!cards_.back().ver->reserve_batch_history(history_tokens, err))
        return false;
    g.device = pcards_.back().dev;
    if (drafter_) {
        const strata::core::OnDevice on(g.device);
        if (!drafter_->reserve_snapshots(conv_.ver.final_R_all(), err))
            return false;
    }
    if (m_.o.vision) {
        if (g.coordinates == nullptr && strata::core::allocate_host((void**) &g.coordinates,
            (size_t) strata::kernels::kVerifyMaxT * 3 * sizeof(int32_t), cudaHostAllocPortable, {"other",
                "Device allocations", "Conversation working buffers"}) != cudaSuccess) {
            err = "the group's picture coordinates do not fit";
            return false;
        }
        if (!get_row_coordinates(rows, g.coordinates, err))
            return false;
    }
    for (size_t k = 0; k < cards_.size(); ++k)
        if (!cards_[k].ver->prepare_slot_rows(g.sessions.data(), (int) rows.size(),
            group * strata::kernels::kVerifyMaxT, g.tokens.data(), g.positions.data(), err))
            return false;
    return true;
}

bool PagedQwen::CardRunner::launch(int group, std::string& err) {
    Group& g = *model_.groups_[(size_t) group];
    auto& v = *model_.cards_[k_].ver;
    const strata::core::OnDevice on(model_.get_paged_card(k_).dev);
    if (g.coordinates) {
        int32_t* table = v.get_batch_image_table();
        if (gpu::copy_async(table, g.coordinates, (size_t) g.count * 3 * sizeof(int32_t),
                            cudaMemcpyHostToDevice, v.stream()) != cudaSuccess) {
            err = "the pipeline's picture coordinate upload failed";
            return false;
        }
    }
    v.set_batch_histories(g.histories, false);
    return v.launch_slot_rows(g.sessions.data(), g.count, group * strata::kernels::kVerifyMaxT,
                              g.tokens.data(), g.positions.data(), err);
}

int PagedQwen::CardRunner::poll(std::string& err) {
    return model_.cards_[k_].ver->batch_poll(err);
}

bool PagedQwen::finish_group(int group, std::vector<int32_t>& picks, std::string& err) {
    Group& g = *groups_[(size_t) group];
    auto& verifier = *cards_.back().ver;
    if (!verifier.restore_slot_commit_inputs(g.sessions.data(), g.count,
            group * strata::kernels::kVerifyMaxT, g.tokens.data(), g.positions.data(), err))
        return false;
    verifier.set_batch_histories(g.histories, false);
    if (!verifier.finish_slot_rows(group * strata::kernels::kVerifyMaxT, picks, err))
        return false;
    count_draft_uses();
    g.picks = picks;
    note_row_logprobs(verifier, g, picks);
    refine_pcie_shares();
    return true;
}

bool PagedQwen::keep_group(int group, const std::vector<strata::spec::StepRow>& rows,
                          const std::vector<int>& kept, bool drafting, std::string& err) {
    Group& g = *groups_[(size_t) group];
    std::vector<int> keep((size_t) sessions_, 0);
    size_t c = 0;
    strata::spec::for_each_window(rows, [&](size_t first, size_t) { keep[(size_t) rows[first].session] = kept[c++]; });
    for (auto& card : cards_) {
        if (!card.ver->restore_slot_commit_inputs(g.sessions.data(), (int) rows.size(),
                group * strata::kernels::kVerifyMaxT, g.tokens.data(), g.positions.data(), err) ||
            !card.ver->commit_slot_prefixes(keep.data(), err, false))
            return false;
    }
    return !drafting || drafter_->note_window(rows, kept, g.picks.data(), err, cards_.back().ver->final_R_all());
}

bool PagedQwen::keep_rows(const std::vector<strata::spec::StepRow>& rows, const std::vector<int>& kept, bool drafting,
                          std::string& err) {
    std::vector<int> keep((size_t) sessions_, 0);
    size_t c = 0;
    strata::spec::for_each_window(rows, [&](size_t first, size_t) { keep[(size_t) rows[first].session] = kept[c++]; });
    const bool all = rows.size() == kept.size();   // one row each, kept
    // Serial turns must preserve the owned rows of conversations that are waiting for their next turn.
    if (drafting && !drafter_->note_window(rows, kept, picks_.data(), err,
            drafter_->get_snapshot_bytes() ? conv_.ver.final_R_all() : nullptr))
        return false;
    return all ? conv_.ver.commit_slots(err) : conv_.ver.commit_slot_prefixes(keep.data(), err);
}

int PagedQwen::propose(strata::serve::PagedPart& last, int session, int32_t, int64_t, int n, int32_t* out,
                       std::string& err, strata::spec::DraftContext* draft) {
    if (!drafter_->has_pending_rows(session))
        return 0;
    const bool upload = draft_image_session_ != session || !leads_[(size_t) session]->image_table_ready;
    if (!activate_images(session, err, false))
        return -1;
    if (m_.o.vision && upload) {
        const strata::core::OnDevice on(m_.mtp.device());
        int32_t* table = cards_.back().stage ? cards_.back().stage->mrope : m_.d_mrope;
        strata::kernels::mrope_table_set(table);
        const size_t bytes = m_.mrope_host.size() * sizeof(int32_t);
        // Commits read per-conversation tables, so the drafter's shared table can travel on its own stream.
        if (!strata::core::gpu_copy_2d_async(table, bytes, image_tables_.back()[(size_t) session], bytes,
                                            bytes, 1, m_.mtp.stream())) {
            err = "the drafter's image position copy failed";
            return -1;
        }
        draft_image_session_ = session;
    }
    Part& part = get_part(last);
    m_.mtp.set_meanwhile(while_guessing);
    const int got = drafter_->propose(session, part.pages, part.ss, conv_.ver.final_R_all(), n, out, err, draft);
    if (got < 0)
        (void) wait_state(err);
    else if (n > 0)
        draft_routes_.insert(draft_routes_.end(), m_.mtp.get_routed().begin(), m_.mtp.get_routed().end());
    return got;
}

void PagedQwen::count_draft_uses() {
    for (const int32_t expert : draft_routes_) {
        if (std::vector<float>& usage = m_.drive.d.usage; !usage.empty())
            usage[(size_t) (m_.g.n_layers * m_.g.n_expert + expert)] += 1.0f;
        else
            pcards_.back().experts.note_use({(int32_t) m_.g.n_layers, expert});
    }
    draft_routes_.clear();
}

bool PagedQwen::can_launch_early(const std::vector<strata::spec::StepRow>& rows,
                                 const std::vector<int>& next_rows) const {
    // The verifier's ar_on covers trunk layers; tier moves can also refill missing drafter experts.
    if (!strata::settings().is_on("early-launch", true) || cards_.size() != 1 || m_.o.vision ||
        !std::all_of(m_.host_res.begin(), m_.host_res.end(), [](int32_t slot) { return slot >= 0; }))
        return false;
    size_t c = 0;   // (a conversation's next rows start after its last row here at the latest)
    return strata::spec::for_each_window(rows, [&](size_t, size_t end) {
        return c < next_rows.size() &&
               leads_[(size_t) rows[end - 1].session]->can_reserve_without_growth(rows[end - 1].pos + 1 + next_rows[c++]);
    }) && c == next_rows.size();
}

bool PagedQwen::get_row_inputs(const std::vector<strata::spec::StepRow>& rows, RowInputs& inputs,
                               std::string& err) {
    if (rows.size() > strata::kernels::kVerifyMaxT) {
        err = "a step of " + std::to_string(rows.size()) + " rows exceeds the verify window";
        return false;
    }
    inputs.count = (int) rows.size();
    for (size_t r = 0; r < rows.size(); ++r) {
        const auto& row = rows[r];
        const bool follows = r > 0 && rows[r - 1].session == row.session;
        if (row.parent != (follows ? (int) r - 1 : -1)) {
            err = "strata-qwen4's verify windows take each conversation's rows as a chain";
            return false;
        }
        inputs.sessions[r] = row.session;
        inputs.tokens[r] = row.token;
        inputs.positions[r] = row.pos;
    }
    return true;
}

void PagedQwen::note_row_logprobs(const strata::core::Verifier& ver, const RowInputs& rows,
                                  const std::vector<int32_t>& picks) {
    for (int r = 0; r < rows.count; ++r)
        note_logprobs(rows.sessions[(size_t) r], rows.positions[(size_t) r], picks[(size_t) r], ver.vocab(),
                      [&](float* out) { return ver.copy_logits(r, out); });
}

bool PagedQwen::get_row_coordinates(const std::vector<strata::spec::StepRow>& rows, int32_t* out, std::string& err) {
    for (size_t r = 0; r < rows.size(); ++r) {
        if ((r == 0 || rows[r - 1].session != rows[r].session) && !activate_images(rows[r].session, err, false))
            return false;
        const auto& table = leads_[(size_t) rows[r].session]->image_positions;
        for (int axis = 0; axis < 3; ++axis)
            out[r * 3 + axis] = table.empty() ? (int32_t) rows[r].pos : table[(size_t) rows[r].pos * 3 + axis];
    }
    return true;
}

bool PagedQwen::switch_drafter(bool on, std::string& err) {
    if (!on) {
        m_.unload_drafter();
        if (std::vector<float>& usage = m_.drive.d.usage; !usage.empty())   // (or the adaptive tier brings them back)
            std::fill(usage.begin() + m_.g.n_layers * m_.g.n_expert, usage.end(), 0.0f);
    } else {
        m_.mtp.set_kv_in_pages(true);
        m_.mtp.set_pool_experts(pool_experts_);
        if (!m_.load_drafter(err) || !drafter_->init(m_, sessions_, err)) {
            m_.unload_drafter();
            return false;
        }
    }
    // The drafter's experts join its card's ranking (get_card_ranking), pushing out the card's least ranked experts,
    // or leave it.  On a layer split with hops this drops the experts the card held for other cards until the engine
    // places them again (its next pool resize or cut move).
    PagedCard& card = pcards_.back();
    int64_t most = get_pool_max_experts(m_);
    auto ranking = get_card_ranking(card.lb, card.le, most);
    if (!lent_.empty()) {   // (a lender keeps the experts that it holds)
        std::erase_if(ranking, [&](const strata::core::ExpertKey& key) {
            const size_t i = (size_t) (key.layer * m_.g.n_expert + key.expert);
            return std::any_of(pcards_.begin(), pcards_.end(), [&](const PagedCard& c) {
                return i < c.lent.size() && c.lent[i] != strata::core::kNotResident;
            });
        });
    }
    card.experts.set_ranking(ranking, on ? std::min(most, card.experts.count_fitting(ranking)) : most);
    return true;
}

void PagedQwen::describe(strata::Json& info) const {
    int64_t resident = 0;
    for (const ModelCard& card : cards_)
        resident += card.cache->resident();
    info.add("engine", STRATA_VERSION).add("kv", m_.o.kv).add("resident_experts", resident)
        .add("prefill_chunk", m_.o.prefill_chunk);
}

strata::serve::PromptBuffers PagedQwen::get_prompt_buffers(const PagedCard& card, int64_t chunk,
                                                          int64_t tokens) const {
    if (is_lender(card) || (tokens <= m_.o.short_read && image_row_ptrs_.empty()))   // (the verify windows read it)
        return {};
    const strata::core::OnDevice on(card.dev);   // (which kernels run, and so the buffers, depends on the card)
    const size_t k = get_model_index(card);
    return get_prompt_bytes(m_, cards_[k], chunk, k + 1 < cards_.size());
}

bool PagedQwen::raise_prompt_ceiling(int64_t chunk, std::string& err) {
    for (size_t k = 0; k < cards_.size(); ++k) {
        const strata::core::OnDevice on(get_paged_card(k).dev);
        if (!cards_[k].sp->raise_chunk_limit(chunk, err))
            return false;
    }
    m_.o.prefill_chunk = chunk;
    return true;
}

bool PagedQwen::lay_out_prompt(const PagedCard& card, int64_t chunk, uint8_t* device, uint8_t* host,
                               std::string& err) {
    if (is_lender(card))
        return true;
    const size_t k = get_model_index(card);
    strata::prefill::Prefill& sp = *cards_[k].sp;
    if (chunk == 0)
        return sp.idle(err);
    const strata::serve::PromptBuffers b = get_prompt_bytes(m_, cards_[k], chunk, k + 1 < cards_.size());
    return sp.relayout(chunk, device, b.device, err, host, b.host);
}

void PagedQwen::end_request() {
    if (conv_.ver.early_used + conv_.ver.early_dropped > 0)
        std::fprintf(stderr, "strata-qwen4: early launch: %lld windows so far opened at their step, %lld undone\n",
                     (long long) conv_.ver.early_used, (long long) conv_.ver.early_dropped);
}

/// Gets why the cards of `o`'s layer split may not compute experts in hops, or an empty
/// string: card 0 runs on GPU 0 (a layer split takes no other primary device) and the later cards on --split-device's
/// GPUs, which without the option are GPUs of their own.
std::string get_split_hop_refusal(const Options& o) {
    std::vector<int64_t> stages;
    std::string err;
    if (o.layer_split.empty() || o.split_device.empty() ||
        !strata::serve::parse_i64_list(o.split_device.c_str(), stages, err))
        return {};
    std::vector<int> devices = {0};
    devices.insert(devices.end(), stages.begin(), stages.end());
    return strata::core::get_hop_refusal(devices);
}

/// Gets why strata-qwen4 should keep single-GPU placement instead of adding a default split, or an empty string.
std::string get_default_split_refusal(const Options& o) {
    if (o.expert_profile.empty())
        return "a layer split needs --expert-profile";
    if (o.gpu_only_full || o.gpu_stages)
        return "--gpu-only-full and --gpu-stages need a single-GPU session";
    if (o.peer_device >= 1)
        return "--peer-device reserves another GPU";
    for (size_t r = 0; r < o.expert_cache_remote.size(); ++r)
        if (o.expert_cache_remote[r] > 0 || o.expert_cache_remote_auto[r])
            return "--expert-cache-remote reserves other GPUs";
    if (strata::settings().int_or("primary-device", 0) > 0)
        return "a layer split requires STRATA_PRIMARY_DEVICE=0";
    return {};
}

/// What take_lenders needs to know of a model file: its weights on the GPUs besides the experts, and the experts'.
struct LendableModel {
    uint64_t dense_bytes = 0, expert_bytes = 0;
};

/// Reads the model whose first shard is `path`, or nothing when it is not Qwen4-35B-A3B, for which alone lending was
/// measured, or a lender could not compute its experts' formats (LentWindow::takes_experts).
std::optional<LendableModel> read_lendable_model(const std::string& path) {
    constexpr const strata::core::ModelGeometry& measured = strata::core::Qwen4_35B::g;
    LendableModel model;
    std::vector<std::array<int, 3>> types((size_t) measured.n_layers, {-1, -1, -1});   // per layer: gate, up, down
    try {
        const std::vector<std::string> shards = strata::gguf_split_paths(path);
        const strata::GgufFile first(shards.at(0));
        strata::core::ModelGeometry g;
        if (!strata::read_geometry(first, g).empty() || g.n_layers != measured.n_layers ||
            g.n_expert != measured.n_expert || g.n_embd != measured.n_embd || g.n_ff != measured.n_ff ||
            first.get("prism.hadamard.block_size") != nullptr)
            return std::nullopt;
        for (const std::string& shard : shards) {
            const strata::GgufFile file(shard, &first);
            for (const strata::TensorInfo& t : file.tensors()) {
                int layer = -1;
                if (std::sscanf(t.name.c_str(), "blk.%d.", &layer) == 1 && layer >= (int) g.n_layers)
                    continue;   // (the drafter's)
                static constexpr const char* kExpertNames[] = {"ffn_gate_exps.weight", "ffn_up_exps.weight",
                                                               "ffn_down_exps.weight"};
                const auto part = std::find_if(std::begin(kExpertNames), std::end(kExpertNames),
                                               [&](const char* name) { return t.name.ends_with(name); });
                if (layer >= 0 && part != std::end(kExpertNames)) {
                    types[(size_t) layer][(size_t) (part - kExpertNames)] = (int) t.type;
                    model.expert_bytes += strata::tensor_payload_bytes(t);
                } else if (layer >= 0 || t.name == "output.weight") {   // (the embedding stays in RAM)
                    model.dense_bytes += strata::tensor_payload_bytes(t);
                }
            }
        }
    } catch (const std::exception&) {   // (the load says what is wrong with the files)
        return std::nullopt;
    }
    const bool takes = std::all_of(types.begin(), types.end(), [](const auto& t) {
        return t[0] == t[1] && strata::kernels::native_expert_supported(t[0], t[2], measured.n_embd, measured.n_ff);
    });
    return takes ? std::optional(model) : std::nullopt;
}

/// Chooses between the two ways of using several GPUs that --layer-split auto leaves open.  One GPU then runs every
/// layer and the others lend it experts, which they compute at the same time as it does, where that was measured to be
/// faster (Qwen4-35B-A3B on an RTX 3080 and an RTX 3060: docs/ENGINE_NOTES_RTX_3000.md) and plan_lending allows it.
/// Gets those others, with `o` and `s` changed to that; or none, and the GPUs split the layers.
std::vector<int> take_lenders(Options& o, PagedSettings& s) {
    /// What the engine takes on a GPU that runs layers besides weights, experts and the reserve: an RTX 3080's pool
    /// left 1.5 GiB for the runtime, the verify windows, the drafter and a conversation's fixed state.
    constexpr uint64_t kBuffers = 3ull << 29;
    const bool forced = s.remote_experts == "on";
#if defined(STRATA_USE_HIP)
    if (!forced)   // (nobody has run it on an AMD GPU)
        return {};
#endif
    if (o.layer_split != "auto" || !o.split_device.empty() || o.native_preset.empty() || o.expert_profile.empty() ||
        s.remote_experts == "off" || s.gpu_experts_only || s.batch_groups != 1 || strata::core::device_count() < 2 ||
        !strata::settings().is_on("gpu-expert-plan", true) || strata::settings().int_or("primary-device", 0) > 0)
        return {};
    const std::optional<LendableModel> model = read_lendable_model(o.native_preset);
    if (!model)
        return {};
    std::vector<strata::core::LendingCard> gpus;
    for (int d = 0; d < strata::core::device_count(); ++d) {
        std::string name;
        uint64_t total = 0, free = 0;
        bool is_integrated = false;
        strata::core::read_gpu_memory(d, name, total, free, is_integrated);
        if (is_integrated)
            return {};
        const uint64_t taken = s.get_vram_reserve_bytes() + kBuffers;
        uint64_t room = free - std::min(free, taken);
        if (const int64_t asked = s.get_gpu_mib((size_t) d); asked >= 0)
            room = std::min(room, (uint64_t) asked << 20);
        gpus.push_back({d, strata::core::get_card_speed(d), room});
    }
    const uint64_t ram = strata::serve::get_ram_pool_bytes(s, o.resident_headroom, model->expert_bytes);
    const strata::core::LendingPlan plan =
        strata::core::plan_lending(gpus, model->dense_bytes, model->expert_bytes, ram, forced);
    if (plan.main < 0) {
        std::fprintf(stderr, "%s: the GPUs split the layers, as %s\n", kProgram.c_str(), plan.refusal.c_str());
        return {};
    }
    std::fprintf(stderr, "%s: CUDA%d runs every layer, and %zu other GPU(s) compute experts that they hold for it\n",
                 kProgram.c_str(), plan.main, plan.lenders.size());
    std::vector<int> cards = plan.lenders;   // (the engine's, in their order)
    cards.push_back(plan.main);
    if (s.gpu_mib.size() == gpus.size())   // (it lists every GPU, else those that the engine uses)
        for (size_t d = gpus.size(); d-- > 0;)
            if (std::find(cards.begin(), cards.end(), (int) d) == cards.end())
                s.gpu_mib.erase(s.gpu_mib.begin() + (ptrdiff_t) d);
    s.gpu_mib = strata::core::get_in_card_order(s.gpu_mib, strata::core::get_listed_order(cards, true));
    o.layer_split.clear();
    o.main_device = plan.main;
    s.remote_experts = "on";   // (they do nothing else)
    (void) strata::core::gpu_set_device(plan.main);
    return plan.lenders;
}

/// Pairs a paged card with the Model's cache and session, or those of a layer-split stage, and conv's windows.
PagedCard& add_card(Model& m, Conversation& conv, PagedCards& cards, ModelCards& model_cards, GpuStage* stage) {
    PagedCard& card = strata::serve::add_paged_card(
        cards, stage != nullptr ? stage->dev : m.primary_device, stage != nullptr ? stage->lb : 0,
        stage != nullptr ? stage->le : m.split_at.empty() ? m.g.n_layers : m.split_at[0], kProgram,
        std::ranges::max(get_blob_bytes(m, true)));
    ModelCard& mc = model_cards.emplace_back();
    mc.stage = stage;
    mc.cache = stage != nullptr ? &stage->cache : &m.xcache;
    mc.own = stage != nullptr ? &stage->ss : &m.ss;
    mc.cs = stage != nullptr ? (void*) stage->stream : m.main_cs;
    mc.ver = stage != nullptr ? &stage->ver : &conv.ver;
    mc.sp = stage != nullptr ? &stage->sp : &conv.sp;
    return card;
}

/// Opens `card`'s expert cache (in `mc`) in the pages of its page pool, for at most `max_experts` experts
/// (Model::open_expert_pages, open_stage_pages); with a layer split, for those of the expert profile's first
/// `max_experts` that are of the card's layers, so that the cards hold the experts one GPU would.  The pool's size,
/// chunks and conversation reserve come from plan_card_pool for those experts and --max-context, leaving `s`'s
/// reserve and get_gpu_keep free; cuBLAS's kernels are loaded first (Gemm::load_kernels), so the pool leaves out the
/// VRAM they take.  With the drafter (--mtp), the pool of the card that runs it (has_drafter) also keeps each
/// conversation's drafter K/V, and the drafter's head stays out of it.
bool open_pages(Model& m, PagedCard& card, ModelCard& mc, const PagedSettings& s, int64_t max_experts,
                std::string& err) {
    const strata::core::OnDevice on(card.dev);
    strata::prefill::Gemm::load_kernels();
    const std::vector<strata::core::ExpertKey> ranking = get_card_ranking(m, card.lb, card.le, max_experts);
    const bool drafting = has_drafter(m, mc);
    const std::vector<uint64_t> blobs = get_blob_bytes(m, true);
    // (the trunk's experts choose the page; the drafter's take whole pages)
    const uint64_t page = strata::core::choose_expert_page_bytes(get_blob_bytes(m, false));
    strata::core::StateLayout layout;
    if (!ConversationPages::get_layout(m.g, *mc.own, drafting ? &m.mtp.kv_state() : nullptr, layout, err))
        return false;
    const uint64_t keep = s.get_vram_reserve_bytes() + get_gpu_keep(m, mc, false);
    std::vector<uint64_t> dense;   // (priced as PagedQwen::get_layer_sizes prices them)
    if (!m.get_layer_bytes(strata::core::WeightTable(), dense, err))
        return false;
    const uint64_t drafter = drafting && s.drafter ? m.mtp.vram_bytes() + get_head_bind_bytes(m, mc) : 0;
    const uint64_t weights = std::accumulate(dense.begin() + card.lb, dense.begin() + card.le, drafter);
    strata::serve::CardPoolPlan plan = strata::serve::plan_card_pool(card, s, layout, m.o.max_context, page, blobs,
                                                                     ranking, max_experts, keep, weights);
    plan.config.label_expert = strata::serve::get_expert_labels(m.g.n_layers);
    const uint64_t chunk = plan.config.chunk_bytes;
    mc.cache->set_expert_bytes((int64_t) std::ranges::max(blobs));
    strata::core::ChunkMemory memory = strata::serve::get_gpu_chunk_memory(card.dev, chunk, false);
    // with virtual memory the cache's arena is the range's first chunk, so that the pool's other chunks follow it
    uint8_t* arena = memory.contiguous ? memory.alloc(chunk) : nullptr;
    if (memory.contiguous && arena == nullptr) {
        err = strata::serve::get_gpu_pool_error(card, plan, "no room for the page pool's first chunk");
        return false;
    }
    if (!mc.cache->open((int64_t) (chunk / page), (int64_t) blobs.size(), m.g.n_expert, (int64_t) page, err, arena) ||
        !card.experts.open(*mc.cache, std::move(memory), plan.bytes, layout, plan.config, blobs, m.g.n_expert,
                           max_experts, ranking, {false, keep}, err)) {
        err = strata::serve::get_gpu_pool_error(card, plan, err);
        return false;
    }
    strata::serve::say_gpu_pool(kProgram, card, plan);
    return true;
}

/// Makes GPU `device` the engine's next card, which runs no layers and lends experts: `lent` computes those that the
/// card's pool, opened here, will hold.
bool open_lender(Model& m, PagedCards& cards, LentWindow& lent, int device, const PagedSettings& s, std::string& err) {
    const std::vector<uint64_t> blobs = get_blob_bytes(m, true);
    PagedCard& card = strata::serve::add_paged_card(cards, device, 0, 0, kProgram, std::ranges::max(blobs));
    if (!LentWindow::takes_experts()) {
        err = "a GPU cannot lend this model's experts; use --remote-experts off";
        return false;
    }
    if (!lent.init(device, strata::kernels::kVerifyMaxT, (int) m.g.n_expert_used, err))
        return false;
    const strata::core::OnDevice on(device);
    std::vector<strata::core::ExpertKey> ranking;
    for (const auto& [layer, expert] : m.profile)
        ranking.push_back({layer, expert});
    const uint64_t keep = s.get_vram_reserve_bytes();
    const strata::core::StateLayout layout = strata::models::EmptyPart::get_layout();
    strata::serve::CardPoolPlan plan = strata::serve::plan_card_pool(
        card, s, layout, m.o.max_context, strata::core::choose_expert_page_bytes(get_blob_bytes(m, false)), blobs,
        ranking, (int64_t) ranking.size(), keep, 0);
    if (plan.bytes < strata::serve::kChunkBytes) {   // (--gpu-mib below the pool's least step)
        plan.bytes = std::min(plan.room, strata::serve::kChunkBytes);
        plan.config.chunk_bytes = strata::serve::get_chunk_bytes(plan.bytes, plan.config.page_bytes);
    }
    plan.config.label_expert = strata::serve::get_expert_labels(m.g.n_layers);
    if (!card.experts.open(strata::serve::get_gpu_chunk_memory(device, plan.config.chunk_bytes), plan.bytes, layout,
                           plan.config, blobs, m.g.n_expert, 0, {}, {false, keep}, err)) {
        err = strata::serve::get_gpu_pool_error(card, plan, err);
        return false;
    }
    strata::serve::say_gpu_pool(kProgram, card, plan);
    return true;
}

/// Opens `files` over the files `m`'s load read its experts from, then its drafter's (--mtp: experts.bin, as layer
/// n_layers), and closes the load's source of them (m.src) with its file mappings, so that from here on every expert
/// read goes through `files`.
bool open_files(Model& m, strata::core::ExpertFiles& files, std::string& err) {
    std::vector<std::string> paths;
    std::vector<strata::core::ExpertFileLayout> layers;
    if (!m.src.get_file_layout(paths, layers)) {
        err = "the experts' files are not open";
        return false;
    }
    if (!m.o.mtp.empty()) {
        strata::core::ExpertFileLayout& drafter = layers.emplace_back();
        drafter.n_exp = (int) m.g.n_expert;
        drafter.file[0] = (int) paths.size();
        drafter.stride[0] = drafter.bytes[0] = drafter.blob = get_drafter_blob_bytes(m);
        paths.push_back(m.o.mtp + "/experts.bin");
    }
    const bool opened = files.open(paths, std::move(layers), err, m.src.model_inputs());
    m.src.close();
    return opened;
}

/// Opens the RAM's page pool `ram` beside the cards' (open_ram_pool), which sets each card's copy_back_gain; it takes
/// the profile's experts once the engine serves.  Its conversation layout has the whole model's regions, so that a paused conversation is one
/// conversation in it wherever the layer cut is (PagedQwen::get_ram_span).
bool open_ram(Model& m, PagedCards& cards, const ModelCards& model_cards, const PagedSettings& s,
              strata::core::ExpertFiles& files, strata::core::RamExperts& ram, std::string& err) {
    std::vector<strata::core::ExpertKey> profile;
    for (const auto& [l, e] : m.profile_all.empty() ? m.profile : m.profile_all)
        profile.push_back({l, e});
    strata::core::StateLayout layout;
    const int ring = strata::kernels::kVerifyMaxT * (int) m.K;   // the experts of one layer of a step
    uint64_t prompt = 0;   // every card's prompt path's host buffers
    std::vector<const uint8_t*> slots;   // each card's first expert slot, where its copy back to RAM is timed
    for (size_t s = 0; s < cards.size() - model_cards.size(); ++s)
        slots.push_back(cards[s].experts.pool().page_address(0));
    for (size_t k = 0; k < model_cards.size(); ++k) {
        prompt += get_prompt_bytes(m, model_cards[k], m.o.prefill_chunk, k + 1 < model_cards.size()).host;
        slots.push_back(model_cards[k].cache->device_slot(0));
    }
    return get_card_layout(m, cards.back(), model_cards.back(), 0, m.g.n_layers, layout, err) &&
           strata::serve::open_ram_pool(kProgram, s, files, m.o.resident_headroom, ring, layout, cards,
                                        get_blob_bytes(m, false), m.g.n_expert, profile, slots, prompt, ram, err);
}

/// Gets why strata-qwen4 cannot run the loaded model `m` (empty: it can).
std::string get_unsupported_reason(const Model& m) {
    if (m.o.native_preset.empty()) return "it needs --model SHARD1 for the dense projections and output head";
    if (m.o.expert_cache <= 0)
        return "the GPU expert cache has no slots; use --expert-cache auto and leave room for it in GPU memory";
    if (m.thits.d_res == nullptr)
        return "it needs the device residency table (enable the expert pool and graph capture)";
    return {};
}

/// Sets up each card's prompt path and verify windows over its own session, each handing its rows to the next card's
/// (through hand-offs in page-locked RAM, so that cards without peer access work), and the CPU expert pool's work in
/// the windows going to the card that runs each layer (`split`, which must outlive them).  The Model's stages run in
/// the order of their layers, as the old engine's layer split runs them.
bool init_card_paths(Model& m, Conversation& conv, PagedCards& cards, ModelCards& model_cards, Lenders& lent,
                     SplitDrive& split, int handoff_rows, std::string& err) {
    const Options& o = m.o;
    const size_t n = model_cards.size();
    std::vector<float*> hand(n - 1, nullptr);
    if (!alloc_split_handoffs(m.g, handoff_rows, hand)) {
        err = "the layer split's hand-offs do not fit";
        return false;
    }
    for (size_t k = n; k-- > 0;) {   // a card's prompt path is set up after the next card's, which it hands to
        const PagedCard& card = cards[lent.size() + k];
        ModelCard& mc = model_cards[k];
        mc.hand_in = k == 0 ? nullptr : hand[k - 1];
        mc.hand_out = k + 1 == n ? nullptr : hand[k];
        set_stage(cards, model_cards, k);
        mc.sp->set_host_link(card.link.to_gbps);
        if (k > 0 && !o.no_pool)
            mc.sp->set_cpu_pool(&*m.cpu_pool);
        // its buffers are lent for each prompt and laid out then (lay_out_prompt); `init` writes none of them, so
        // the pool's first page stands in for them until the first prompt
        mc.sp->set_host_borrowed(true);
        const strata::core::OnDevice on(card.dev);
        uint8_t* stand_in = card.experts.pool().page_address(0);
        const uint64_t bytes = get_prompt_bytes(m, mc, o.prefill_chunk, k + 1 < n).device;
        const bool ok = k == 0 ? conv.init_prompt(m, m.ss, stand_in, bytes, err)
                               : mc.sp->init(mc.stage->wt, m.g, *mc.own, m.srcp, mc.cache, m.host_res.data(),
                                             o.prefill_chunk, mc.cs, err, stand_in, bytes);
        if (!ok) {
            err = card.id + "'s prompt path: " + err;
            return false;
        }
        if (k == 0)
            break;
        const GpuStage& st = *mc.stage;
        if (!mc.ver->init(st.wt, m.g, *mc.own, m.get_verify_hits(st), st.head.loaded() ? &st.head : nullptr, o.spec,
                          err)) {
            err = card.id + "'s windows: " + err;
            return false;
        }
        mc.ver->set_split(o.spec_split);
        mc.ver->set_pcie_mode(get_pcie_mode_code(o));
    }
    std::vector<LentWindow*> lenders;
    for (LentWindow& lender : lent)
        lenders.push_back(&lender);
    conv.ver.set_lenders(std::move(lenders));
    if (!conv.init_decode(m, m.ss, o.spec, err))
        return false;
    if (n == 1) {
        start_lane(m, model_cards, nullptr);
        return true;
    }
    split.base = &m.drive;
    split.n = (int) n;
    for (size_t k = 0; k < n; ++k) {
        const ModelCard& mc = model_cards[k];
        mc.ver->set_handoff_rows(handoff_rows);
        split.end[k] = cards[k].le;
        split.plan[k] = mc.ver->plan_sink();
        split.cache_base[k] = mc.stage != nullptr ? mc.cache->device_slot(0) : m.drive.d.cache_base;
        split.cache_slot_off[k] = mc.stage != nullptr ? mc.cache->slot_offsets() : m.drive.d.cache_slot_off;
        split.pcie_num[k] = get_pcie_num(mc.stage != nullptr ? mc.stage->pcie_frac : o.pcie_frac);
        if (k + 1 < n)
            mc.ver->set_next(model_cards[k + 1].ver, &split);
    }
    conv.set_split_drive(&split);
    start_lane(m, model_cards, &split);
    return true;
}

/// Starts the CPU-expert lane that answers every card's verify windows (`split`: the layer split's pool entry, which
/// the pipelined windows use; null: one card, using the model's pool).
void start_lane(Model& m, const ModelCards& model_cards, SplitDrive* split) {
    m.lane = std::make_unique<strata::models::CpuExpertLane>();
    std::vector<strata::core::Verifier*> vers;
    for (size_t k = 0; k < model_cards.size(); ++k) {
        strata::core::Verifier* ver = model_cards[k].ver;
        ver->set_lane(m.lane.get());
        if (split != nullptr)
            ver->set_pool(&drive_pool_split, split);
        else
            ver->set_pool(&drive_pool_multi, &m.drive);
        ver->set_gpu_plan(is_gpu_plan_chosen(split, k, ver->device()));
        vers.push_back(ver);
    }
    // The host spins through decode and copies experts between windows, so prefer its SMT sibling, else let the
    // lane share the other CPUs with the workers. Use the pool's saved layout: Linux threads inherit affinity,
    // and querying it here would see only the host's CPU. With just one allowed CPU, sharing it is unavoidable.
    const int host = m.cpu_pool->host_core();
    const std::vector<strata::kernels::cpu::LogicalCpuInfo>& layout = m.cpu_pool->cpu_layout();
    const auto at_host = std::find_if(layout.begin(), layout.end(), [&](const auto& c) { return c.cpu == host; });
    const auto sibling = std::find_if(layout.begin(), layout.end(), [&](const auto& c) {
        return at_host != layout.end() && at_host->core >= 0 && c.core == at_host->core && c.cpu != host;
    });
    std::vector<int> cpus;
    for (const strata::kernels::cpu::LogicalCpuInfo& c : layout)
        if (sibling != layout.end() ? c.cpu == sibling->cpu : c.cpu != host)
            cpus.push_back(c.cpu);
    m.lane->start([vers](const strata::models::LaneRequest& r, strata::models::LaneAnswer& a) {
        vers[(size_t) r.box]->serve_request(r, a);
    }, cpus, vers[0]->device());
}

bool is_gpu_plan_chosen(const SplitDrive* split, size_t k, int dev) {
    if (strata::settings().is_on("gpu-experts-only", false))
        return true;
    if (split != nullptr)
        return split->pcie_num[k] == 0;
    // Off by default on an integrated GPU: Strix Halo (IQ3_S, half the experts in its pool, 4 rounds) decoded 3-15%
    // slower per prompt with its own plan; an RTX 3060 alone decoded 8.8% slower without it.
    int integrated = 0;
    const bool igpu = cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) == cudaSuccess && integrated != 0;
    return strata::settings().is_on("gpu-expert-plan", !igpu);
}

/// Reads a size append_state_u64 wrote at `at` in `bytes` and moves `at` past it.
uint64_t read_size(const std::vector<uint8_t>& bytes, size_t& at) {
    uint64_t n = 0;
    if (at > bytes.size() || bytes.size() - at < sizeof n)
        return UINT64_MAX;
    std::memcpy(&n, bytes.data() + at, sizeof n);
    at += sizeof n;
    return n;
}

bool PagedQwen::wait_state(std::string& err) {
    if (m_.mtp.stream()) {
        const strata::core::OnDevice on(m_.mtp.device());
        if (!strata::core::gpu_stream_synchronize(m_.mtp.stream())) {
            err = "the drafter's state writes did not complete";
            return false;
        }
    }
    // Discarding an early window overwrites scratch and PLE state that the drafter may still be reading.
    for (ModelCard& card : cards_)
        if (!card.ver->drop_early(err))
            return false;
    return CardPipelineModel::wait_state(err);
}


bool should_inline_resident_shared(const Model& m) {
#if defined(STRATA_USE_HIP)
    if (m.multi_gpu || !m.native_pack || m.o.native_shards.empty())
        return false;
    cudaDeviceProp device{};
    if (cudaGetDeviceProperties(&device, 0) != cudaSuccess ||
        !strata::kernels::gfx_arch_is_gfx1151(device.gcnArchName))
        return false;
    try {
        const strata::GgufFile file(m.o.native_shards.front());
        const strata::MetaValue* type = file.get("general.file_type");
        return type && type->is_num() && type->u == 26;   // GGUF's IQ3_S tier includes mixed expert formats.
    } catch (const std::exception&) {
        return false;
    }
#else
    (void) m;
    return false;
#endif
}

}  // namespace
}  // namespace strata::qwen38
