// src/common/serve/paged_engine_internal.hpp - internal class and helpers shared across paged_engine*.cpp.
#pragma once

#include "strata/common/serve/paged_engine.hpp"
#include "strata/base/platform/job_thread.hpp"
#include "strata/base/settings.hpp"

#include "strata/base/gpu/memory_info.hpp"
#include "strata/base/gpu/on_device.hpp"
#include "strata/base/gpu/runtime.hpp"
#include "strata/base/gpu/traffic.hpp"
#include "strata/common/experts/card_rules.hpp"
#include "strata/common/kernels/routing_stats.hpp"
#include "strata/common/experts/expert_swaps.hpp"
#include "strata/common/experts/ram_tier.hpp"
#include "strata/common/kernels/window_limits.hpp"
#include "strata/common/serve/decode_selection.hpp"
#include "strata/common/serve/conversation_residency.hpp"
#include "strata/common/serve/gpu_fatal.hpp"
#include "strata/common/serve/memory_report.hpp"
#include "strata/common/serve/protocol.hpp"
#include "strata/common/serve/split_stages.hpp"
#include "strata/common/serve/token_budget.hpp"
#include "strata/common/settings_list.hpp"
#include "strata/common/state/pause_file.hpp"
#include "strata/common/state/progress.hpp"
#include "strata/common/state/restore_points.hpp"
#include "strata/common/state/state_bytes.hpp"
#include "strata/common/state/resume_point.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace strata::serve::detail {


using Clock = std::chrono::steady_clock;

/// The free bytes beyond the pages kept for --tokens-min above which a card's pool makes the adaptive tier run a round
/// every decode step instead of every --adapt-every steps: experts the conversations use then come in sooner.
constexpr uint64_t kEveryStepFreeBytes = 1ull << 30;
/// The decode steps from one time that the adaptive tier tells the pools which experts the last step used to the next.
/// The pools need it only to choose what a growing conversation evicts, and it takes 1.1 ms (620 experts of Mistral 5
/// Nano, Ryzen 9 5900XT) to 4 ms (1,390 of Qwen4-35B-A3B).
constexpr int64_t kNoteUsesEvery = 16;
/// The RAM (and Windows commit room) that the RAM's pool leaves free when it grows, for the engine's later
/// allocations and for other programs.  A guess, not a measurement: a start that left 0.8 GiB of the commit limit
/// served, and one that left 0.1 GiB failed on its next allocation.
constexpr uint64_t kRamReserveBytes = 1ull << 30;
/// Under --drafter auto, the share of the model's weights (PagedEngine::get_gpu_weight_share) above which the GPUs'
/// memory settings are big enough for the drafter.  A first guess, not a measurement.
constexpr double kAutoDrafterMinGpuShare = 0.2;
/// Under --drafter auto, the tokens the conversations write while the drafter is wanted in the other state before
/// steer_drafter switches it, so that a conversation starting or ending for a moment does not switch it back and forth.
constexpr int64_t kAutoDrafterDebounceTokens = 50;
/// The tokens steer_drafter waits instead after the drafter could not be switched.
constexpr int64_t kAutoDrafterRetryTokens = 2000;

/// Gets the milliseconds from `t0` to now.
inline double get_ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

/// Attributes synchronous caller time without adding clocks when profiling is disabled.
template <class F>
auto time_step_if(bool enabled, double& elapsed, F&& operation) -> decltype(operation()) {
    if (!enabled)
        return operation();
    const Clock::time_point start = Clock::now();
    auto result = operation();
    elapsed += get_ms_since(start);
    return result;
}

/// Why a prompt's read ended early without a failure: its request was cancelled (or the engine ends), or a `set`
/// waits for the model.
constexpr const char* kCancelled = "cancelled";
constexpr const char* kSettingsWait = "settings pending";

/// The settings a `set` changes: names and values, in order.
using SettingValues = std::vector<std::pair<std::string, std::string>>;

/// A prompt's pictures in prompt order: where each starts and a hash of its content (PagedModel::prepare_images).
using ImageKeys = std::vector<strata::core::ConversationImageKey>;

/// A place for a conversation on the GPUs: its state on each card and the tokens in it.  Its state on each card is the
/// model's part of the same index there (PagedModel::make_parts).
struct Held {
    explicit Held(strata::serve::TokenBudget& budget) : gpu_tokens(budget) {}
    strata::serve::TokenBudget::Reservation gpu_tokens; ///< Logical tokens claimed in the shared GPU allowance.
    ImageKeys images;                   ///< the pictures in live
    int session = 0;                    ///< its index: its session in the model; its id in each card's pool - 1
    std::optional<strata::spec::DraftPolicy> policy; ///< Learned window costs of this logical conversation.
    PagedParts parts;                   ///< its state on each card, in the cards' order
    std::vector<int32_t> live;          ///< the tokens its state holds: the prompt, then the fed outputs
    strata::spec::Decoding dec;         ///< its decoding, while `decoding`
    bool decoding = false;
    std::string request_id;            ///< The current RUN identity; cached state survives its completion.
    int64_t prompt_tokens = 0, resumed = 0, prompt_read = 0;
    double prompt_ms = 0;
    int position = -1;                  ///< Scheduler position while active; never part of the wire protocol.
    Clock::time_point t0;               ///< when it started decoding
    /// the request count when it last served a request: the oldest goes first, as an idle one to pause and among
    /// decoding ones of the same priority
    uint64_t used = 0;
    uint64_t last_tokens_at = 0; ///< Unix seconds when prompt or output tokens last reached this conversation.

    /// Gets the name the app has for it.
    std::string get_id() const { return "conversation" + std::to_string(session); }
    /// Gets its place in the order in which conversations give way to others (smallest first): the lowest priority,
    /// then the least recently used.
    std::pair<int64_t, uint64_t> get_yield_order() const { return {dec.priority, used}; }

    /// Forgets its tokens and gives back its growing pages.
    void forget() {
        live.clear();
        gpu_tokens.shrink_to(0);
        last_tokens_at = 0;
        policy.reset();
        images.clear();
        for (const std::unique_ptr<PagedPart>& p : parts)
            if (p->is_ready())
                p->truncate(0);
    }
    /// Tells whether it has its pages on every card (PagedPart::init).
    bool has_pages() const {
        return std::all_of(parts.begin(), parts.end(),
                           [](const std::unique_ptr<PagedPart>& p) { return p->is_ready(); });
    }
    /// Tells whether any card still holds this conversation's fixed state, including an empty cache.
    bool is_resident() const {
        return std::any_of(parts.begin(), parts.end(), [](const auto& part) { return part->is_ready(); });
    }
    /// Returns the KV pages and live recurrence to their pools, and releases host checkpoints.
    void release() {
        forget();
        for (const auto& part : parts)
            if (part->is_ready())
                part->release();
    }
    /// Gets the bytes of the pool pages it holds on every card.
    uint64_t get_bytes() const {
        uint64_t bytes = 0;
        for (const std::unique_ptr<PagedPart>& p : parts)
            bytes += p->bytes();
        return bytes;
    }
};

/// A conversation paused out of the GPU's pool: its pages in the RAM's pool or in a pause file on the SSD, and what the
/// model kept beside them.
struct Paused {
    std::optional<strata::spec::DraftPolicy> policy; ///< Restored in-process; session files rebuild the cost history.
    uint64_t serial = 0;              ///< its number (parked<serial>) and its id in the RAM's pool
    /// its tokens, the positions short of its end it can go back to (get_rewind_points), the model's state beside the
    /// pages (save_state) and, on the SSD, the layer cut its file has the cards' sections at (get_cut)
    strata::core::PauseHeader head;
    int64_t priority = 0;             ///< its last request's
    uint64_t used = 0;                ///< Held::used
    uint64_t bytes = 0;               ///< its pages' bytes
    std::string file;                 ///< on the SSD: its pause file (get_pause_file); empty: in the RAM's pool
    /// The end of the file's writing, on a thread: why it failed, or empty.  Not valid for a file of an earlier start.
    std::shared_future<std::string> written;

    /// Gets the name the app has for it.
    std::string get_id() const { return "parked" + std::to_string(serial); }
};

/// A file in the pause folder that adopt_pause_files could not take (another model's or other settings', damaged, or
/// unreadable).  It counts toward --ssd-pause-mib, and trim_ssd deletes it before forgetting any paused conversation.
struct UnusablePauseFile {
    std::string path;
    uint64_t bytes = 0;
    std::filesystem::file_time_type written;   ///< when it was last written: the oldest goes first
};

/// Keeps admission metadata without allocating conversation state while capacity is occupied.
struct PendingRequest {
    Command command;
    int64_t priority = 0, prompt_tokens = 0;
};

/// The engine once its model is up: its conversations, the pages they share with the experts, the step that decodes
/// them, and the requests' protocol.
class PagedEngine {
public:
    /// See serve_paged_model.
    PagedEngine(PagedModel& model, PagedCards& cards, strata::core::RamExperts& ram,
                const PagedSettings& settings);
    /// Drains state writes and deletes the paused conversations' files.
    ~PagedEngine();

    /// Opens the shared memory pools and runtime resources; conversations are created on admission.
    bool init();
    /// Answers the server's commands until `quit` or the end of stdin; returns the exit status.
    int serve();

private:
    /// Does the work that goes on between commands: admits a waiting request, then decodes a step or loads experts;
    /// false is a failure that ends the engine.
    bool run_step();
    /// Runs a command between two steps, and answers it; false is a failure that ends the engine.
    bool run_command(Command& command);
    /// Changes the settings a `set` names (memory_report.hpp): the prompt chunk and each live setting of the
    /// list (src/common/settings_list.cpp), such as the pools' sizes (gpu-mib, ram-mib), by its name or an alias,
    /// which it then writes to strata::settings().  Gets why not, having changed nothing, or an empty string.  When a
    /// memory gives less than asked (a failed allocation, or a GPU's pool larger than get_largest_gpu with
    /// `past_dedicated`), the change is made as far as it goes, the report shows the sizes it reached, and `shortfall`
    /// says what was missing.
    std::string change_settings(const SettingValues& values, std::string& shortfall);
    /// Tells whether listed setting `name` is live and applies to this engine's model and cards.
    bool is_live_here(const std::string& name) const;
    /// Gets what listed setting or engine option `name` takes when `text` is not such a value ("" when it is): for a
    /// whole number (an Int setting, or prefill-chunk), one of at least 0 but for expert-skip-hack; change_settings'
    /// check before read_paged_settings, whose reader would take a bad number as no value.
    static std::string get_value_problem(const std::string& name, const std::string& text);
    /// Takes or gives back chunks of `card`'s pool so that it holds `bytes`.  When the conversations' pages do not fit
    /// the smaller pool, conversations are paused until they do: those that do not decode first (those in the chunks
    /// it gives back before the others), then batch slots' decoding ones in those chunks, the lowest priority first,
    /// which end as preempted.  A growth leaves get_gpu_keep free in the GPU's dedicated memory: without `shared_ok`
    /// it stops where that memory ends (dedicated_full_) and gives back chunks until that much is free there; with
    /// it, a DedicatedHold keeps that much there while its chunks go to shared memory.  Gets why not (the memory had
    /// less to give), or an empty string.
    std::string resize_gpu(PagedCard& card, uint64_t bytes, bool shared_ok = false);
    /// Takes or gives back chunks of the RAM's pool so that it (and the staging ring) hold `bytes`: the conversations
    /// paused in the chunks it gives back move to the SSD.  Gets why not, or an empty string.
    std::string resize_ram(uint64_t bytes);
    /// Grows the RAM's pool from the one chunk it opened with (RamExperts::open) towards RamExperts::get_asked_bytes,
    /// as far as get_largest_ram allows, and warns when it gets less.  It comes last in the start because the model's
    /// own memory, even a GPU's on an integrated GPU under Windows, counts against the same commit limit.
    void grow_ram();
    void report_resize(const char* name, const strata::core::PagePoolReport& before,
                       const strata::core::PagePoolReport& after, Clock::time_point t0) const;
    /// Runs the layer split's planner on the cards' pool sizes (their memory settings), for the conversations that
    /// decode and the token minimum; gets the cut it chose (get_cut's form), or today's when the cut was set by hand
    /// (PagedModelFacts::layer_split) or no other can run (the model cannot run a card's layers:
    /// PagedModel::can_run_layers).
    std::vector<int64_t> plan_cut() const;
    /// Moves the layer cut to `cut` between two steps: every conversation is paused into the RAM's pool, each card
    /// takes its new layers (the pool's layout for them, the conversations' state and the model's side of the card)
    /// and drops the experts of the layers it gave up, and the decoding conversations come back.  The adaptive tier
    /// then brings the experts the conversations use into the freed pages.  False (and `err`) when a conversation
    /// did not fit in the RAM's pool, or a pool cannot have the new layout: the cut stays.
    bool move_cut(const std::vector<int64_t>& cut, std::string& err);
    /// Gives each card the layers of `cut` while conversations have no GPU pages.  A card's memory setting pays for
    /// the dense weights of its layers too: a card that gains layers first gives their weights' bytes from its pool
    /// (whole chunks, at least as many), one that loses layers then takes as many back into it (at most as many).
    /// `pools`, when given, are the sizes each pool ends at instead (move_cut's rollback).
    bool set_layers(const std::vector<int64_t>& cut, std::string& err, const std::vector<uint64_t>& pools = {});
    /// Gives each card's pool the experts it is to hold (ExpertPages::set_ranking): its layers' share of the profile's
    /// first --expert-cache (PagedModel::get_card_ranking), or with `lend`, while the cards lend pages (holder_),
    /// those that place_experts puts on it, which may be of another card's layers that their card has no room for,
    /// where a hop beats the CPU (is_hop_wanted).  The experts it no longer holds leave now; the start-up fill brings
    /// in the others while it runs.
    void place_card_experts(bool lend);
    /// Chooses the card for each expert of `ranking` that fits (place_experts) and sets holder_ to it; with `lend` off
    /// or while the cards lend nothing, an empty choice: each card's layers' experts are its own.
    strata::core::ExpertPlacement spread_experts(const std::vector<strata::core::ExpertKey>& ranking, bool lend);
    /// Places the sorted `experts` on the GPUs, lending those that their own card has no room for, then `ram` in RAM,
    /// as many as fit. RAM first makes room for experts no GPU holds. Lent experts count as held on a GPU. Each pool
    /// keeps only its list until null restores its usual ranking (pinned_, ram_placed_). Returns false (and `err`) when
    /// an expert failed to load.
    bool pin_experts(const std::vector<strata::core::ExpertKey>* experts,
                     const std::vector<strata::core::ExpertKey>* ram, std::string& err);
    /// Fills the pools with the experts pin_experts gave them, until none can take more, and publishes where they are;
    /// false (and `err`) when an expert failed to load.
    bool fill_placed(std::string& err);
    /// Tells whether a GPU holds `k` for all that the model does, so that the RAM's pool need not.
    bool is_ram_copy_spare(strata::core::ExpertKey k) {
        return facts_.lends_for_prompts ? is_on_gpus(k)
                                        : model_.get_residency()[(size_t) (k.layer * facts_.n_expert + k.expert)] >= 0;
    }
    /// Tells whether a GPU's pool holds `k` now.
    bool is_on_gpus(strata::core::ExpertKey k) {
        return find_holder((size_t) (k.layer * facts_.n_expert + k.expert), model_.get_residency()) != nullptr;
    }
    /// Tells whether a card's pool may hold the experts of another card's layers, which `holder` then computes in one
    /// hop: always with --remote-experts on; with auto, when one hop over its link costs less than the CPU computing
    /// one expert (PagedModelFacts::cpu_expert_ms).
    bool is_hop_wanted(const PagedCard& holder) const;
    /// Gets the layer cut: the first layer of each card after the first.
    std::vector<int64_t> get_cut() const;
    /// Gets the cut for a pause file, which has a section for each card that runs layers and none for one that only
    /// lends experts: so one GPU, with or without lenders, reads the other's files.
    std::vector<int64_t> get_saved_cut() const;
    /// Applies the shared GPU allowance, per-conversation ceiling and pools' token minimum, pausing GPU state that
    /// exceeds them. The RAM pause allowance also follows `max`. Gets why it could not apply, or an empty string.
    std::string set_token_limits(int64_t min, int64_t max, int64_t context);
    /// Loads (`on`) or gives back the drafter's weights, and keeps settings_.drafter to whether they are loaded; false
    /// (and `err`) when loading failed.
    bool switch_drafter(bool on, std::string& err);
    /// Under --drafter auto, counts the `tokens` the last decode step wrote and switches the drafter once
    /// is_drafter_wanted has disagreed with whether it is loaded for kAutoDrafterDebounceTokens of them; with
    /// `tokens` -1 (before the first request), switches it at once.  False when the model's state failed.
    bool steer_drafter(int64_t tokens);
    /// Tells whether --drafter auto wants the drafter loaded: a row of each step is left for guesses beside the
    /// conversations decoding (one while none does), and get_gpu_weight_share exceeds kAutoDrafterMinGpuShare.
    bool is_drafter_wanted() const;
    /// Gets the GPUs' memory settings (pools and dense weights) over get_weight_bytes, both without the drafter's
    /// weights.
    double get_gpu_weight_share() const;
    /// Gets the bytes of the model's weights in its layers: the dense weights and, in `experts`, its routed experts'.
    /// Neither the drafter's weights nor those kept outside the layers (the embedding, DeepSeek's engram rows) count.
    /// The layer-split sizing API includes allocation overhead (and DeepSeek's dense scratch), so this is an estimate.
    uint64_t get_weight_bytes(uint64_t& experts) const;
    /// Gets the least `card`'s pool may hold now: the pages of a conversation token minimum of `tokens_min`, and
    /// those each decoding conversation takes there at the end of its request, in whole chunks.
    uint64_t get_smallest_gpu(const PagedCard& card, int64_t tokens_min) const;
    /// Gets the most `card`'s pool may hold now: what it holds and what its GPU has free beyond what it keeps
    /// (get_gpu_keep with `reserve_mib`; get_gpu_room, `past_dedicated` as there).
    uint64_t get_largest_gpu(const PagedCard& card, int64_t reserve_mib, bool past_dedicated = false) const;
    /// Gets what `card`'s pool leaves free on its GPU: `reserve_mib` (PagedSettings::vram_reserve_mib) and what the
    /// model keeps there (PagedModel::get_gpu_keep).
    uint64_t get_gpu_keep(const PagedCard& card, int64_t reserve_mib) const;
    /// Gets the GPU memory of the dense weights `card` holds that its memory setting counts besides its pool: its
    /// layers' and, while the drafter is on, the drafter's (those a cut move or the drafter switch trades against the
    /// pool).  The model-wide tensors are not counted.
    uint64_t get_card_weight_bytes(const PagedCard& card) const;
    /// Gets the least and the most the RAM's pool and its staging ring may hold now; the most leaves
    /// kRamReserveBytes free.
    uint64_t get_smallest_ram() const;
    uint64_t get_largest_ram() const;
    /// Validates a `generate`, then queues it or admits a queued request at a model boundary.
    bool serve_request(Command& command, bool admit = false);
    /// Admits the highest-priority waiting request when capacity permits; cancellations take precedence.
    bool admit_pending_request();
    /// Allocates state only when admission needs another conversation.
    bool create_conversation(std::string& err);
    /// Emits one terminal record and releases request transport state.
    void finish_request(Held& h, const char* finish);
    void finish_request(const std::string& id, const RequestDone& done);
    /// Runs `record_experts` or `place_experts` between requests, for checks that compare answers by where the experts
    /// run (app/scripts/model-parity.ts; docs/contracts/protocol.md).
    void run_expert_command(const Command& command);
    /// Reads a place_experts list (comma-separated layer:expert or layer:*, possibly empty) into `experts`, sorted and
    /// without repeats; false when it is malformed or names an expert the model lacks.
    bool read_expert_list(const std::string& text, std::vector<strata::core::ExpertKey>& experts) const;
    /// Claims compatible orphaned SSD pauses, the most recently active ranked highest, even beyond --ssd-pause-mib
    /// (trim_ssd waits for the next pause), and says why it leaves each other pause file in `dir` (unreadable,
    /// foreign, or its engine still runs).  Those of an engine that still runs stay untouched; the others go into
    /// unusable_.
    void adopt_pause_files(const std::string& dir);
    /// Moves every conversation in the GPUs' and the RAM's pools to the SSD, the highest ranked first (find_lowest's
    /// order) up to --ssd-pause-mib, and lets go of the files so that ~PagedEngine leaves them for the next start
    /// (PagedSettings::save_on_shutdown).
    void save_conversations_for_restart();
    /// Gets the identity files are bound to into identity_ unless it is there: the model's (PagedModel::
    /// get_session_identity) and the layout of the pages.  False (and `err`) when the model files cannot be read.
    bool find_identity(std::string& err);
    /// Gets where the read of `ids` from `from` stops to keep the restore points its request asked for (`asked`),
    /// by the shared policy (strata/common/state/restore_points.hpp), none in a prompt with pictures (`pictures`),
    /// whose spans the model reads whole; and, when `checkpoints`, the model's own (PagedModelFacts::checkpoints).
    /// `tail` gets the asked tail point when the read stops there (tail_cost_ decides whether it may), else -1.
    std::vector<strata::core::MarkAt> plan_restore_points(const strata::serve::RestorePointRequest& asked,
                                                          const std::vector<int64_t>& ids, int64_t from,
                                                          bool pictures, bool checkpoints, int64_t& tail);
    /// Reads `ids[from, to)` into `h` (the request began at `t0`), keeping a restore point at each of `cuts`
    /// (plan_restore_points, whose `tail` the read's times measure for tail_cost_); `read_to` gets the tokens `h`
    /// holds then.  Conversations that decode meanwhile take steps where the model yields between the prompt's turns
    /// (PagedSettings::decode_share_percent and prompt_turn_ms).  False with `err` "cancelled" after a cancel of
    /// its request (keeping the chunks read), else on a failure that ends the engine (`fatal`: a decode step failed, or
    /// an expert fill failed, reported on stderr).
    bool read_prompt(Held& h, const std::vector<int64_t>& ids, int64_t from, int64_t to,
                     const std::vector<strata::core::MarkAt>& cuts, int64_t tail, Clock::time_point t0,
                     int64_t& read_to, bool& fatal, std::string& err);
    /// Makes `h` hold its tokens up to its latest restore point at or before `pos` (PagedModel::rewind), or none
    /// when it has no such point or cannot go back; gets how many it holds.
    int64_t go_back(Held& h, int64_t pos);
    /// Runs one step of the selected conversations and prints what it emitted; false (ERR printed) ends the engine.
    bool decode_step();
    /// Gets the unfinished requests selected by priority and request order for the next decode step.
    std::vector<Held*> get_decoding_conversations() const;
    /// Counts the next token of each selected request beyond the prefixes already claimed.
    uint64_t get_decode_growth(const std::vector<Held*>& selected) const;
    /// Keeps a prompt read from preempting higher-ranked decoders just to interleave another step.
    bool can_decode_while_reading() const;
    /// Checks admission against immediately reclaimable idle or lower-priority GPU state.
    bool can_admit_conversation(int64_t tokens, int64_t priority) const;
    /// Gets how many conversations own fixed state on any GPU; a layer split counts once.
    int get_resident_conversations() const;
    /// Tests activity age only for GPU caches outside prompt processing and decoding.
    bool is_stale(const Held& h) const;
    /// Finds idle GPU state eligible for age-based reclamation, preserving `keep`.
    Held* find_stale(const Held* keep = nullptr) const;
    /// Reclaims old idle state before an allocation would displace experts from this card.
    bool reclaim_stale_gpu_state(PagedCard& card, uint64_t free_bytes, const Held* keep, std::string& err);
    /// Checks the live decode and cache counts against the engine's capacity.
    std::string get_conversation_count_error(const PagedSettings& settings) const;
    /// Pauses idle caches, then eligible running requests, until the GPU holds at most `maximum` conversations.
    bool trim_gpu_conversations(int maximum, const Held* keep = nullptr,
                                std::optional<int64_t> priority = std::nullopt);
    /// Reports failures while draining state before commands or completed requests expose it.
    bool wait_model_state();
    /// Puts the conversation that holds the longest start of `ids` (an idle one on the GPU, or a paused one, which
    /// comes back) in place `target` of `at_`, pausing the one there unless that is it.  A conversation whose tokens
    /// `ids` or pictures `images` leave before their end comes back at the latest point it can go back to
    /// (get_resume_tokens), and stays paused whole as well, as strata-dsv41's slots keep it.  Gets how many of `ids` it
    /// holds.
    /// Without `reuse`, the conversation in place `target` starts over (a forced request reads its whole prompt).
    int64_t take_conversation(size_t target, const std::vector<int64_t>& ids, const ImageKeys& images,
                              int64_t priority, bool reuse = true);
    /// Lends the model's prompt path its buffers for reading `tokens` prompt tokens: from the top of each card's pool
    /// and of the RAM's (PagePool::lend), for the largest chunk up to the model's ceiling that they can lend now.  The
    /// prompt's conversation holds its pages already (make_room), so the lend leaves no free pages for it.  True when
    /// lent or when the read borrows nothing; false (and `err`) when not even the smallest chunk's buffers can be lent,
    /// or the model failed.  give_back_prompt_buffers gives them back.
    bool lend_prompt_buffers(int64_t tokens, std::string& err);
    /// Lends the buffers `need` (per card) and `host` (all cards' together, from RAM) for chunks of `chunk` tokens,
    /// and lays the prompt path out in them.  False with `err` empty when a pool could not lend them (all given back),
    /// with `err` when the model failed.
    bool try_lend_prompt(int64_t chunk, const std::vector<PromptBuffers>& need, uint64_t host, std::string& err);
    /// Gives back the buffers lend_prompt_buffers lent, once the prompt path no longer reads them.
    void give_back_prompt_buffers();
    /// Gives back a prompt's buffers when it goes out of scope (serve_request's read ends).
    struct PromptLoan {
        PagedEngine& engine;
        ~PromptLoan() { engine.give_back_prompt_buffers(); }
    };
    /// Gives `h` the pages for `tokens` tokens on every card, pausing idle conversations (the lowest priority, then
    /// the least recently used, first) while a pool has no room, and tells the kernels about the experts that left
    /// those pages.
    bool make_room(Held& h, int64_t tokens, std::string& err,
                   std::optional<int64_t> priority = std::nullopt);
    /// Finds the newest request at the lowest priority, optionally below an incoming request.
    Held* find_decoding_victim(const Held* keep = nullptr, std::optional<int64_t> priority = std::nullopt);
    /// Returns a conversation's GPU claims while keeping its state in a lower tier.
    void pause_for_capacity(Held& h);
    /// Pauses `h`'s conversation, or forgets it when that fails (said on stderr).
    void pause_or_forget(Held& h);
    /// Ends the request at a scheduler position so its cached prefix can resume later.
    void end_preempted(size_t position);
    /// Finds idle GPU state to release: empty first, then the lowest priority and oldest use, among those `can_go`
    /// accepts besides `keep` and the one whose prompt is read; null when none.
    Held* find_idle(const Held* keep, const std::function<bool(const Held&)>& can_go = nullptr) const;
    /// Gives `h` its fixed regions in the pools of the cards where it has none.
    bool init_pages(Held& h, std::string& err, std::optional<int64_t> priority = std::nullopt);
    /// Moves `h`'s conversation out of the cards' pools into the RAM's (first moving the RAM's paused conversations
    /// down to the SSD while they would take more than --tokens-max allows), or else into files, one per card; `h`
    /// holds nothing after.  `ram_only`: into the RAM's pool beyond that budget, or not at all (move_cut).  False (and
    /// `err`) when a copy failed or the RAM's pool had no room for it: then `h` keeps its conversation.
    bool pause(Held& h, std::string& err, bool ram_only = false);
    /// Puts paused conversation `p` back in `h`, which holds nothing: the pages of its first `tokens` tokens (a request
    /// that branches off before its end needs no more room than that), then the model's state beside them
    /// (PagedModel::restore_state).  Short of its end, the caller then rewinds it to `tokens`.
    bool resume(const Paused& p, Held& h, int64_t tokens, std::string& err,
                std::optional<int64_t> priority = std::nullopt);
    /// Moves the lowest-priority conversation paused in RAM to the SSD (forgetting it when the copy fails); false when
    /// none is there.
    bool move_down();
    /// Moves paused conversation `p`, in RAM, to the SSD.  False when it is forgotten instead, as the copy failed or it
    /// is larger than --ssd-pause-mib; true also when it is forgotten because those on the SSD rank higher.
    bool move_to_ssd(std::vector<Paused>::iterator p);
    /// Tells whether --ssd-pause-mib has room for `p` once trim_ssd has forgotten those that rank lower: a file that
    /// it would delete at once is not worth writing.
    bool has_ssd_room(const Paused& p);
    /// Forgets paused conversation `p` for want of room on the SSD.
    void forget_paused(std::vector<Paused>::iterator p);
    /// Moves the lowest-priority conversations paused in RAM to the SSD while those in RAM take more than the budget.
    void trim_ram();
    /// Deletes the unusable pause files, the oldest first, then forgets the lowest-priority paused conversations, while
    /// the SSD holds more than --ssd-pause-mib of them.
    void trim_ssd();
    /// Forgets the paused conversations whose file could not be written; `wait`: once all are written.
    void forget_unwritten(bool wait);
    std::shared_future<std::string> last_written_;   ///< the newest Paused::written: one file is written at a time
    /// Gives back a paused conversation's pages in RAM, or deletes its files.
    void drop_pages(const Paused& p);
    /// Gets the bytes of the paused conversations in RAM (`in_ram`) or on the SSD.
    uint64_t get_paused_bytes(bool in_ram) const;
    /// Gets the bytes --ssd-pause-mib limits: the paused conversations' files and the unusable pause files.
    uint64_t get_ssd_pause_bytes() const;
    /// Gets the bytes the conversations paused in RAM may take: one conversation of --tokens-max tokens, or none while
    /// an place_experts ram= list holds the RAM's pool (a pause would push its experts out).
    uint64_t get_ram_pause_budget() const;
    /// Gets the pause file of the conversation of Paused::serial `serial`.
    std::string get_pause_file(uint64_t serial) const;
    /// Gets where the pages of the conversation held in place `h` are in each card's pool, for a pause file's sections.
    std::vector<strata::core::PauseSection> get_gpu_sections(const Held& h) const;
    /// Gets where the pages of the conversation paused in the RAM's pool as `serial` are, per card at the layer cut.
    std::vector<strata::core::PauseSection> get_ram_sections(uint64_t serial) const;
    /// Writes the paused conversation at its saved layer cut, with one section per card that runs layers. Its pages are
    /// in the file when it returns; a thread writes the rest (Paused::written) and takes over the model's state.
    /// Returns false with `err` when fingerprinting or writing fails.
    bool start_pause_file(Paused& p, const std::string& path,
                          const std::vector<strata::core::PauseSection>& sections, std::string& err);
    /// Gets the paused conversation that goes first, the lowest priority then the least recently used, among those in
    /// RAM (`in_ram`) or on the SSD; paused_.end() when there is none.
    std::vector<Paused>::iterator find_lowest(bool in_ram);
    /// Runs a round of the old engine's adaptive tier, with its options, every decode step while a card that lacks
    /// some of its layers' experts has more than kEveryStepFreeBytes free in its pool beyond --tokens-min's pages,
    /// else every --adapt-every steps: counts a use, in the GPUs' pools, of the experts there that the steps since
    /// the last round routed to; then the experts routed to most that the pools do not hold come in (at most
    /// --adapt-swaps): into free pages while there are some, else into the pages of the least-routed expert of their
    /// layer when they beat it by --adapt-min-gain routings.  The routing counts then decay by
    /// settings_.popularity_decay per step.  False (ERR printed) when a copy failed.
    /// `beside_guesses`: nothing waits for the round (PagedModelFacts::adapt_every_beside).
    bool adapt_experts(bool beside_guesses);
    /// Tells whether the adaptive tier's round after this step waits for the next one's guesses (adapt_while_guessing).
    bool can_adapt_later() const;
    /// Runs or, with PagedModelFacts::adapts_beside_guessing, starts the round that decode_step left for the next step,
    /// if any: the model calls it (PagedModel::while_guessing).
    void adapt_while_guessing();
    /// Runs the round that decode_step left for the next step if no guess did, or waits for its end; false (and `err`)
    /// when it or an earlier one failed.
    bool finish_adapting(std::string& err);
    /// Runs the round left for the next step.
    void adapt_late(bool beside_guesses);
    /// Gets the swaps a round would make between the experts without a slot in `slots` (per layer * n_expert + expert)
    /// and those with one, by the model's facts: choose_expert_swaps or, at most `most`, choose_swaps_across_layers.
    std::vector<strata::core::ExpertSwap> choose_swaps(
        const std::vector<int32_t>& slots, int most,
        const std::function<bool(int64_t, int32_t)>& held_elsewhere, bool unpaired) const;
    /// Adds the routings the model's usage counts gained since seen_ to PagedModel::routed_since_start; called before
    /// the counts decay and when the engine stops.
    void add_routed_since_seen();
    /// Per card: the pages its pool set aside for experts that are to come in.
    using Claims = std::vector<std::vector<strata::core::ExpertPages::Claim>>;
    /// Has the pools take experts in as `swaps` say (in order, at most `most` of them; ExpertSwap::out -1: into free
    /// pages only): with adapt-overlap it sets pages aside in `claims` for land_claims to fill, else it copies them at
    /// once.  `lender`: the card whose lent experts they are; null: each its layer's card's own.  Gets how many, or -1
    /// (ERR printed) when a copy failed.
    int claim_experts(const std::vector<strata::core::ExpertSwap>& swaps, int most, PagedCard* lender, Claims& claims);
    /// Runs the adaptive tier's round for the experts the cards lend (claim_experts): those of other cards' layers
    /// routed to most that no card holds take the places of the lent ones routed to least.  At most as many a card as
    /// its link copies in the time of a refill, and none while its last round's still copy.
    int claim_lent_experts(Claims& claims);
    /// Adds to leaving_ the experts that the next rounds will likely replace, --adapt-swaps a card with `claims`, so
    /// that RAM has them when they leave.  A step that needs an expert which left just before it would wait for the
    /// copies back (6 ms on average with an RTX 3060 at PCIe 3.0 x4).
    void copy_back_ahead(const Claims& claims);
    /// Tells whether an expert that leaves `card`'s pool is copied to RAM.
    bool is_copied_back(const PagedCard& card) const {
        return !ram_placed_ && strata::core::is_copy_back_worth(
                                   get_copy_back_gain_for(settings_.copy_back, card.copy_back_gain), lending_);
    }
    /// Fills `claims` in one batch for all cards: the experts they replace leave the residency tables at once and are
    /// copied back to RAM together, and the new ones are copied in on their card's own stream while the next steps run,
    /// entering the tables at land_moves.  (A batch for each card would wait for the other's: the copies back take RAM
    /// pages that the copies in read.)  False (ERR printed) when a copy failed.
    bool land_claims(const Claims& claims);
    /// With the setting check-lent-experts: counts the experts that more than one card's pool holds or has pages for,
    /// at each publication.
    void check_lent_experts();
    /// Tells whether a GPU's pool holds an expert or has pages for it, also when no residency table has it yet.
    bool is_claimed(int64_t layer, int32_t expert) const;
    /// Puts the experts whose queued copies (land_claims) have ended into `card`'s residency table: those of every
    /// copy queued so far, waiting for them when `wait`.  False (ERR printed) when the copies failed.
    bool land_moves(PagedCard& card, bool wait);
    /// Copies `n` experts into `card`'s pages (keys[i] to slot slots[i]) from the RAM's pool, or from the SSD through
    /// staging, on `stream`: waits for them unless `stream` is a card's move stream and all of them came from the
    /// RAM's pool, whose pages then wait for the copies before another use (wait_ram_readers).
    bool copy_experts(const PagedCard& card, const strata::core::ExpertKey* keys, const int32_t* slots, size_t n,
                      void* stream, std::string& err);
    /// Waits for the move streams' copies while any may read the RAM's pool (RamExperts::set_before_reuse); called
    /// from any thread that changes the RAM's pool.
    void wait_ram_readers();
    /// Loads a batch of the start-up fill (fill_round), or with `waits` waits until pages open to its experts, which
    /// can take over a second.  While the fill runs, the serve loop calls it between requests, and decode_step after
    /// each step, without waiting.  False on a load or residency upload failure (reported on stderr).
    bool fill_experts(bool waits);
    /// Runs fill batches until no more experts can load immediately.  read_prompt uses it before non-final chunks
    /// to avoid repeated SSD reads, while one-chunk prompts can start immediately.  Ends early when `should_stop`.
    /// False on a load or residency upload failure (reported on stderr).
    bool finish_fill(const std::function<bool()>& should_stop);
    /// Loads a batch of the fill: the experts the GPUs' pools want, in the profile's order, then those the RAM's pool
    /// wants that no GPU took.  Ends the current fill (filling_since_) once no pool can take more of them.  Gets how
    /// many experts came in, or -1 on a load or residency upload failure; `wait_ms` gets 0, or the milliseconds until
    /// pages open to the next expert.
    int fill_round(uint64_t& wait_ms);
    /// Brings the experts the expert skips kept on room_'s claims during the step into free pages of the pools of
    /// their layers' cards, publishes where they are and sets room_ for the next step (update_room); nothing while
    /// room_ is null.  False (ERR printed) when a copy failed.
    bool admit_claims();
    /// Sets room_ from the pools' free pages: per card, the experts of its layers that its pool can take now without
    /// evicting, at most a refill's batch (PagedCard::refill_batch), so that admit_claims takes about a refill's time;
    /// none while place_experts pins the pools (pinned_).
    void update_room();
    /// Tells whether a pool can take more of the start-up fill's experts now (ExpertPages::is_refill_wanted).
    bool is_fill_wanted() const;
    /// Gets about how many experts a fill would load now: those each pool lacks, at most as many as fit in it.
    uint64_t count_fill_experts() const;
    /// Says in the status line how far the start-up fill has got (start_fill_loaded_ of start_fill_experts_), or that
    /// it has finished.
    void say_fill_status();
    /// Uploads the cards' residency tables when experts came or left since the last upload; while the GPUs read
    /// experts from the RAM's pool (is_ram_read) also when experts came, left or moved there (host_at_), and keeps them
    /// in place during the steps (RamExperts::keep_places), bringing in the ones read from the SSD between them
    /// (RamExperts::admit_staged).
    bool publish_residency(std::string& err);
    /// Tells whether the GPUs read experts their pools lack from the RAM's pool in place: in gpu-experts-only mode
    /// every one, else the model's share (PagedModel::reads_ram_experts).
    bool is_ram_read() const { return settings_.gpu_experts_only || model_.reads_ram_experts(); }
    /// Tells whether publish_residency runs before each step and prompt piece: while is_ram_read, or until the GPUs'
    /// tables of RAM addresses are cleared after it.
    bool publishes_each_step() const { return is_ram_read() || !host_at_.empty(); }
    /// Carries targeted cancellations into the scheduler before its next model step.
    void poll_cancellations();
    /// Tells whether any conversation decodes.
    bool is_decoding() const;
    /// Tells whether the drafter is switched on (the model has one and settings_.drafter).
    bool is_model_drafting() const { return settings_.drafter && facts_.has_drafter; }
    /// Gets the most conversations one step of this model can run: one row each.
    int get_most_concurrent() const {
        return facts_.max_concurrent > 0 ? std::min(facts_.max_rows, facts_.max_concurrent) : facts_.max_rows;
    }
    /// Gives the step settings_' step settings, the lookahead 0 while the drafter is off; gives draft_limits_ and the
    /// model the settings that override the model's defaults.
    void apply_settings();
    /// Gets the conversation in place `place` of `at_`.
    Held& get_held(size_t place) const { return *held_[at_[place]]; }
    /// Gets the card that runs layer `layer`; a drafter's layer (from n_layers on) is the last card's.
    PagedCard& get_card_of(int64_t layer) const {
        return layer >= facts_.n_layers ? cards_.back()
             : *std::find_if(cards_.begin(), cards_.end(), [&](const PagedCard& c) { return layer < c.le; });
    }
    /// Tells whether a card other than the one that runs `layer` holds its expert `expert` (PagedCard::lent).
    bool is_lent(int64_t layer, int64_t expert) const {
        const int32_t holder = holder_.empty() || layer >= facts_.n_layers ? -1 : holder_[(size_t) layer];
        return holder >= 0 && cards_[(size_t) holder].lent[(size_t) (layer * facts_.n_expert + expert)] >= 0;
    }
    /// Gets the card whose pool holds expert `i` (layer * n_expert + expert) for decode steps: the one that runs its
    /// layer or holds it lent; null when none does.
    PagedCard* find_holder(size_t i, const std::vector<int32_t>& residency) {
        const int64_t l = (int64_t) i / facts_.n_expert, e = (int64_t) i % facts_.n_expert;
        return residency[i] >= 0 ? &get_card_of(l)
             : is_lent(l, e)                  ? &cards_[(size_t) holder_[(size_t) l]]
                                              : nullptr;
    }
    std::vector<HeldConversation> list_conversations() const;
    /// Gets the tokens of each conversation the engine holds, by its name.
    std::vector<std::pair<std::string, const std::vector<int32_t>*>> get_held_tokens() const;
    /// Describes the memories, the start-up fill (loaded once it has ended), the settings and the conversations.
    strata::serve::MemoryReport describe_memory() const;
    /// Publishes the memory report and the conversations' tokens for answer_from_published: before the model thread
    /// starts a step that can take long, and to answer a query itself.
    void publish_report(const std::string& shortfall = {});
    /// Publishes them again when the last ones are half a second old.
    void publish_report_if_old();
    /// Gets the answer to `memory` or `context` from what was published last; also on the status thread.
    std::optional<Json> answer_from_published(const Command& query) const;
    /// Gets each card's get_card_mib, comma-separated in listed_order_; with `asked`, a card's --gpu-mib instead
    /// where it was given (at the start or by a change): gpu-mib's value.
    std::string get_gpu_mib(bool asked) const;
    /// Gets the MiB of `card`'s pool and the dense weights it holds besides now: its entry of gpu_mib_actual.
    int64_t get_card_mib(const PagedCard& card) const;
    /// Gets the RAM's pool and the ring buffer it holds besides in MiB now: ram_mib_actual.
    int64_t get_ram_mib() const;
    /// Adds the totals since the start to a status line. Runs on the status thread, so it reads only what is safe
    /// beside the steps.
    void add_totals(Json& status) const;
    /// Sends the tokens that the last step wrote for `h`, with their log probabilities if its request asked for them.
    void send_tokens(Held& h);
    /// Gets the step's view of the model: PagedModel's rows over the conversations' state.
    strata::spec::StepModel get_step_model();
    /// Adds one prepared group's rows and conversation windows to decode_step's counters.
    void count_step_rows(const std::vector<strata::spec::StepRow>& rows);
    /// Finds learned costs by token affinity even when the GPU state cannot rewind to that prompt.
    std::optional<strata::spec::DraftPolicy> find_draft_policy(const std::vector<int64_t>& ids,
                                                             const ImageKeys& images) const;
    /// Says `format`'s line on stderr after the program's name.
    void say(const char* format, ...) const;

    PagedModel& model_;
    const PagedModelFacts& facts_;   ///< model_.facts
    PagedCards& cards_;
    /// the cards' indexes in the order of --gpu-mib and the memory report (get_listed_order)
    std::vector<size_t> listed_order_;
    strata::core::RamExperts& ram_;
    PagedSettings settings_;
    strata::serve::Protocol& protocol_ = strata::serve::get_protocol();
    strata::spec::Step step_;
    strata::serve::TokenBudget gpu_token_budget_; ///< Outlives the reservations owned by held_.
    std::vector<std::unique_ptr<Held>> held_;   ///< by session index
    /// Maps scheduler positions to lazily created conversation state.
    std::vector<size_t> at_;
    std::vector<PendingRequest> pending_; ///< Requests waiting for scheduler or GPU capacity.
    std::vector<Paused> paused_;       ///< the conversations paused out of the GPU's pool
    std::vector<UnusablePauseFile> unusable_;   ///< the oldest first
    uint64_t serial_ = 0;              ///< the last paused conversation's Paused::serial
    std::string pause_prefix_;         ///< a paused conversation's file is this, its serial and ".bin"
    /// what pause files are bound to (find_identity): computed at the first pause to the SSD, which reads the
    /// model files
    std::optional<strata::core::SessionFileIdentity> identity_;
    uint64_t requests_ = 0;            ///< the requests served so far (Held::used)
    const Held* reading_ = nullptr;    ///< the conversation whose prompt read_prompt reads, which make_room keeps
    /// What stopping a prompt's read at its tail restore point costs on this PC, over every conversation's reads
    strata::core::TailCost tail_cost_;
    bool has_read_prompt_ = false; ///< Excludes startup work from the paged loop's tail-cost samples.
    /// What publish_report made last, which the status thread answers queries from.
    struct Published {
        std::string report;   ///< JSON
        std::map<std::string, std::vector<int32_t>> tokens;
        Clock::time_point at{};
    } published_;
    mutable std::mutex published_mutex_;
    std::string fatal_error_; ///< Stops serving when the model cannot recover its layer ownership.
    bool residency_changed_ = false;   ///< the model's residency table changed since the devices' were uploaded
    /// While is_ram_read (else empty): per expert of the trunk's layers, where the GPUs read its copy in the RAM's pool
    /// when their pools lack it (RamExperts::device_alias), else null; and the RAM's places it was made from
    std::vector<const uint8_t*> host_at_;
    uint64_t host_places_ = UINT64_MAX;
    /// get_cpu_experts when record_experts started
    int64_t record_cpu_from_ = 0;
    bool prompt_lent_ = false;         ///< the pools lend the prompt path its buffers (lend_prompt_buffers)
    /// While try_lend_prompt's GPU lends run: an expert evicted now leaves for a prompt's buffers (is_copy_back_worth)
    bool lending_ = false;
    /// Per layer, the card whose pool holds the layer's experts that its own card's does not (the model's hop
    /// holders), or -1; empty while the cards lend no pages (one card, or --remote-experts off)
    std::vector<int32_t> holder_;
    int pipeline_peak_ = 0; ///< The most stages occupied together, reported when it increases.
    int64_t steps_ = 0;                ///< the decode steps so far
    /// The tokens written since steer_drafter's last switch while is_drafter_wanted disagreed with
    /// settings_.drafter, and the count at which it switches
    int64_t drafter_disagreed_ = 0, drafter_switch_at_ = kAutoDrafterDebounceTokens;
    bool adapt_due_ = false;           ///< the last step's round waits for the next step (can_adapt_later)
    strata::platform::JobThread adapt_thread_;   ///< runs it with PagedModelFacts::adapts_beside_guessing
    bool adapt_failed_ = false;        ///< such a round failed
    int64_t adapted_at_ = 0;           ///< steps_ at adapt_experts' last round
    int64_t noted_at_ = 0;             ///< steps_ when adapt_experts last told the pools which experts were used
    /// The drafts' confidence cuts and limits a request starts with: the model's, with settings_' percents
    strata::spec::DraftLimits draft_limits_;
    /// The GPUs' part of the start-up fill is over: the RAM's pool has stopped wanting the experts they took, and
    /// fills.
    bool gpus_filled_ = false;
    /// When the engine began to serve with its pools empty, while the start-up fill runs, or when a prompt last gave
    /// back the buffers it borrowed, while the experts their lends evicted come back (`refilling_`); fill_experts
    /// resets it, and says on stderr how long the fill took.
    std::optional<Clock::time_point> filling_since_;
    bool refilling_ = false;
    /// About how many experts the start-up fill loads (count_fill_experts), while the status line reports its progress
    /// (0 once it has finished), and how many it has loaded.
    uint64_t start_fill_experts_ = 0, start_fill_loaded_ = 0;
    /// the model's usage counts when adapt_experts last decayed them, or serve() seeded them: a count above its entry
    /// is a use since then
    std::vector<float> seen_;
    /// The GPUs' pools hold the experts place_experts gave them, and the adaptive tier moves none
    bool pinned_ = false;
    /// The RAM's pool holds the experts place_experts ram= gave it, and the GPUs' evicted experts are not copied back
    /// to it, which would push them out
    bool ram_placed_ = false;
    /// The pools' free room that the expert skips claim (PagedModel::set_expert_room); null unless a setting turned
    /// an expert skip on (apply_settings)
    std::unique_ptr<strata::core::ExpertRoom> room_;
    /// the experts adapt_experts and admit_claims moved into the GPU's pool, since the last report
    int64_t swapped_ = 0;
    double adapt_ms_ = 0;              ///< the time those took, with update_room's
    int64_t copied_back_ = 0;          ///< the experts the GPU's pool evicted that were copied to RAM, since then
    double copy_back_ms_ = 0;          ///< the time the copies back took (all evictions', failed copies too)
    /// Per card, the stream its moves' copies run on with adapt-overlap (land_claims; null until the first)
    std::vector<void*> move_streams_;
    /// Monotonic generation of async move-stream operations touching RAM (keep_copies D2H, copy_experts H2D) and the
    /// highest generation known to have completed on all move streams.
    std::atomic<uint64_t> ram_move_gen_{0};
    std::atomic<uint64_t> ram_move_synced_{0};
    std::mutex wait_ram_mu_;
    /// While claim_experts claims pages with adapt-overlap: the experts leaving the pools then, whose copies back to
    /// RAM land_claims makes as one batch
    std::optional<std::vector<strata::core::RamExperts::Leaving>> leaving_;
    /// Per card: its pool's last growth stopped where the GPU's dedicated memory ended (resize_gpu), for the Memory
    /// panel to offer shared memory.
    std::vector<bool> dedicated_full_;
    /// the model's usage counts before the step that runs now: the experts whose count grows were routed to in the step
    std::vector<float> routed_before_;
    int step_rows_ = 0;                ///< the rows the last step ran
    int step_conversations_ = 0;       ///< Conversations represented in the last step's rows, across all groups.
    /// Host elapsed times within the current decode step; GPU waits are included in their caller's time.
    double draft_ms_ = 0, verify_ms_ = 0, commit_ms_ = 0, pages_ms_ = 0;
    /// Since the last report: the decode steps that routed on the CPU's side (not every expert on the GPU), their
    /// rows, and the experts they routed to, each counted once a step (docs/ENGINE_NOTES.md, rows per step)
    int64_t routed_steps_ = 0, routed_rows_ = 0, routed_experts_ = 0;
    std::vector<int64_t> routed_held_;   ///< per card, those of the experts that its pool held
    /// check_lent_experts': its calls, the experts it found on two cards in all, and the most at once
    int64_t lent_checks_ = 0, held_twice_ = 0, most_held_twice_ = 0;
    const bool checks_lent_experts_ = strata::settings().is_on("check-lent-experts", false);
    /// Totals since the engine started, which the status line reports (add_totals reads them on its thread).
    /// Counters are individually atomic; a sample can straddle a step's updates.
    struct LiveTotals {
        /// Completed decode steps and their rows (tokens, guesses too); conversations count once per step.
        std::atomic<int64_t> steps{0}, rows{0}, conversations{0};
        std::atomic<int64_t> cpu_experts{0};      ///< of get_cpu_experts, the decode steps' part
        /// All guesses the steps verified (drafter and suffix lookup), those accepted, and their row allowance
        /// (Decoding::guess_room).
        std::atomic<int64_t> guesses{0}, kept{0}, guess_room{0};
        /// prompt tokens read, and the time reading them (read_prompt's, less the turns it gives decoding)
        std::atomic<int64_t> prompt_tokens{0}, prompt_us{0};
    } totals_;
};

/// Gets Windows' remaining allocation capacity for get_ram_room, without an automatic reserve.
inline uint64_t get_commit_room() {
    strata::core::detail::HostMemory hm;
    return strata::core::detail::host_available_memory(hm) ? hm.commit : UINT64_MAX;
}

/// Gets `bytes` rounded to the nearest whole number of `pool`'s chunks (a size given in MiB is seldom one).
inline uint64_t round_to_chunks(const strata::core::PagePool& pool, uint64_t bytes) {
    return (bytes + pool.chunk_bytes() / 2) / pool.chunk_bytes() * pool.chunk_bytes();
}


}  // namespace strata::serve::detail
