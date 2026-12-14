// src/common/serve/paged_engine.cpp - the paged engine: conversations in page pools, several decoding at once, over
// any PagedModel (paged_engine.hpp).
#include "strata/common/serve/paged_engine.hpp"
#include "strata/base/settings.hpp"
#include "strata/common/serve/request_output.hpp"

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
#include "strata/common/serve/loop.hpp"
#include "strata/common/serve/step_telemetry.hpp"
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
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

using strata::serve::print_response;

namespace strata::serve {
namespace {

using Clock = std::chrono::steady_clock;

/// The free bytes beyond the pages kept for --tokens-min above which a card's pool makes the adaptive tier run a round
/// every decode step instead of every --adapt-every steps: experts the conversations use then come in sooner.
constexpr uint64_t kEveryStepFreeBytes = 1ull << 30;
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

template <class F>
auto time_step_if(bool enabled, double& elapsed, F&& operation) -> decltype(operation());

/// Gets the milliseconds from `t0` to now.
double get_ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

/// CHANGE_SETTINGS' fields: names and values, in order.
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
    uint64_t serial = 0;              ///< its number (LIST_CONVERSATIONS' parked<serial>) and its id in the RAM's pool
    /// its tokens, the positions short of its end it can go back to (get_rewind_points), the model's state beside the
    /// pages (save_state) and, on the SSD, the layer cut its file has the cards' sections at (get_cut)
    strata::core::PauseHeader head;
    int64_t priority = 0;             ///< its last request's
    uint64_t used = 0;                ///< Held::used
    uint64_t bytes = 0;               ///< its pages' bytes
    std::string file;                 ///< on the SSD: its pause file (get_pause_file); empty: in the RAM's pool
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
    std::string line, id;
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
    /// Answers the server's commands until QUIT or the end of stdin; returns the exit status.
    int serve();

private:
    /// Changes the settings CHANGE_SETTINGS names (memory_report.hpp): the prompt chunk and each live setting of the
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
    /// Places the sorted `experts` on the GPUs, then `ram` in RAM, as many as fit. RAM first makes room for experts
    /// no GPU holds. Lent experts count as held on a GPU. Each pool keeps only its list until null restores its usual
    /// ranking (pinned_, ram_placed_). Returns false (and `err`) when an expert failed to load.
    bool pin_experts(const std::vector<strata::core::ExpertKey>* experts,
                     const std::vector<strata::core::ExpertKey>* ram, std::string& err);
    /// Fills the pools with the experts pin_experts gave them, until none can take more, and publishes where they are;
    /// false (and `err`) when an expert failed to load.
    bool fill_placed(std::string& err);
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
    /// Validates RUN, then queues it or admits a queued request at a model boundary.
    bool serve_request(const std::string& line, bool admit = false);
    /// Admits the highest-priority waiting request when capacity permits; cancellations take precedence.
    bool admit_pending_request();
    /// Allocates state only when admission needs another conversation.
    bool create_conversation(std::string& err);
    /// Emits one terminal record and releases request transport state.
    void finish_request(Held& h, const char* finish);
    /// Runs one `SAVE <path>` or `RESTORE <path>` line (the path runs to the line's end) between requests, and answers
    /// with SAVED or RESTORED, or SERR when it refused or failed with nothing changed.  The server's /slots/0 sends
    /// them; the "session" is the conversation most recently used, on the GPUs or paused.
    void run_session_command(const std::string& line);
    /// Runs one `EXPERT_RECORD start|stop` or `EXPERT_PLACE default|[gpu=<layer:expert,...>] [ram=<...>]` line
    /// between requests, for checks that compare answers by where the experts run (app/scripts/model-parity.ts;
    /// contracts/requests.md).
    void run_expert_command(const std::string& line);
    /// Reads an EXPERT_PLACE list (comma-separated layer:expert or layer:*, possibly empty) into `experts`, sorted and
    /// without repeats; false when it is malformed or names an expert the model lacks.
    bool read_expert_list(const std::string& text, std::vector<strata::core::ExpertKey>& experts) const;
    /// Writes the conversation most recently used (one that does not decode) to the pause file `path`, so that a
    /// RESTORE of it, also by another run of the engine, continues that conversation.  When there is none or the file
    /// could not be written, `path` is as it was.
    void save_session(const std::string& path);
    /// Reads the pause file `path` into the paused conversations, as the most recently used: the next request whose
    /// prompt starts with its tokens continues it, reading only the rest.  When the file was refused or could not be
    /// copied, nothing changed.
    void restore_session(const std::string& path);
    /// Claims compatible orphaned SSD pauses, the most recently active ranked highest, even beyond --ssd-pause-mib
    /// (trim_ssd waits for the next pause), and says why it leaves each other pause file in `dir` (unreadable,
    /// foreign, or its engine still runs).  Those of an engine that still runs stay untouched; the others go into
    /// unusable_.
    void adopt_pause_files(const std::string& dir);
    /// Moves every conversation in the GPUs' and the RAM's pools to the SSD, the highest ranked first (find_lowest's
    /// order) up to --ssd-pause-mib, and lets go of the files so that ~PagedEngine leaves them for the next start
    /// (PagedSettings::save_on_shutdown).
    void save_conversations_for_restart();
    /// Prints a SERR line (SessionError `kind`, `why`) for a refused or failed SAVE or RESTORE `action` of `path`, and
    /// says it on stderr.
    void refuse_session(const char* action, const std::string& path, strata::core::SessionError kind,
                        std::string why) const;
    /// Announces on stdout a step of a SAVE or RESTORE that blocks without output, over `bytes`: `phase` (one word) and
    /// the seconds the server allows it (SWAIT).
    void announce_wait(const char* phase, uint64_t bytes) const;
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
    /// (PagedSettings::decode_share_percent and prompt_turn_ms).  False with `err` "cancelled" after a STOP or a
    /// CANCEL of its request (at the end of a chunk, keeping the chunks read), else on a
    /// failure that ends the engine (`fatal`: a decode step failed, its ERR printed, or an expert fill failed,
    /// reported on stderr).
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
    /// Why a pool would not lend a prompt's buffers: the pool, by name, and what PagePool::lend said.
    struct PromptRefusal {
        std::string pool;           ///< a card's name, or "the RAM" (empty: no pool refused)
        std::string why;
        strata::core::LendRefusal kind = strata::core::LendRefusal::none;
        bool is_ram = false;        ///< the refusing pool is the RAM's, not a card's
        bool empty() const { return pool.empty(); }
        /// Tells whether freeing memory in that pool could answer this refusal.
        bool wants_room() const { return kind == strata::core::LendRefusal::no_room; }
        static PromptRefusal of_card(std::string card, std::string why, strata::core::LendRefusal kind) {
            return {std::move(card), std::move(why), kind};
        }
        static PromptRefusal of_ram(std::string why, strata::core::LendRefusal kind) {
            return {"the RAM", std::move(why), kind, true};
        }
    };
    /// Lends the model's prompt path its buffers for reading `tokens` prompt tokens: from the top of each card's pool
    /// and of the RAM's (PagePool::lend), for the largest chunk up to the model's ceiling that they can lend now.  The
    /// prompt's conversation holds its pages already (make_room), so the lend leaves no free pages for it.  When a
    /// pool refuses for want of room, a conversation that was neither being read nor generating when the prompt
    /// arrived leaves it (make_prompt_room); the chunk gets smaller only once none is left, or at once when the
    /// refusal is one that room would not answer.  `keep` is the prompt's own conversation, which stays.
    /// True when lent or when the read borrows nothing; false (and `err`) when not even the smallest chunk's buffers
    /// can be lent, or the model failed.  give_back_prompt_buffers gives them back.
    bool lend_prompt_buffers(int64_t tokens, const Held* keep, std::string& err);
    /// Lends the buffers `need` (per card) and `host` (all cards' together, from RAM) for chunks of `chunk` tokens,
    /// and lays the prompt path out in them.  False with `err` empty when a pool could not lend them (all given back,
    /// `refusal` saying which pool and why), with `err` when the model failed.
    bool try_lend_prompt(int64_t chunk, const std::vector<PromptBuffers>& need, uint64_t host,
                         PromptRefusal& refusal, std::string& err);
    /// Frees memory in the pool that refused a prompt's buffers for want of room, so that the same chunk can be
    /// tried again: a conversation that is neither being read nor generating is paused out of a card's pool (keeping
    /// `keep`), and a paused conversation moves to the SSD out of the RAM's.  Gets whether a conversation left.
    bool make_prompt_room(const PromptRefusal& refusal, const Held* keep);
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
    /// Moves paused conversation `p`, in RAM, to the SSD (forgetting it when the copy fails); false when the copy
    /// failed.
    bool move_to_ssd(std::vector<Paused>::iterator p);
    /// Moves the lowest-priority conversations paused in RAM to the SSD while those in RAM take more than the budget.
    void trim_ram();
    /// Deletes the unusable pause files, the oldest first, then forgets the lowest-priority paused conversations, while
    /// the SSD holds more than --ssd-pause-mib of them.
    void trim_ssd();
    /// Gives back a paused conversation's pages in RAM, or deletes its files.
    void drop_pages(const Paused& p);
    /// Gets the bytes of the paused conversations in RAM (`in_ram`) or on the SSD.
    uint64_t get_paused_bytes(bool in_ram) const;
    /// Gets the bytes --ssd-pause-mib limits: the paused conversations' files and the unusable pause files.
    uint64_t get_ssd_pause_bytes() const;
    /// Gets the bytes the conversations paused in RAM may take: one conversation of --tokens-max tokens, and never
    /// more than the pool holds below its top chunk, which the prompt path borrows its host buffers from (so the
    /// budget is 0 while the pool is one chunk); or none while an EXPERT_PLACE ram= list holds the RAM's pool (a
    /// pause would push its experts out).
    uint64_t get_ram_pause_budget() const;
    /// Gets the pause file of the conversation of Paused::serial `serial`.
    std::string get_pause_file(uint64_t serial) const;
    /// Gets where the pages of the conversation held in place `h` are in each card's pool, for a pause file's sections.
    std::vector<strata::core::PauseSection> get_gpu_sections(const Held& h) const;
    /// Gets where the pages of the conversation paused in the RAM's pool as `serial` are, per card at the layer cut.
    std::vector<strata::core::PauseSection> get_ram_sections(uint64_t serial) const;
    /// Writes the paused conversation at its saved layer cut, with one section per card.
    /// Returns false with `err` when fingerprinting or writing fails.
    bool save_pause_file(const Paused& p, const std::string& path,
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
    bool adapt_experts();
    /// Adds the routings the model's usage counts gained since seen_ to PagedModel::routed_since_start; called before
    /// the counts decay and when the engine stops.
    void add_routed_since_seen();
    /// Moves experts into the GPUs' pools as `swaps` say (in order, at most `most` of them; ExpertSwap::out -1: into
    /// free pages only).  With adapt-overlap each card's come in one batch: the experts they replace leave the
    /// residency tables at once and are copied back to RAM together, and the new ones are copied in on the card's
    /// own stream while the next steps run, entering the tables at land_moves.  Gets how many came in or were
    /// queued, or -1 (ERR printed, after `what`) when a copy failed.
    int move_experts(const std::vector<strata::core::ExpertSwap>& swaps, int most, const char* what);
    /// Puts the experts whose queued copies (move_experts) have ended into `card`'s residency table: those of every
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
    /// Loads a batch of the start-up fill (fill_round), or waits until pages open to its experts.  The serve loop runs
    /// it between requests, and decode_step after each step, while the fill runs.  False on a load or residency
    /// upload failure (reported on stderr).
    bool fill_experts();
    /// Runs fill batches until no more experts can load immediately.  read_prompt uses it before non-final chunks
    /// to avoid repeated SSD reads, while one-chunk prompts can start immediately.  False on a load or residency
    /// upload failure (reported on stderr).
    bool finish_fill();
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
    /// none while EXPERT_PLACE pins the pools (pinned_).
    void update_room();
    /// Tells whether a pool can take more of the start-up fill's experts now (ExpertPages::is_refill_wanted).
    bool is_fill_wanted() const;
    /// Gets about how many experts a fill would load now: those each pool lacks, at most as many as fit in it.
    uint64_t count_fill_experts() const;
    /// Says on a STATUS line how far the start-up fill has got (start_fill_loaded_ of start_fill_experts_), or that it
    /// has finished.
    void say_fill_status(bool is_progress);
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
    /// Describes the conversations for LIST_CONVERSATIONS and GET_CONTEXT_WINDOWS.
    std::vector<strata::core::HeldConversation> list_conversations() const;
    /// Describes the memories for GET_MEMORY_USE, and the start-up fill (EXPERT_FILL): loaded once it has ended.
    strata::serve::MemoryReport describe_memory() const;
    /// Gets each card's get_card_mib, comma-separated in the cards' order: gpu-mib's value now.
    std::string get_gpu_mib() const;
    /// Gets the MiB of `card`'s pool and the dense weights it holds besides: its entry of gpu-mib now.
    int64_t get_card_mib(const PagedCard& card) const;
    /// Gets the RAM's pool and the ring buffer it holds besides in MiB: ram-mib's value now.
    int64_t get_ram_mib() const;
    /// Writes a STATS line (contracts/requests.md) once a second until `stop` is requested.  Runs on its own thread,
    /// so that a long prompt chunk does not hold the lines up: it reads only what is safe beside the step loop.
    void send_live_stats(std::stop_token stop) const;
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
    strata::core::RamExperts& ram_;
    PagedSettings settings_;
    strata::serve::Input input_;
    strata::spec::Step step_;
    strata::serve::StepTelemetry telemetry_;   ///< the decode steps' BSTAT and PSTAT lines
    strata::serve::TokenBudget gpu_token_budget_; ///< Outlives the reservations owned by held_.
    std::vector<std::unique_ptr<Held>> held_;   ///< by session index
    /// Maps scheduler positions to lazily created conversation state.
    std::vector<size_t> at_;
    std::vector<PendingRequest> pending_; ///< Requests waiting for scheduler or GPU capacity.
    std::vector<Paused> paused_;       ///< the conversations paused out of the GPU's pool
    std::vector<UnusablePauseFile> unusable_;   ///< the oldest first
    uint64_t serial_ = 0;              ///< the last paused conversation's Paused::serial
    std::string pause_prefix_;         ///< a paused conversation's file is this, its serial and ".bin"
    /// what pause files are bound to (find_identity): computed at the first pause to the SSD or SAVE, which reads the
    /// model files
    std::optional<strata::core::SessionFileIdentity> identity_;
    uint64_t requests_ = 0;            ///< the requests served so far (Held::used)
    const Held* reading_ = nullptr;    ///< the conversation whose prompt read_prompt reads, which make_room keeps
    /// What stopping a prompt's read at its tail restore point costs on this PC, over every conversation's reads
    strata::core::TailCost tail_cost_;
    bool has_read_prompt_ = false; ///< Excludes startup work from the paged loop's tail-cost samples.
    strata::serve::Loop* command_loop_ = nullptr; ///< The active serve loop, used at prompt-chunk boundaries.
    std::string fatal_error_; ///< Stops serving when the model cannot recover its layer ownership.
    bool residency_changed_ = false;   ///< the model's residency table changed since the devices' were uploaded
    /// While is_ram_read (else empty): per expert of the trunk's layers, where the GPUs read its copy in the RAM's pool
    /// when their pools lack it (RamExperts::device_alias), else null; and the RAM's places it was made from
    std::vector<const uint8_t*> host_at_;
    uint64_t host_places_ = UINT64_MAX;
    /// get_cpu_experts when EXPERT_RECORD started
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
    int64_t adapted_at_ = 0;           ///< steps_ at adapt_experts' last round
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
    /// About how many experts the start-up fill loads (count_fill_experts), while STATUS lines report its progress
    /// (0 once it has finished), and how many it has loaded.
    uint64_t start_fill_experts_ = 0, start_fill_loaded_ = 0;
    /// the model's usage counts when adapt_experts last decayed them, or serve() seeded them: a count above its entry
    /// is a use since then
    std::vector<float> seen_;
    /// The GPUs' pools hold the experts EXPERT_PLACE gave them, and the adaptive tier moves none
    bool pinned_ = false;
    /// The RAM's pool holds the experts EXPERT_PLACE ram= gave it, and the GPUs' evicted experts are not copied back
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
    /// Per card, the stream its moves' copies run on with adapt-overlap (move_experts; null until the first)
    std::vector<void*> move_streams_;
    /// Monotonic generation of async move-stream operations touching RAM (keep_copies D2H, copy_experts H2D) and the
    /// highest generation known to have completed on all move streams.
    std::atomic<uint64_t> ram_move_gen_{0};
    std::atomic<uint64_t> ram_move_synced_{0};
    std::mutex wait_ram_mu_;
    /// While move_experts claims pages with adapt-overlap: the experts leaving the pools then, whose copy back to RAM
    /// it makes as one batch (its card's index with each)
    std::optional<std::vector<std::pair<strata::core::RamExperts::Leaving, size_t>>> leaving_;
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
    /// Totals since the engine started, which the STATS lines report (send_live_stats reads them from its thread).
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
    /// Sends the STATS lines (send_live_stats) while the engine serves.  Last, so that it stops before the members it
    /// reads are destroyed.
    std::jthread live_stats_;
};

/// Gets the layers [lb, le) card `k` runs at layer cut `cut` (PagedEngine::get_cut's form) of a model of `n_layers`.
std::pair<int64_t, int64_t> get_card_layers(const std::vector<int64_t>& cut, size_t k, int64_t n_layers) {
    return {k == 0 ? 0 : cut[k - 1], k < cut.size() ? cut[k] : n_layers};
}

/// Tells whether `cut` is a layer cut (PagedEngine::get_cut's form) of a model of `n_layers`: first layers that rise,
/// each of a card after the first.
bool is_layer_cut(const std::vector<int64_t>& cut, int64_t n_layers) {
    int64_t before = 0;
    for (const int64_t first : cut) {
        if (first <= before || first >= n_layers)
            return false;
        before = first;
    }
    return true;
}

/// Gets Windows' remaining allocation capacity for get_ram_room, without an automatic reserve.
uint64_t get_commit_room() {
    strata::core::detail::HostMemory hm;
    return strata::core::detail::host_available_memory(hm) ? hm.commit : UINT64_MAX;
}

/// Gets `bytes` rounded to the nearest whole number of `pool`'s chunks (a size given in MiB is seldom one).
uint64_t round_to_chunks(const strata::core::PagePool& pool, uint64_t bytes) {
    return (bytes + pool.chunk_bytes() / 2) / pool.chunk_bytes() * pool.chunk_bytes();
}

}  // namespace

int serve_paged_model(PagedModel& model, PagedCards& cards, strata::core::RamExperts& ram,
                      const PagedSettings& settings) {
    PagedEngine engine(model, cards, ram, settings);
    return engine.init() ? engine.serve() : 1;
}

std::string get_step_settings_problem(const strata::spec::StepSettings& s, int max_rows) {
    if (s.rows < 1 || s.rows > max_rows)
        return "--rows must be 1 to " + std::to_string(max_rows);
    if (s.concurrent > s.rows)
        return "the conversations at once (" + std::to_string(s.concurrent) + ") must not exceed the rows (" +
               std::to_string(s.rows) + ")";
    if (s.lookahead < 0)
        return "--lookahead must be 0 or more";
    return {};
}

uint64_t get_gpu_room(int dev, uint64_t keep, bool past_dedicated) {
    const strata::core::OnDevice on(dev);
    const std::optional<uint64_t> dedicated = past_dedicated ? std::nullopt : get_dedicated_room(dev);
    const uint64_t free_b = dedicated ? *dedicated : strata::core::device_free_bytes();
    return free_b > keep ? free_b - keep : 0;
}

uint64_t get_ram_room(uint64_t headroom) {
    strata::core::detail::HostMemory hm;
    if (!strata::core::detail::host_available_memory(hm))
        return 0;
    return std::min(hm.available > headroom ? hm.available - headroom : 0, get_commit_room());
}

namespace {

PagedEngine::PagedEngine(PagedModel& model, PagedCards& cards, strata::core::RamExperts& ram,
                         const PagedSettings& settings)
    : model_(model), facts_(model.facts), cards_(cards), ram_(ram), settings_(settings),
      step_(get_step_model(), model.facts.end_tokens) {
    if (settings_.popularity_decay <= 0)
        settings_.popularity_decay = std::pow((double) facts_.adapt_decay, 0.25);
    if (settings_.tokens_max < 0)
        settings_.tokens_max = facts_.context;
    if (settings_.vram_conversations < 0) {
        settings_.vram_conversations = settings_.step.concurrent;
        uint64_t smallest = UINT64_MAX;
        for (const auto& card : cards_) {
            std::string name;
            uint64_t total = 0, free = 0;
            bool unified = false;
            strata::core::read_gpu_memory(card.dev, name, total, free, unified);
            smallest = std::min(smallest, total);
        }
        settings_.vram_conversations = strata::serve::get_default_resident_conversations(
            settings_.step.concurrent, get_most_concurrent(), smallest == UINT64_MAX ? 0 : smallest,
            facts_.extra_resident_vram);
    }
    if (!settings_.draft_rule)
        settings_.draft_rule = facts_.draft_rule;
    settings_.prompt_chunk = model_.get_prompt_ceiling();
    apply_settings();
    // A live limit above what loads (max-context, tokens-max) acts as that limit instead of failing the start
    const int64_t most_context = std::min(facts_.context, settings_.tokens_max);
    if (settings_.conversation_context > most_context)
        say("max-context-live %lld is above the most a conversation can hold here; using %lld\n",
            (long long) settings_.conversation_context, (long long) most_context);
    if (settings_.conversation_context < 0 || settings_.conversation_context > most_context)
        settings_.conversation_context = most_context;
    (void) gpu_token_budget_.try_set_limit((uint64_t) settings_.tokens_max);
    std::error_code ec;   // a folder that cannot be found or made fails each pause's save, which says so
    const std::filesystem::path dir = settings.pause_dir.empty()
                                          ? std::filesystem::temp_directory_path(ec) / facts_.name
                                          : std::filesystem::path(settings.pause_dir);
    std::filesystem::create_directories(dir, ec);
    pause_prefix_ = strata::core::get_pause_file_prefix(dir.string());
    try {
        adopt_pause_files(dir.string());
    } catch (const std::exception& e) {
        say("warning: pause adoption skipped: %s\n", e.what());
    }
    for (PagedCard& card : cards_) {
        strata::core::ExpertPages::Hooks hooks;
        hooks.load = [this, &c = card](const strata::core::ExpertKey* keys, const int32_t* slots, size_t n,
                                       std::string& err) { return copy_experts(c, keys, slots, n, nullptr, err); };
        hooks.queue = [this, &c = card](const strata::core::ExpertKey* keys, const int32_t* slots, size_t n,
                                        std::string& err) {
            return copy_experts(c, keys, slots, n, move_streams_[c.index], err);
        };
        hooks.before_reuse = [this, &c = card] { (void) land_moves(c, true); };
        // an expert of another card's layers goes to the card's `lent`, not to the residency table its layer's card
        // reads; an evicted one leaves whichever holds it.  A drafter's expert (a layer from n_layers on) is its card's.
        hooks.moved = [this, &c = card](strata::core::ExpertKey key, int32_t slot) {
            const size_t i = (size_t) key.layer * (size_t) facts_.n_expert + (size_t) key.expert;
            const bool own = c.lent.empty() || key.layer >= facts_.n_layers ||
                             (slot >= 0 ? key.layer >= c.lb && key.layer < c.le : c.lent[i] < 0);
            (own ? model_.get_residency()[i] : c.lent[i]) = slot;
            residency_changed_ = residency_changed_ || own;
        };
        hooks.leaving = [this, &c = card](strata::core::ExpertKey key, const uint8_t* bytes) {
            if (ram_.use_if_held(key) || ram_placed_ ||
                !strata::core::is_copy_back_worth(get_copy_back_gain_for(settings_.copy_back, c.copy_back_gain),
                                                  lending_))
                return;
            if (leaving_) {
                leaving_->push_back({{key, bytes}, c.index});
                return;
            }
            const Clock::time_point t0 = Clock::now();
            if (ram_.keep_copy(key, bytes, model_.get_usage())) {   // (keep_copy copies no drafter layer's expert)
                ++copied_back_;
                strata::core::count_gpu_traffic(c.dev, 0, facts_.expert_bytes[(size_t) key.layer]);
            }
            copy_back_ms_ += get_ms_since(t0);
        };
        card.experts.set_hooks(std::move(hooks));
    }
    move_streams_.assign(cards_.size(), nullptr);
    ram_.set_before_reuse([this] { wait_ram_readers(); });
    ram_.set_gpu_residency(&model_.get_residency());
}

PagedEngine::~PagedEngine() {
    (void) wait_model_state();
    for (const PagedCard& card : cards_)
        if (void* const stream = move_streams_[card.index]) {
            const strata::core::OnDevice on(card.dev);
            (void) strata::core::gpu_stream_synchronize(stream);
            strata::core::gpu_stream_destroy(stream);
        }
    ram_.set_before_reuse(nullptr);
    ram_.set_gpu_residency(nullptr);
    model_.set_expert_room(nullptr);
    for (const Paused& p : paused_)
        drop_pages(p);
}

bool PagedEngine::init() {
    if (const std::string why = get_conversation_count_error(settings_); !why.empty()) {
        say("error: %s\n", why.c_str());
        return false;
    }
    if (const std::string why = strata::serve::get_token_limits_error(settings_.conversation_context, facts_.context,
            settings_.tokens_min, settings_.tokens_max); !why.empty()) {
        say("error: %s\n", why.c_str());
        return false;
    }
    grow_ram();
    if (cards_.size() < 2 || settings_.remote_experts == "off")
        return true;
    std::vector<int> devices;
    for (const PagedCard& card : cards_)
        devices.push_back(card.dev);
    if (const std::string why = strata::core::get_hop_refusal(devices); !why.empty()) {
        if (settings_.remote_experts == "on") {
            say("error: --remote-experts on: %s; use --remote-experts auto or off\n", why.c_str());
            return false;
        }
        return true;
    }
    if (facts_.split_ranking.empty())
        return true;
    for (PagedCard& card : cards_) {
        card.lent.assign((size_t) (facts_.n_layers * facts_.n_expert), strata::core::kNotResident);
        if (std::string err; !model_.attach_hop(card, err)) {
            say("%s%s cannot compute other cards' experts: %s\n",
                settings_.remote_experts == "on" ? "error: " : "warning: ", card.id.c_str(), err.c_str());
            for (PagedCard& c : cards_)
                c.lent.clear();
            return settings_.remote_experts != "on";   // (auto: the cards lend no pages)
        }
    }
    holder_.assign((size_t) facts_.n_layers, -1);
    model_.set_hop_holders(holder_.data());
    place_card_experts(true);
    return true;
}

int PagedEngine::serve() {
    filling_since_ = Clock::now();
    // the profile's order seeds the routing counts below the tier's threshold of 2, so that until the conversations'
    // own use takes over, a full pool gives up the profile's least popular experts first
    if (std::vector<float>& usage = model_.get_usage(); !usage.empty()) {
        for (const PagedCard& card : cards_) {
            const std::vector<strata::core::ExpertKey>& ranking = card.experts.get_ranking();
            for (size_t i = 0; i < ranking.size(); ++i) {
                const size_t index = (size_t) (ranking[i].layer * facts_.n_expert + ranking[i].expert);
                if (index >= usage.size())   // DeepSeek's DSpark blocks have no routing counts.
                    continue;
                float& u = usage[index];
                u = std::max(u, 1.0f - (float) i / (float) ranking.size());
            }
        }
        seen_ = usage;
        model_.routed_since_start.assign((size_t) (facts_.n_layers * facts_.n_expert), 0.0f);
    }
    residency_changed_ = true;   // no expert has moved yet, but the devices need their first, empty tables
    if (std::string err; !publish_residency(err)) {
        say("error: publishing the initial expert addresses: %s\n", err.c_str());
        return 1;
    }
    if (cards_.size() > 1) {   // The server's stage-plan parser requires this spelling, including CUDA on HIP.
        std::string plan;
        for (const PagedCard& card : cards_)
            plan += (plan.empty() ? "" : ", ") + std::to_string(card.lb) + "-" + std::to_string(card.le - 1) +
                    " (CUDA" + std::to_string(card.dev) + ")";
        std::fprintf(stderr, "strata serve: layer split: layers %s, one hand-off per window\n", plan.c_str());
    }
    if (!steer_drafter(-1))
        return 1;
    model_.print_info(get_most_concurrent(), step_.settings.lookahead > 0 ?
                         std::min(step_.settings.rows, step_.settings.lookahead + 1) : 0);
    print_response("INFO concurrent=%d\n", settings_.step.concurrent);
    print_response("INFO vram_conversations=%lld\n", (long long) settings_.vram_conversations);
    print_response("INFO conversation_idle_seconds=%lld\n", (long long) settings_.conversation_idle_seconds);
    print_response("INFO save_on_shutdown=%d\n", settings_.save_on_shutdown ? 1 : 0);
    print_response("INFO tokens_max=%lld\n", (long long) settings_.tokens_max);
    print_response("INFO context_capacity=%lld\n", (long long) facts_.context);
    if (settings_.batch_groups != 1) {
        print_response("INFO batch_groups=%d\n", step_.settings.groups);
        if (step_.settings.groups == 1)
            say("--batch-groups %lld: one group (needs stage launch/poll support and a divisor of live concurrency)\n",
                (long long) settings_.batch_groups);
    }
    print_response("INFO request_capacity=%d request_queue=1\n", get_most_concurrent());
    print_response(
        "READY %lld stop conversations memory preempt settings requests\n", (long long) settings_.conversation_context);
    live_stats_ = std::jthread([this](std::stop_token stop) { send_live_stats(stop); });
    start_fill_experts_ = std::max<uint64_t>(count_fill_experts(), 1);
    say_fill_status(false);
    strata::serve::EngineHooks hooks;
    hooks.before_line = [this](const std::string&) { return wait_model_state(); };
    hooks.is_busy = [this] { return !pending_.empty() || is_decoding() || filling_since_.has_value(); };
    hooks.step = [this] {
        return fatal_error_.empty() && admit_pending_request() &&
               (is_decoding() ? decode_step() : !filling_since_ || fill_experts());
    };
    hooks.list_conversations = [this] { return list_conversations(); };
    hooks.describe_memory = [this] { return describe_memory(); };
    hooks.change_settings = [this](const SettingValues& values, std::string& shortfall) {
        return change_settings(values, shortfall);
    };
    strata::serve::Loop loop(input_, hooks);
    command_loop_ = &loop;
    std::string line;
    while (loop.next(line)) {
        if (line == "QUIT") break;
        if (line.rfind("RUN ", 0) == 0 || line.rfind("RUNI ", 0) == 0) {
            if (!serve_request(line)) return 1;
            continue;
        }
        if (line.rfind("SAVE ", 0) == 0 || line.rfind("RESTORE ", 0) == 0) {
            run_session_command(line);
            continue;
        }
        if (line.rfind("EXPERT_RECORD ", 0) == 0 || line.rfind("EXPERT_PLACE ", 0) == 0) {
            run_expert_command(line);
            continue;
        }
        print_response("ERR %s does not take %s\n", facts_.name.c_str(), line.substr(0, line.find(' ')).c_str());
    }
    command_loop_ = nullptr;
    if (loop.is_failed())
        return 1;
    add_routed_since_seen();
    if (settings_.save_on_shutdown)
        save_conversations_for_restart();
    return 0;
}

void PagedEngine::run_session_command(const std::string& line) {
    const bool save = line[0] == 'S';
    const std::string path = line.substr(save ? 5 : 8);
    try {
        if (path.empty())
            refuse_session(save ? "save" : "restore", path, strata::core::SessionError::invalid, "missing path");
        else if (save)
            save_session(path);
        else
            restore_session(path);
    } catch (const std::bad_alloc&) {
        refuse_session(save ? "save" : "restore", path, strata::core::SessionError::memory, "not enough host memory");
    } catch (const std::filesystem::filesystem_error& e) {
        refuse_session(save ? "save" : "restore", path, strata::core::SessionError::io, e.what());
    }
}

void PagedEngine::run_expert_command(const std::string& line) {
    using strata::core::ExpertKey;
    const size_t space = line.find(' ');
    const std::string command = line.substr(0, space), arg = space == std::string::npos ? "" : line.substr(space + 1);
    if (command == "EXPERT_RECORD" && (arg == "start" || arg == "stop")) {
        strata::kernels::record_routed_experts(arg == "start");
        if (arg == "start") {
            record_cpu_from_ = model_.get_cpu_experts();
            print_response("RECORDING\n");
            return;
        }
        std::string on[2];   // the routed experts the GPUs hold, and the others
        for (int32_t l = 0; l < (int32_t) facts_.n_layers; ++l)
            for (int32_t e = 0; e < (int32_t) facts_.n_expert; ++e)
                if (strata::kernels::was_routed(l, e)) {
                    std::string& to = on[is_on_gpus({l, e}) ? 0 : 1];
                    to += (to.empty() ? "" : ",") + std::to_string(l) + ":" + std::to_string(e);
                }
        print_response("RECORDED gpu=%s cpu=%s cpu_computed=%lld\n", on[0].c_str(), on[1].c_str(),
                       (long long) (model_.get_cpu_experts() - record_cpu_from_));
        return;
    }
    std::optional<std::vector<ExpertKey>> lists[2];   // gpu= and ram=, each sorted
    bool ok = command == "EXPERT_PLACE" && !arg.empty();
    for (size_t at = 0; ok && at < arg.size();) {
        const size_t end = std::min(arg.find(' ', at), arg.size());
        const std::string word = arg.substr(at, end - at);
        at = end + 1;
        const int which = word.rfind("gpu=", 0) == 0 ? 0 : word.rfind("ram=", 0) == 0 ? 1 : -1;
        ok = which >= 0 ? !lists[which] && read_expert_list(word.substr(4), lists[which].emplace())
                        : word == "default" && arg == word;
    }
    if (!ok) {
        print_response("ERR expected EXPERT_RECORD start|stop, or EXPERT_PLACE default|[gpu=<list>] [ram=<list>] of "
                       "layer:expert|layer:* with layers below %lld and experts below %lld\n",
                       (long long) facts_.n_layers, (long long) facts_.n_expert);
        return;
    }
    if (std::string err; !pin_experts(lists[0] ? &*lists[0] : nullptr, lists[1] ? &*lists[1] : nullptr, err)) {
        print_error_or_exit("placing experts: " + err);
        return;
    }
    const auto count = [&](const std::optional<std::vector<ExpertKey>>& list, auto&& holds) {
        return list ? (size_t) std::count_if(list->begin(), list->end(), holds) : 0;
    };
    print_response("PLACED %zu %zu %zu %zu\n", count(lists[0], [&](ExpertKey k) { return is_on_gpus(k); }),
                   lists[0] ? lists[0]->size() : 0,
                   count(lists[1], [&](ExpertKey k) { return ram_.holds(k.layer, k.expert); }),
                   lists[1] ? lists[1]->size() : 0);
}

bool PagedEngine::read_expert_list(const std::string& text, std::vector<strata::core::ExpertKey>& experts) const {
    for (size_t at = 0; at < text.size();) {
        int32_t l = -1, e = -1;
        int used = 0;   // layer:* is every expert of the layer
        const bool all = std::sscanf(text.c_str() + at, "%d:*%n", &l, &used) == 1 && used > 0;
        if ((!all && (std::sscanf(text.c_str() + at, "%d:%d%n", &l, &e, &used) != 2 || e < 0 ||
                      e >= facts_.n_expert)) || l < 0 || l >= facts_.n_layers)
            return false;
        for (int32_t x = all ? 0 : e; x <= (all ? (int32_t) facts_.n_expert - 1 : e); ++x)
            experts.push_back({l, x});
        at += (size_t) used;
        if (at < text.size() && (text[at++] != ',' || at == text.size()))
            return false;
    }
    std::sort(experts.begin(), experts.end());
    experts.erase(std::unique(experts.begin(), experts.end(), [](strata::core::ExpertKey a, strata::core::ExpertKey b) {
        return a.layer == b.layer && a.expert == b.expert;
    }), experts.end());
    return true;
}

void PagedEngine::save_session(const std::string& path) {
    using strata::core::SessionError;
    const Clock::time_point t0 = Clock::now();
    const auto refuse = [&](SessionError kind, const std::string& why) { refuse_session("save", path, kind, why); };
    const Held* held = nullptr;
    for (const std::unique_ptr<Held>& x : held_)
        if (!x->decoding && !x->live.empty() && (held == nullptr || x->used > held->used))
            held = x.get();
    const auto latest = std::max_element(paused_.begin(), paused_.end(),
                                         [](const Paused& a, const Paused& b) { return a.used < b.used; });
    const Paused* paused =
        latest != paused_.end() && (held == nullptr || latest->used > held->used) ? &*latest : nullptr;
    if (held == nullptr && paused == nullptr)
        return refuse(SessionError::invalid, "no complete session to save");
    const size_t tokens = (paused != nullptr ? paused->head.live : held->live).size();
    const uint64_t estimated_bytes = paused != nullptr ? paused->bytes :
        held->get_bytes() + model_.get_host_state_bytes(held->parts);
    std::error_code ec;
    const auto parent = std::filesystem::absolute(std::filesystem::u8path(path)).parent_path();
    const std::filesystem::space_info room = std::filesystem::space(parent, ec);
    if (!ec && room.available < estimated_bytes)
        return refuse(SessionError::storage,
                       "not enough room on the drive for " + std::to_string(estimated_bytes >> 20) + " MiB");
    std::string err;
    if (!identity_)
        announce_wait("fingerprint", 2u << 20);
    if (!find_identity(err))
        return refuse(SessionError::io, err);
    announce_wait("write", estimated_bytes);
    Paused saved;
    bool ok = true;
    if (paused != nullptr && !paused->file.empty()) {
        ok = strata::core::copy_pause_file(paused->file, path, err);
    } else {
        if (paused != nullptr) {
            saved.head = paused->head;
        } else {
            saved.head.live = held->live;
            saved.head.last_tokens_at = held->last_tokens_at;
            saved.head.images = held->images;
            saved.head.points = model_.get_rewind_points(held->parts);
            ok = model_.save_state(held->parts, saved.head.state, err);
        }
        saved.head.cut = get_cut();
        ok = ok && save_pause_file(
                   saved, path, paused != nullptr ? get_ram_sections(paused->serial) : get_gpu_sections(*held), err);
    }
    if (!ok)
        return refuse(SessionError::io, err);
    const uint64_t bytes = std::filesystem::file_size(std::filesystem::u8path(path), ec);
    say("session saved: %zu tokens, %llu bytes to %s in %.1f ms\n", tokens, (unsigned long long) bytes, path.c_str(),
        get_ms_since(t0));
    print_response("SAVED %zu %llu %.1f\n", tokens, (unsigned long long) bytes, get_ms_since(t0));
    std::fflush(stdout);
}

void PagedEngine::restore_session(const std::string& path) {
    using strata::core::SessionError;
    const Clock::time_point t0 = Clock::now();
    const auto refuse = [&](SessionError kind, const std::string& why) { refuse_session("restore", path, kind, why); };
    std::string err;
    if (!identity_)
        announce_wait("fingerprint", 2u << 20);
    if (!find_identity(err))
        return refuse(SessionError::io, err);
    Paused p;
    std::error_code ec;
    const uint64_t file_bytes = std::filesystem::file_size(std::filesystem::u8path(path), ec);
    announce_wait("read", ec ? 0 : file_bytes);
    strata::core::PauseStream file;
    if (const SessionError kind = strata::core::open_pause_file(
            path, *identity_, (uint64_t) facts_.context, file, p.head, err);
        kind != SessionError::none)
        return refuse(kind, err);
    file.reset();
    if (!is_layer_cut(p.head.cut, facts_.n_layers))
        return refuse(SessionError::invalid, path + ": damaged");
    p.bytes = file_bytes;
    uint64_t protected_bytes = 0;
    for (const Paused& x : paused_)
        if (!x.file.empty() && x.priority > p.priority)
            protected_bytes += x.bytes;
    if (p.bytes + protected_bytes > ((uint64_t) settings_.ssd_pause_mib << 20))
        return refuse(SessionError::storage,
                      "not enough room under --ssd-pause-mib after higher-priority conversations");
    announce_wait("copy", p.bytes);
    p.serial = ++serial_;
    p.file = get_pause_file(p.serial);
    if (!strata::core::copy_pause_file(path, p.file, err)) {
        drop_pages(p);
        return refuse(SessionError::io, err);
    }
    std::vector<uint8_t>().swap(p.head.state);
    p.used = ++requests_;   // as if its conversation had just served a request
    const size_t tokens = p.head.live.size();
    const uint64_t serial = p.serial, bytes = p.bytes;
    paused_.push_back(std::move(p));
    trim_ssd();
    if (std::none_of(paused_.begin(), paused_.end(), [&](const Paused& x) { return x.serial == serial; }))
        return refuse(SessionError::storage, "the paused conversations of higher priority take the room");
    say("session restored: %zu tokens, %llu bytes from %s in %.1f ms\n", tokens, (unsigned long long) bytes, path.c_str(),
        get_ms_since(t0));
    print_response("RESTORED %zu %llu %.1f\n", tokens, (unsigned long long) bytes, get_ms_since(t0));
    std::fflush(stdout);
}

void PagedEngine::adopt_pause_files(const std::string& dir) {
    std::vector<std::string> running;
    const std::vector<std::string> stale = strata::core::find_stale_pause_files(dir, &running);
    for (const std::string& path : running)
        say("pause file %s not adopted: the engine that wrote it still runs\n", path.c_str());
    const size_t first = paused_.size();
    for (const std::string& path : stale) {
        const auto skip = [&](const std::string& why) {
            say("warning: pause file %s not adopted: %s\n", path.c_str(), why.c_str());
            std::error_code size_ec, time_ec;
            UnusablePauseFile f{path, std::filesystem::file_size(path, size_ec),
                                std::filesystem::last_write_time(path, time_ec)};
            if (!size_ec && !time_ec)
                unusable_.push_back(std::move(f));
        };
        try {
            std::string err;
            if (!find_identity(err)) {
                say("warning: pause adoption skipped: %s\n", err.c_str());
                break;
            }
            Paused p;
            strata::core::PauseStream file;
            const strata::core::SessionError kind =
                strata::core::open_pause_file(path, *identity_, (uint64_t) facts_.context, file, p.head, err);
            if (kind != strata::core::SessionError::none) {
                skip(std::string(strata::core::session_error_name(kind)) + ": " + err);
                continue;
            }
            if (!is_layer_cut(p.head.cut, facts_.n_layers)) {
                skip("its layer cut does not fit this model's " + std::to_string(facts_.n_layers) + " layers");
                continue;
            }
            file.reset();
            std::error_code ec;
            p.bytes = std::filesystem::file_size(path, ec);
            p.serial = ++serial_;
            p.file = get_pause_file(p.serial);
            // A rename claims the file without duplicating its pages on disk.
            if (!ec)
                std::filesystem::rename(path, p.file, ec);
            if (ec) {
                skip(ec.message());
                continue;
            }
            std::vector<uint8_t>().swap(p.head.state);
            paused_.push_back(std::move(p));
        } catch (const std::exception& e) {
            skip(e.what());
        }
    }
    std::sort(unusable_.begin(), unusable_.end(),
              [](const UnusablePauseFile& a, const UnusablePauseFile& b) { return a.written < b.written; });
    // the most recently active rank highest, so that trim_ssd forgets the oldest first
    std::sort(paused_.begin() + (std::ptrdiff_t) first, paused_.end(),
              [](const Paused& a, const Paused& b) { return a.head.last_tokens_at < b.head.last_tokens_at; });
    uint64_t bytes = 0;
    for (auto p = paused_.begin() + (std::ptrdiff_t) first; p != paused_.end(); ++p) {
        p->used = ++requests_;
        bytes += p->bytes;
    }
    if (paused_.size() > first)
        say("adopted %zu paused conversations (%.1f GiB) from %s%s\n", paused_.size() - first,
            (double) bytes / 1073741824.0, dir.c_str(),
            get_ssd_pause_bytes() > ((uint64_t) settings_.ssd_pause_mib << 20)
                ? ", more than --ssd-pause-mib: the lowest ranked go at the next pause"
                : "");
}

void PagedEngine::save_conversations_for_restart() {
    const Clock::time_point t0 = Clock::now();
    if (!wait_model_state())
        return;
    for (const std::unique_ptr<Held>& h : held_)
        if (h->is_resident() && !h->live.empty())
            pause_for_capacity(*h);
    std::vector<std::pair<std::pair<int64_t, uint64_t>, uint64_t>> in_ram;   // (rank, serial), the highest first
    for (const Paused& p : paused_)
        if (p.file.empty())
            in_ram.push_back({{p.priority, p.used}, p.serial});
    std::sort(in_ram.rbegin(), in_ram.rend());
    const auto find = [this](uint64_t serial) {
        return std::find_if(paused_.begin(), paused_.end(), [&](const Paused& p) { return p.serial == serial; });
    };
    for (const auto& [rank, serial] : in_ram)
        // gone after a good copy: trim_ssd forgot it, so it would forget every one ranked lower too
        if (move_to_ssd(find(serial)) && find(serial) == paused_.end())
            break;
    const size_t kept =
        (size_t) std::count_if(paused_.begin(), paused_.end(), [](const Paused& p) { return !p.file.empty(); });
    const uint64_t bytes = get_paused_bytes(false);
    std::erase_if(paused_, [](const Paused& p) { return !p.file.empty(); });
    say("%zu conversations (%.1f GiB) kept on the SSD for the next start, in %.0f ms\n", kept,
        (double) bytes / 1073741824.0, get_ms_since(t0));
}

void PagedEngine::refuse_session(const char* action, const std::string& path, strata::core::SessionError kind,
                                 std::string why) const {
    say("error: session %s %s: %s\n", action, path.c_str(), why.c_str());
    std::replace_if(why.begin(), why.end(), [](char c) { return c == '\n' || c == '\r'; }, ' ');
    print_response("SERR %s 0 %s\n", strata::core::session_error_name(kind), why.c_str());
    std::fflush(stdout);
}

void PagedEngine::announce_wait(const char* phase, uint64_t bytes) const {
    print_response("SWAIT %s %lld\n", phase, (long long) strata::core::session_phase_limit_s(bytes));
    std::fflush(stdout);
}

bool PagedEngine::find_identity(std::string& err) {
    if (identity_)
        return true;
    strata::core::SessionFileIdentity id;
    if (!model_.get_session_identity(id, err))
        return false;
    // pages of another layout (the drafter's K/V present or not, another page size) are another configuration
    const strata::core::PagePool& ram = ram_.pages().pool();
    strata::core::SessionIdentityBuilder layout(id.config);
    layout.u64("page_bytes", ram.page_bytes());
    for (size_t r = 0; r < ram.layout().regions.size(); ++r) {
        const strata::core::StateRegion& region = ram.layout().regions[r];
        layout.u64("kind", (uint64_t) region.kind);
        layout.u64("unit_bytes", region.unit_bytes);
        layout.u64("rows", region.rows);
        layout.u64("block_bytes", ram.block_bytes(r));
    }
    id.config = layout.digest();
    identity_ = id;
    return true;
}

bool PagedEngine::serve_request(const std::string& line, bool admit) {
    strata::serve::RequestLine req;
    strata::serve::Sampling smp = facts_.sampling;
    std::vector<int64_t> ids;
    std::string err;
    if (!strata::serve::parse_request_line(line, req) || req.request_id.empty()) {
        print_response("ERR malformed RUN request\n");
        return true;
    }
    const strata::serve::RequestOutput output(req.request_id);
    if (std::any_of(held_.begin(), held_.end(), [&](const auto& h) {
            return h->decoding && h->request_id == req.request_id;
        }) || std::any_of(pending_.begin(), pending_.end(), [&](const PendingRequest& request) {
            return request.id == req.request_id;
        })) {
        input_.finish_request(req.request_id);
        print_response("ERR duplicate request identity\n");
        return true;
    }
    struct Admission {
        Input& input;
        const std::string& id;
        bool retained = false;
        ~Admission() {
            if (!retained)
                input.finish_request(id);
        }
    } admission{input_, req.request_id};
    if (req.max_new < 1 || !parse_i64_list(req.ids.c_str(), ids, err)) {
        print_response("ERR malformed RUN request\n");
        return true;
    }
    int64_t priority = 0;
    strata::serve::LogprobRequest logprobs;
    strata::serve::RestorePointRequest restore;
    std::vector<int64_t> forced;
    for (const auto& [key, value] : req.keys)
        if (key == "priority")
            priority = std::atoll(value.c_str());
        else if (key == "force") {
            if (!parse_i64_list(value.c_str(), forced, err)) {
                print_response("ERR malformed force= list: %s\n", err.c_str());
                return true;
            }
        } else if (!strata::serve::read_logprob_key(key, value, logprobs) &&
                 !strata::serve::read_restore_point_key(key, value, restore))
            (void) strata::serve::read_sampling_key(key, value, smp);   // the other engines' keys are not this one's
    const int64_t n = (int64_t) ids.size();
    if (input_.is_cancel_requested(req.request_id)) {
        print_response("DONE 0 %lld 0 0 cancel\n", (long long) n);
        return true;
    }
    if (n >= settings_.conversation_context) {
        print_response("ERR the prompt (%lld tokens) does not fit the per-conversation limit (%lld)\n",
                                      (long long) n, (long long) settings_.conversation_context);
        return true;
    }
    if (n >= settings_.tokens_max) {
        print_response("ERR the prompt (%lld tokens) does not fit the shared GPU token budget (%lld)\n",
                    (long long) n, (long long) settings_.tokens_max);
        return true;
    }
    if (!admit || !can_admit_conversation(n, priority)) {
        pending_.push_back({line, req.request_id, priority, n});
        admission.retained = true;
        return true;
    }
    size_t target = 0;
    while (target < at_.size() && get_held(target).decoding)
        ++target;
    if (target == at_.size() && at_.size() >= (size_t) get_most_concurrent()) {
        Held* victim = find_decoding_victim(nullptr, priority);
        if (!victim) {
            pending_.push_back({line, req.request_id, priority, n});
            admission.retained = true;
            return true;
        }
        target = (size_t) victim->position;
        end_preempted(target);
    }
    if (target == at_.size() && !create_conversation(err)) {
        print_error_or_exit(err);
        return false;
    }
    print_response("STARTED\n");
    ImageKeys images;
    if (!model_.prepare_images(req, ids, images, err)) {
        print_error_or_exit(err);
        return true;
    }
    input_.clear_stop();   // a STOP between requests is stale
    const Clock::time_point t0 = Clock::now();
    const auto policy = find_draft_policy(ids, images);
    const int64_t resume = take_conversation(target, ids, images, priority, forced.empty());
    Held& h = get_held(target);
    h.request_id = req.request_id;
    const int session = h.session;
    h.used = ++requests_;
    h.dec = strata::spec::Decoding{};
    h.dec.priority = priority;
    h.dec.draft_limits = draft_limits_;
    for (const auto& [key, value] : req.keys) {
        const float floor = std::strtof(value.c_str(), nullptr);
        if (key == "spec")
            h.dec.draft_enabled = std::atoi(value.c_str()) != 0;
        else if (key == "force_rows")
            h.dec.forced_rows = std::max(std::atoi(value.c_str()), 1);
        else if (key == "dspark_conf" || key == "spec_min_p")
            h.dec.draft_limits.confidence = floor >= 0 ? floor : draft_limits_.confidence;
        else if (key == "dspark_cum" || key == "spec_cum")
            h.dec.draft_limits.cumulative = floor >= 0 ? floor : draft_limits_.cumulative;
    }
    if (facts_.has_drafter)
        model_.forget_drafts(session);
    if (!h.has_pages() && !init_pages(h, err, priority)) {
        print_error_or_exit(err);
        return true;
    }
    if (resume == 0)
        (void) go_back(h, 0);
    h.policy = policy;
    print_response("RESUME %lld\n", (long long) resume);
    h.images = std::move(images);
    model_.attach_images(h.parts);
    model_.start_request(session, {smp, req.keys, restore.get_shared()});
    h.dec.forced.assign(forced.begin(), forced.end());
    model_.logprobs[(size_t) session].start(std::move(logprobs), n - 1, h.dec.forced);
    const char* finish = "length";
    int64_t read_to = resume;   // the prompt tokens the session holds
    if (!make_room(h, n - 1, err, priority)) {   // refused: the engine stays up
        print_error_or_exit(err);
        return true;
    }
    const PromptLoan loan{*this};
    if (n - 1 > resume && !lend_prompt_buffers(n - 1 - resume, &h, err)) {   // refused: the engine stays up
        print_error_or_exit(err);
        return true;
    }
    if (n - 1 > resume) {
        bool fatal = false;
        int64_t tail = -1;
        const std::vector<strata::core::MarkAt> cuts =
            plan_restore_points(restore, ids, resume, !h.images.empty(), model_.keeps_checkpoints(h.parts), tail);
        const bool ok = read_prompt(h, ids, resume, n - 1, cuts, tail, t0, read_to, fatal, err);
        if (fatal)
            return false;
        if (!ok && err != "cancelled" && err != "settings pending") {
            print_error_or_exit(err);
            return false;
        }
        if (!ok)
            finish = err == "settings pending" ? "preempted" : "cancel";
    }
    h.live.assign(ids.begin(), ids.begin() + read_to);
    if (h.gpu_tokens.get_used() > (uint64_t) read_to)
        for (const auto& part : h.parts)
            part->truncate(read_to);
    h.gpu_tokens.shrink_to((uint64_t) read_to);
    const double prompt_ms = get_ms_since(t0);
    print_response("REUSED %lld\n", (long long) resume);
    const Clock::time_point d0 = Clock::now();
    h.t0 = d0;
    if (read_to == n - 1 && std::string_view(finish) == "length") {
        h.dec.session = session;
        h.dec.next = (int32_t) ids[(size_t) (n - 1)];
        h.dec.pos = n - 1;
        h.dec.max_new = std::min<int64_t>(req.max_new, settings_.conversation_context - n);
        // Mixed sampled windows need per-row proposal distributions before lookup can be enabled.
        const bool lookup = smp.temperature <= 0.0f;
        // Auto may load the model drafter during this request; its proposal callback checks whether it is loaded.
        h.dec.draft_enabled = h.dec.draft_enabled && settings_.step.lookahead > 0 && (is_model_drafting() ||
            (settings_.drafter_auto && facts_.has_drafter) ||
            (lookup && (settings_.suffix_draft > 0 || settings_.lookup_chain > 0)));
        if (h.dec.draft_enabled) {
            // One conversation's window stays within kVerifyNarrowT rows, what the MTP drafter and its saved rows
            // hold; only a step of several conversations uses the rest of max_rows.
            const int window_rows = std::min(facts_.max_rows, strata::kernels::kVerifyNarrowT);
            h.dec.planner = std::make_unique<strata::spec::WindowPlanner>(
                window_rows, settings_.step.model_lookahead < 0 ? window_rows :
                    settings_.step.model_lookahead + 1, lookup ? (int) settings_.suffix_draft : 0,
                lookup ? (int) settings_.lookup_chain : 0, (int) settings_.lookup_chain_min, facts_.context);
            if (h.policy)
                h.dec.planner->policy = *h.policy;
            h.dec.planner->start(ids);
        }

        h.decoding = true;
        h.position = (int) target;
    }
    h.prompt_tokens = n;
    h.resumed = resume;
    h.prompt_read = std::max<int64_t>(read_to - resume, 0);
    h.prompt_ms = prompt_ms;
    if (!h.decoding)
        finish_request(h, finish);
    admission.retained = h.decoding;
    return true;
}

bool PagedEngine::admit_pending_request() {
    if (pending_.empty())
        return true;
    auto request = std::find_if(pending_.begin(), pending_.end(), [&](const PendingRequest& pending) {
        return input_.is_cancel_requested(pending.id);
    });
    if (request == pending_.end())
        request = std::max_element(pending_.begin(), pending_.end(), [](const auto& a, const auto& b) {
            return a.priority < b.priority;
        });
    const bool invalid = request->prompt_tokens >= settings_.conversation_context ||
                         request->prompt_tokens >= settings_.tokens_max;
    if (!input_.is_cancel_requested(request->id) && !invalid &&
        !can_admit_conversation(request->prompt_tokens, request->priority))
        return true;
    if (!wait_model_state())
        return false;
    std::string line = std::move(request->line);
    pending_.erase(request);
    return serve_request(line, true);
}

bool PagedEngine::create_conversation(std::string& err) {
    auto h = std::make_unique<Held>(gpu_token_budget_);
    h->session = (int) held_.size();
    for (PagedCard& card : cards_) {
        PagedParts parts = model_.make_parts(card, held_.size(), 1, err);
        if (parts.empty())
            return false;
        h->parts.push_back(std::move(parts.front()));
    }
    at_.push_back(held_.size());
    held_.push_back(std::move(h));
    model_.logprobs.resize(held_.size());
    return true;
}

void PagedEngine::finish_request(Held& h, const char* finish) {
    const strata::serve::RequestOutput output(h.request_id);
    input_.finish_request(h.request_id);
    model_.print_done({h.dec.produced, h.prompt_tokens, h.resumed, h.prompt_read, h.prompt_ms,
                       get_ms_since(h.t0), finish, h.dec.guessed, h.dec.guessed_right});
    h.decoding = false;
    model_.end_request();
}

std::vector<strata::core::MarkAt> PagedEngine::plan_restore_points(const strata::serve::RestorePointRequest& asked,
                                                                   const std::vector<int64_t>& ids, int64_t from,
                                                                   bool pictures, bool checkpoints, int64_t& tail) {
    tail = -1;
    std::vector<strata::core::MarkAt> cuts;
    if (!pictures) {
        std::vector<int64_t> at = asked.marks;
        // (a tail the read goes past: kept while stopping there costs no more than reading its tokens again)
        const bool past = asked.tail > from && asked.tail < (int64_t) ids.size() - 1;
        if (asked.tail > 0 && (!past || tail_cost_.keep_tail(facts_.name.c_str())))
            at.push_back(tail = asked.tail);
        cuts = strata::core::mark_plan(at, asked.get_shared(), from, (int64_t) ids.size(), facts_.restore_points,
                                       strata::core::kMarkGap);
        std::erase_if(cuts, [](const strata::core::MarkAt& m) { return m.pos <= 0; });   // (no state before a token)
        if (std::none_of(cuts.begin(), cuts.end(), [&](const strata::core::MarkAt& m) { return m.pos == tail; }))
            tail = -1;
    }
    if (checkpoints)
        for (const int64_t at : strata::core::find_prompt_checkpoints(facts_.checkpoints, ids, from))
            if (std::none_of(cuts.begin(), cuts.end(), [at](const strata::core::MarkAt& m) { return m.pos == at; }))
                cuts.push_back({at, false, false});
    std::sort(cuts.begin(), cuts.end(), [](const strata::core::MarkAt& a, const strata::core::MarkAt& b) {
        return a.pos < b.pos;
    });
    return cuts;
}

bool PagedEngine::read_prompt(Held& h, const std::vector<int64_t>& ids, int64_t from, int64_t to,
                              const std::vector<strata::core::MarkAt>& cuts, int64_t tail, Clock::time_point t0,
                              int64_t& read_to, bool& fatal, std::string& err) {
    reading_ = &h;
    h.live.assign(ids.begin(), ids.begin() + from);
    double decode_ms = 0;                       // the turns given to decoding conversations since t0
    PromptProgress progress{from, Clock::now()};
    PagedModel::PromptControl control;
    control.progress = [&](int64_t pos) {
        const double ms = get_ms_since(t0), reading_ms = ms - decode_ms;
        print_response("PP %lld %lld %.0f %.1f\n", (long long) pos, (long long) ids.size(), ms,
                       reading_ms > 0 ? 1000.0 * (double) (pos - from) / reading_ms : 0.0);
        strata::core::progress_beat();
    };
    const auto report = [&](int64_t pos, Clock::time_point now) {
        totals_.prompt_us += std::chrono::duration_cast<std::chrono::microseconds>(now - progress.counted).count();
        totals_.prompt_tokens += progress.advance(pos, now);
        control.progress(progress.position);
        if (command_loop_)
            command_loop_->poll_inspections();
    };
    control.on_layer = [&](int64_t pos) {
        const auto now = Clock::now();
        if (progress.is_due(now))
            report(pos, now);
    };
    control.on_chunk = [&](int64_t pos0, int64_t T, std::string& e) -> bool {
        read_to = pos0 + T;
        h.live.insert(h.live.end(), ids.begin() + h.live.size(), ids.begin() + read_to);
        h.last_tokens_at = (uint64_t) std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
        report(read_to, Clock::now());
        if (input_.is_stop_requested() || input_.is_cancel_requested(h.request_id))
            e = "cancelled";
        else if (input_.has_pending_settings())
            e = "settings pending";
        else
            return true;
        return false;
    };
    control.should_stop = [&] { return input_.is_stop_requested(); };
    const int64_t piece = std::max<int64_t>(model_.get_prompt_chunk(to - from, !is_decoding()), 1);
    size_t next_cut = 0;
    int64_t grid = from;   // where the read's chunks are counted from: only a point it was asked for restarts them
    const auto keep_next_cut = [&] {
        const strata::core::MarkAt& m = cuts[next_cut++];
        if (m.asked)
            grid = m.pos;
        return model_.keep_restore_point(h.parts, ids, m.pos, m.shared, err);
    };
    bool ok = true;
    if (!cuts.empty() && cuts[0].pos == from)   // (the state as it is)
        ok = keep_next_cut();
    Clock::time_point turn = Clock::now();
    const auto should_yield = [&] {
        return get_ms_since(turn) >= (double) settings_.prompt_turn_ms && is_decoding() && can_decode_while_reading();
    };
    double read_ms[2] = {0, 0};   // the model's reads before `tail` and from it
    bool measure_tail = has_read_prompt_ && tail > from && tail < to;
    for (int64_t q = from, n = 0, took = 0; ok && q < to; q += took) {
        n = std::min(piece - (q - grid) % piece, to - q);
        if (next_cut < cuts.size() && cuts[next_cut].pos < q + n)
            n = cuts[next_cut].pos - q;
        control.should_yield = settings_.decode_share_percent > 0 && is_decoding()
                                   ? should_yield : std::function<bool()>{};
        ok = model_.wait_state(err) && (!publishes_each_step() || publish_residency(err));
        if (ok && filling_since_ && q + n < to) {
            // Expert refills can change the prompt's cache between the two measured runs.
            measure_tail = false;
            fatal = !finish_fill();
            ok = !fatal;
        }
        const Clock::time_point r0 = Clock::now();
        ok = ok && model_.read_prompt(h.parts, ids, q, n, is_model_drafting(), control, took, err);
        if (!ok && took < 0)
            read_to = go_back(h, read_to);
        measure_tail = measure_tail && took == n;   // (a yield splits the measured runs)
        if (ok && measure_tail)
            ok = model_.wait_state(err);
        read_ms[q >= tail] += get_ms_since(r0);
        if (ok && next_cut < cuts.size() && cuts[next_cut].pos == q + took)
            ok = keep_next_cut();
        const double turn_ms = get_ms_since(turn);
        if (q + took >= to || turn_ms < (double) settings_.prompt_turn_ms)
            continue;
        const double budget_ms = (double) settings_.decode_share_percent / 100.0 * turn_ms;
        const Clock::time_point td = Clock::now();
        while (ok && is_decoding() && can_decode_while_reading() && get_ms_since(td) < budget_ms) {
            // Decode and its expert refills can change the prompt's cache between the two measured runs.
            measure_tail = false;
            poll_cancellations();
            fatal = !decode_step();
            ok = !fatal;
        }
        decode_ms += get_ms_since(td);
        turn = progress.counted = Clock::now();
    }
    if (ok && measure_tail)
        tail_cost_.measure_tail(facts_.name.c_str(), read_ms[0], (size_t) (tail - from), read_ms[1],
                                (size_t) (to - tail));
    has_read_prompt_ = has_read_prompt_ || ok;
    reading_ = nullptr;
    return ok;
}

int64_t PagedEngine::go_back(Held& h, int64_t pos) {
    int64_t back = 0;
    for (const int64_t point : model_.get_rewind_points(h.parts))
        if (point <= pos)
            back = std::max(back, point);
    if (std::string err; back > 0 && model_.rewind(h.parts, back, err))
        return back;
    h.forget();
    for (const std::unique_ptr<PagedPart>& part : h.parts)
        part->clear_state();
    return 0;
}

bool PagedEngine::decode_step() {
    const Clock::time_point started = settings_.step_profile ? Clock::now() : Clock::time_point{};
    draft_ms_ = verify_ms_ = commit_ms_ = pages_ms_ = 0;
    poll_cancellations();
    auto going = get_decoding_conversations();
    while (get_decode_growth(going) > gpu_token_budget_.get_available()) {
        Held* victim = find_idle(nullptr);
        if (!victim)
            victim = find_decoding_victim();
        if (!victim) {
            print_response("ERR the GPU conversation budget has no room for a decode step\n");
            return false;
        }
        pause_for_capacity(*victim);
        going = get_decoding_conversations();
    }
    for (Held* h : going)
        if (!h->dec.stop)
            (void) h->gpu_tokens.try_reserve((uint64_t) (h->dec.pos + 1));
    ++steps_;
    std::vector<strata::spec::Decoding*> active;
    for (Held* h : going)
        active.push_back(&h->dec);
    const std::vector<float>& usage = model_.get_usage();
    routed_before_.assign(usage.begin(), usage.end());
    const auto count_guesses = [&](int64_t strata::spec::Decoding::*count) {
        int64_t n = 0;
        for (Held* h : going)
            n += h->dec.*count;
        return n;
    };
    const int64_t cpu_before = model_.get_cpu_experts(),
                  guessed_before = count_guesses(&strata::spec::Decoding::guessed),
                  kept_before = count_guesses(&strata::spec::Decoding::guessed_right),
                  room_before = count_guesses(&strata::spec::Decoding::guess_room);
    std::string err;
    exit_if_gpu_fatal("");   // (the test hook counts steps here)
    step_rows_ = step_conversations_ = 0;
    // (every decoding conversation in this step, no prompt or request waiting to be read: nothing else comes next)
    const bool alone = pending_.empty() && reading_ == nullptr && step_.settings.groups <= 1 &&
                       going.size() == (size_t) std::count_if(held_.begin(), held_.end(),
                                                              [](const auto& h) { return h->decoding; });
    model_.expect_repeat_step(alone ? step_.get_repeat_rows(active) : std::vector<int>{});
    strata::kernels::set_routing_counting(true);   // (a step's routing is done when it returns: its picks are known)
    const bool ran = (!publishes_each_step() || publish_residency(err)) && step_.run(active, err);
    strata::kernels::set_routing_counting(false);
    if (!ran) {
        print_error_or_exit(err);
        return false;
    }
    const std::vector<int32_t>& residency = model_.get_residency();
    int64_t routed = 0;
    for (size_t i = 0; i < usage.size(); ++i) {
        if (usage[i] <= routed_before_[i])
            continue;
        ++routed;
        if (PagedCard* const holder = find_holder(i, residency))
            ++holder->experts.traffic().hits;
        else
            ++get_card_of((int64_t) i / facts_.n_expert).experts.traffic().misses;
    }
    if (routed > 0) {
        routed_experts_ += routed;
        routed_rows_ += step_rows_;
        ++routed_steps_;
    }
    if (step_rows_ > 0) {
        ++totals_.steps;
        totals_.conversations += step_conversations_;
    }
    totals_.rows += step_rows_;
    totals_.cpu_experts += model_.get_cpu_experts() - cpu_before;
    totals_.guesses += count_guesses(&strata::spec::Decoding::guessed) - guessed_before;
    totals_.kept += count_guesses(&strata::spec::Decoding::guessed_right) - kept_before;
    totals_.guess_room += count_guesses(&strata::spec::Decoding::guess_room) - room_before;
    int64_t written = 0;
    for (Held* h : going) {
        const strata::serve::RequestOutput output(h->request_id);
        strata::spec::Decoding& d = h->dec;
        written += (int64_t) d.emitted.size();
        if (d.planner)
            h->policy = d.planner->policy;
        h->live.insert(h->live.end(), d.fed.begin(), d.fed.end());
        h->gpu_tokens.shrink_to(h->live.size());
        if (!d.fed.empty() || !d.emitted.empty())
            h->last_tokens_at = (uint64_t) std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
        // the i-th token emitted follows the row at d.pos - emitted + i
        for (size_t i = 0; i < d.emitted.size(); ++i)
            print_response("T %d\n%s", (int) d.emitted[i], model_.logprobs[(size_t) h->session].take(
                d.pos - (int64_t) d.emitted.size() + (int64_t) i).c_str());
        if (d.finish == nullptr)
            continue;
        if (!wait_model_state())
            return false;
        h->decoding = false;
        if (d.planner)
            say("suffix drafts: %lld of %lld kept/offered\n", (long long) d.suffix_kept,
                (long long) d.suffix_offered);
        if (d.guessed > 0)
            say("%lld of %lld guesses right (%.0f%%) over %lld tokens\n", (long long) d.guessed_right,
                (long long) d.guessed, 100.0 * (double) d.guessed_right / (double) d.guessed, (long long) d.produced);
        if (routed_steps_ > 0) {
            say("%lld decode steps of %lld rows in all routed to %lld experts (each counted once a step)\n",
                (long long) routed_steps_, (long long) routed_rows_, (long long) routed_experts_);
            routed_steps_ = routed_rows_ = routed_experts_ = 0;
        }
        if (swapped_ > 0 || copy_back_ms_ > 0) {
            say("%lld experts moved into the GPU's pool (%.0f ms in all); %lld it evicted copied back to RAM (%.1f "
                "ms, all evictions)\n", (long long) swapped_, adapt_ms_, (long long) copied_back_, copy_back_ms_);
            swapped_ = copied_back_ = 0;
            adapt_ms_ = copy_back_ms_ = 0;
        }
        model_.report_hops();
        if (std::strcmp(d.finish, "nonfinite") == 0) {   // #879: its state may carry the poison: start over next time
            say("error: non-finite logits (#879) at position %lld: the conversation's next request reads its prompt from "
                "token 0\n", (long long) d.pos);
            h->forget();
        }
        finish_request(*h, d.finish);
    }
    telemetry_.print_due(!is_decoding());
    strata::core::progress_beat();
    if (!steer_drafter(written))
        return false;
    const bool ok = time_step_if(settings_.step_profile, pages_ms_,
        [&] { return adapt_experts() && (!filling_since_ || fill_experts()) && admit_claims(); });
    if (settings_.step_profile)
        say("step-profile rows=%d draft=%.3f verify=%.3f commit=%.3f pages=%.3f total=%.3f ms\n",
            step_rows_, draft_ms_, verify_ms_, commit_ms_, pages_ms_, get_ms_since(started));
    return ok;
}

std::vector<Held*> PagedEngine::get_decoding_conversations() const {
    std::vector<Held*> going;
    for (const std::unique_ptr<Held>& h : held_)
        if (h->decoding)
            going.push_back(h.get());
    strata::serve::select_decode_conversations(going, facts_.serial_conversations ? 1 : settings_.step.concurrent);
    return going;
}

uint64_t PagedEngine::get_decode_growth(const std::vector<Held*>& selected) const {
    uint64_t tokens = 0;
    for (const Held* h : selected)
        if (!h->dec.stop)
            tokens += (uint64_t) std::max<int64_t>(0, h->dec.pos + 1 - (int64_t) h->gpu_tokens.get_used());
    return tokens;
}

bool PagedEngine::can_decode_while_reading() const {
    uint64_t available = gpu_token_budget_.get_available();
    for (const auto& h : held_)
        if (h.get() != reading_ && !h->decoding)
            available += h->gpu_tokens.get_used();
    return get_decode_growth(get_decoding_conversations()) <= available;
}

bool PagedEngine::can_admit_conversation(int64_t tokens, int64_t priority) const {
    uint64_t available = gpu_token_budget_.get_available();
    int active = 0;
    for (const auto& h : held_)
        if (!h->decoding || (h->position >= 0 && h->dec.priority < priority))
            available += h->gpu_tokens.get_used();
        else
            ++active;
    return active < settings_.vram_conversations && (uint64_t) tokens <= available;
}

int PagedEngine::get_resident_conversations() const {
    return (int) std::count_if(held_.begin(), held_.end(), [](const auto& h) { return h->is_resident(); });
}

bool PagedEngine::is_stale(const Held& h) const {
    const auto now = (uint64_t) std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    return h.is_resident() && strata::serve::is_conversation_stale(
        h.decoding, &h == reading_, h.last_tokens_at, now, (uint64_t) settings_.conversation_idle_seconds);
}

Held* PagedEngine::find_stale(const Held* keep) const {
    return find_idle(keep, [this](const Held& h) { return is_stale(h); });
}

bool PagedEngine::reclaim_stale_gpu_state(PagedCard& card, uint64_t free_bytes, const Held* keep, std::string& err) {
    while (card.experts.pool().report().free.bytes < free_bytes) {
        Held* stale = find_stale(keep);
        if (!stale)
            break;
        if (!model_.wait_state(err))
            return false;
        pause_or_forget(*stale);
    }
    return true;
}

std::string PagedEngine::get_conversation_count_error(const PagedSettings& settings) const {
    if (settings.conversation_idle_seconds < 0)
        return "conversation idle seconds cannot be negative";
    if (settings.vram_conversations < settings.step.concurrent)
        return "conversations held in VRAM (" + std::to_string(settings.vram_conversations) +
               ") cannot be fewer than conversations at once (" + std::to_string(settings.step.concurrent) + ")";
    if (settings.vram_conversations < 1 || settings.vram_conversations > get_most_concurrent())
        return "conversations held in VRAM must be from 1 to " + std::to_string(get_most_concurrent());
    return {};
}

bool PagedEngine::trim_gpu_conversations(int maximum, const Held* keep, std::optional<int64_t> priority) {
    while (get_resident_conversations() > maximum) {
        Held* victim = find_idle(keep);
        if (!victim)
            victim = find_decoding_victim(keep, priority);
        if (!victim)
            return false;
        pause_for_capacity(*victim);
    }
    return true;
}

void PagedEngine::end_preempted(size_t position) {
    Held& h = get_held(position);
    finish_request(h, "preempted");
}

int64_t PagedEngine::take_conversation(size_t target, const std::vector<int64_t>& ids, const ImageKeys& images,
                                       int64_t priority, bool reuse) {
    const auto get_start = [&](const std::vector<int32_t>& live, const std::vector<int64_t>& points,
                               const ImageKeys& held_images) {
        return !reuse ? 0 : (int64_t) strata::core::get_resume_tokens(live, points, ids,
                                                         strata::core::get_image_match_end(held_images, images));
    };
    size_t best = target;
    const Held& initial = get_held(target);
    int64_t most = get_start(initial.live, model_.get_rewind_points(initial.parts), initial.images);
    for (size_t i = 0; i < at_.size(); ++i) {
        const Held& h = get_held(i);
        if (const int64_t start = get_start(h.live, model_.get_rewind_points(h.parts), h.images);
            !h.decoding && start > most) {
            best = i;
            most = start;
        }
    }
    auto back = paused_.end();
    for (auto p = paused_.begin(); p != paused_.end(); ++p)
        if (const int64_t start = get_start(p->head.live, p->head.points, p->head.images); start > most) {
            back = p;
            most = start;
        }
    if (back == paused_.end())
        std::swap(at_[target], at_[best]);
    Held& h = get_held(target);
    std::string err;
    // Preserve independent branches; temporary turn tails can be replaced in place by models that identify them.
    if (back == paused_.end() && most > 0 && most < (int64_t) h.live.size() &&
        model_.keeps_rewind_branch(h.parts, most)) {
        if (!pause(h, err)) {
            say("warning: pausing a conversation failed, so it goes back in place and is not kept whole: %s\n", err.c_str());
        } else {
            back = std::find_if(paused_.begin(), paused_.end(), [&](const Paused& x) { return x.serial == serial_; });
            if (back == paused_.end())   // trim_ssd forgot it at once
                return 0;
        }
    }
    const bool whole = most == 0 || most == (int64_t) (back == paused_.end() ? h.live : back->head.live).size();
    // out of the list first: pausing the conversation in its place changes the list
    std::optional<Paused> p;
    if (back != paused_.end()) {
        p = std::move(*back);
        paused_.erase(back);
    }
    if ((p || most == 0) && !h.live.empty())
        pause_or_forget(h);
    if (p) {
        const bool ok = resume(*p, h, most, err, priority);
        if (whole || !model_.keeps_rewind_branch(h.parts, most)) {
            drop_pages(*p);
        } else {   // it stays paused whole; the pauses that made room for it did not count its bytes
            paused_.push_back(std::move(*p));
            trim_ram();
            trim_ssd();
        }
        if (!ok) {
            say("warning: resuming a paused conversation failed, so its prompt is read again: %s\n", err.c_str());
            h.forget();
            return 0;
        }
    }
    if (whole)
        return most;
    if (!model_.rewind(h.parts, most, err)) {
        say("warning: going back to token %lld of a conversation failed, so its prompt is read again: %s\n", (long long) most,
            err.c_str());
        h.forget();
        return 0;
    }
    const size_t differs = std::min(
        (size_t) (std::mismatch(h.live.begin(), h.live.end(), ids.begin(), ids.end()).first - h.live.begin()),
        strata::core::get_image_match_end(h.images, images));
    say("a conversation of %zu tokens goes back to token %lld (the new prompt differs from token %zu)\n",
        h.live.size(), (long long) most, differs);
    h.live.resize((size_t) most);
    h.gpu_tokens.shrink_to((uint64_t) most);
    for (const std::unique_ptr<PagedPart>& part : h.parts)
        part->truncate(most);
    return most;
}

bool PagedEngine::make_room(Held& h, int64_t tokens, std::string& err, std::optional<int64_t> priority) {
    const uint64_t before = h.gpu_tokens.get_used();
    while (!h.gpu_tokens.try_reserve((uint64_t) tokens)) {
        Held* victim = find_idle(&h);
        if (!victim && priority)
            victim = find_decoding_victim(&h, priority);
        if (!victim) {
            err = "the shared GPU conversation budget is " + std::to_string(settings_.tokens_max) + " tokens";
            return false;
        }
        pause_for_capacity(*victim);
    }
    const bool reuse = std::all_of(h.parts.begin(), h.parts.end(),
        [tokens](const auto& part) { return part->can_reserve_without_growth(tokens); });
    if (!reuse && !model_.wait_state(err)) {
        h.gpu_tokens.shrink_to(before);
        return false;
    }
    for (size_t k = 0; k < h.parts.size(); ++k) {
        const strata::core::OnDevice on(cards_[k].dev);
        const auto& pool = cards_[k].experts.pool();
        const uint64_t wanted = pool.pages_for(h.parts[k]->get_pool_tokens(tokens)) * pool.page_bytes();
        if (!reclaim_stale_gpu_state(cards_[k], wanted - std::min(wanted, h.parts[k]->bytes()), &h, err)) {
            h.gpu_tokens.shrink_to(before);
            return false;
        }
        while (!h.parts[k]->reserve(tokens, err)) {
            if (!model_.wait_state(err)) {
                h.gpu_tokens.shrink_to(before);
                return false;
            }
            Held* idle = find_idle(&h);
            if (idle == nullptr) {
                h.gpu_tokens.shrink_to(before);
                return false;
            }
            pause_or_forget(*idle);
        }
    }
    if (!publish_residency(err)) {
        h.gpu_tokens.shrink_to(before);
        return false;
    }
    return true;
}

bool PagedEngine::lend_prompt_buffers(int64_t tokens, const Held* keep, std::string& err) {
    const int64_t ceiling = settings_.prompt_chunk;
    if (ceiling <= 0)
        return true;
    if (!model_.wait_state(err))   // (a lend copies pages that the model's writes in flight may still change)
        return false;
    const int64_t step = kPromptChunkStep, smallest = std::min(ceiling, step);
    PromptRefusal refusal;
    for (int64_t chunk = std::min(ceiling, (tokens + step - 1) / step * step); chunk > 0;) {
        std::vector<PromptBuffers> need;
        uint64_t host = 0;
        bool any = false;
        refusal = {};
        for (const PagedCard& card : cards_) {
            const PromptBuffers& b = need.emplace_back(model_.get_prompt_buffers(card, chunk, tokens));
            host += b.host;
            any = any || b.device > 0 || b.host > 0;
            if (refusal.empty() && b.device > 0) {
                strata::core::LendRefusal kind{};
                std::string why = card.experts.why_not_lend(b.device, &kind);
                if (!why.empty())
                    refusal = PromptRefusal::of_card(card.id, std::move(why), kind);
            }
        }
        if (!any)
            return true;
        if (refusal.empty() && host > 0) {
            strata::core::LendRefusal kind{};
            std::string why = ram_.pages().why_not_lend(host, &kind);
            if (!why.empty())
                refusal = PromptRefusal::of_ram(std::move(why), kind);
        }
        if (refusal.empty() && try_lend_prompt(chunk, need, host, refusal, err))
            return true;
        if (!err.empty())
            return false;
        if (refusal.wants_room() && make_prompt_room(refusal, keep))
            continue;   // a conversation left that pool: the same chunk may fit now
        chunk = (chunk - 1) / step * step;   // nothing more to free, or room is not what the pool lacks
    }
    const PromptBuffers least = model_.get_prompt_buffers(cards_.front(), smallest, tokens);
    const auto gib = [](uint64_t bytes) { return (double) bytes / 1073741824.0; };
    char text[480];
    std::snprintf(text, sizeof text, "the pools cannot lend the prompt's buffers now, not even for chunks of %lld "
                  "tokens (%.2f GiB of %s's pool of %.2f GiB, %.2f GiB of the RAM's of %.2f GiB): %s: %s",
                  (long long) smallest, gib(least.device), cards_.front().id.c_str(),
                  gib(cards_.front().experts.pool().report().total.bytes), gib(least.host),
                  gib(ram_.pages().pool().report().total.bytes),
                  refusal.empty() ? "the lend" : refusal.pool.c_str(),
                  refusal.why.empty() ? "it was refused without a reason" : refusal.why.c_str());
    err = text;
    return false;
}

bool PagedEngine::make_prompt_room(const PromptRefusal& refusal, const Held* keep) {
    const auto say_room = [&](const char* what) {
        say("%s so that %s's pool can lend the prompt's buffers (%s)\n", what, refusal.pool.c_str(),
            refusal.why.c_str());
        return true;
    };
    if (refusal.is_ram)   // the conversation's pages of the RAM's pool go free once its state is in a file
        return move_down() && say_room("a paused conversation moved to the SSD");
    Held* idle = find_idle(keep);
    if (idle == nullptr)
        return false;
    pause_or_forget(*idle);
    return say_room("a conversation gave up its pages");
}

bool PagedEngine::try_lend_prompt(int64_t chunk, const std::vector<PromptBuffers>& need, uint64_t host,
                                  PromptRefusal& refusal, std::string& err) {
    const Clock::time_point t0 = Clock::now();
    std::vector<uint8_t*> device(cards_.size(), nullptr);
    uint8_t* ram = nullptr;
    uint32_t moved = 0, evicted = 0;
    const auto count = [&](const strata::core::PoolLend& lend) {
        moved += lend.experts_moved;
        evicted += lend.experts_evicted;
    };
    uint64_t lent = 0;
    prompt_lent_ = true;   // (from here give_back_prompt_buffers gives back what is lent)
    // the RAM's first, so that the experts the GPUs' lends copy back to RAM stay out of its lent run
    bool refused = false;
    if (host > 0) {
        strata::core::PoolLend lend;
        refused = (ram = ram_.lend(host, lend)) == nullptr;
        if (refused)
            refusal = PromptRefusal::of_ram(lend.refusal, lend.kind);
        count(lend);
    }
    const int64_t copied_before = copied_back_;
    const double copy_ms_before = copy_back_ms_;
    for (PagedCard& card : cards_) {
        if (refused || need[card.index].device == 0)
            continue;
        const strata::core::OnDevice on(card.dev);
        strata::core::PoolLend lend;
        lending_ = true;
        device[card.index] = card.experts.lend(need[card.index].device, lend);
        lending_ = false;
        count(lend);
        lent += need[card.index].device;
        for (const std::unique_ptr<Held>& h : held_)   // a lend moved these conversations' blocks
            if (PagedPart& part = *h->parts[card.index];
                part.is_ready() && std::find(lend.moved.begin(), lend.moved.end(), part.id()) != lend.moved.end() &&
                !part.refresh(err))
                return false;
        refused = device[card.index] == nullptr;
        if (refused)
            refusal = PromptRefusal::of_card(card.id, lend.refusal, lend.kind);
    }
    if (refused)
        give_back_prompt_buffers();
    if (!publish_residency(err) || refused)
        return false;
    uint64_t at = 0;
    for (const PagedCard& card : cards_) {
        const strata::core::OnDevice on(card.dev);
        if (!model_.lay_out_prompt(card, chunk, device[card.index], need[card.index].host > 0 ? ram + at : nullptr,
                                   err))
            return false;
        at += need[card.index].host;
    }
    say("the pools lent %.2f GiB of VRAM and %.2f GiB of RAM to the prompt path for chunks of %lld tokens in %.0f ms "
        "(%u experts moved, %u evicted; %lld copied back to RAM in %.1f ms)\n", (double) lent / 1073741824.0,
        (double) host / 1073741824.0, (long long) chunk, get_ms_since(t0), moved, evicted,
        (long long) (copied_back_ - copied_before), copy_back_ms_ - copy_ms_before);
    return true;
}

void PagedEngine::give_back_prompt_buffers() {
    if (!prompt_lent_)
        return;
    prompt_lent_ = false;
    // (the drafter may still read the prompt path's rows on its own stream)
    if (std::string err; !model_.wait_state(err))
        say("error: before the prompt's buffers go back: %s\n", err.c_str());
    for (PagedCard& card : cards_) {
        const strata::core::OnDevice on(card.dev);
        if (std::string err; !model_.lay_out_prompt(card, 0, nullptr, nullptr, err))
            say("error: the prompt path of %s: %s\n", card.id.c_str(), err.c_str());
        card.experts.give_back();
    }
    ram_.give_back();
    if ((!filling_since_ || refilling_) && is_fill_wanted()) {   // the experts the lend evicted come back between steps
        filling_since_ = Clock::now();
        refilling_ = true;
    }
}

Held* PagedEngine::find_decoding_victim(const Held* keep, std::optional<int64_t> priority) {
    Held* victim = nullptr;
    for (const auto& h : held_)
        if (h.get() != keep && h.get() != reading_ && h->decoding && h->position >= 0 &&
            (!priority || h->dec.priority < *priority) &&
            (!victim || h->dec.priority < victim->dec.priority ||
             (h->dec.priority == victim->dec.priority && h->used > victim->used)))
            victim = h.get();
    return victim;
}

void PagedEngine::pause_for_capacity(Held& h) {
    if (h.decoding)
        end_preempted((size_t) h.position);
    pause_or_forget(h);
}

Held* PagedEngine::find_idle(const Held* keep, const std::function<bool(const Held&)>& can_go) const {
    Held* idle = nullptr;
    for (const std::unique_ptr<Held>& x : held_)
        if (x.get() != keep && x.get() != reading_ && !x->decoding && x->is_resident() && (!can_go || can_go(*x)) &&
            (idle == nullptr || std::pair{!x->live.empty(), x->get_yield_order()} <
                                std::pair{!idle->live.empty(), idle->get_yield_order()}))
            idle = x.get();
    return idle;
}

void PagedEngine::pause_or_forget(Held& h) {
    std::string err;
    if (!h.live.empty() && pause(h, err))
        return;
    if (!err.empty())
        say("warning: pausing a conversation failed, so it is forgotten: %s\n", err.c_str());
    h.release();
}

bool PagedEngine::init_pages(Held& h, std::string& err, std::optional<int64_t> priority) {
    if (!h.is_resident() && !trim_gpu_conversations((int) settings_.vram_conversations - 1, &h, priority)) {
        err = "the GPU conversation limit is occupied by active requests";
        return false;
    }
    for (PagedCard& card : cards_) {
        PagedPart& part = *h.parts[card.index];
        if (part.is_ready())   // an earlier call failed on a later card
            continue;
        const auto& pool = card.experts.pool();
        if (!reclaim_stale_gpu_state(card, pool.pages_for(0) * pool.page_bytes(), &h, err)) {
            return false;
        }
        const strata::core::OnDevice on(card.dev);
        if (!part.init(card.experts.pool(), (strata::core::ConversationId) h.session + 1, err)) {
            h.release();
            return false;
        }
    }
    return true;
}

bool PagedEngine::pause(Held& h, std::string& err, bool ram_only) {
    const Clock::time_point t0 = Clock::now();
    Paused p;
    p.serial = ++serial_;
    p.priority = h.dec.priority;
    p.used = h.used;
    p.policy = h.policy;
    p.head.live = h.live;
    p.head.last_tokens_at = h.last_tokens_at;
    p.head.images = h.images;
    p.head.points = model_.get_rewind_points(h.parts);
    if (!model_.save_state(h.parts, p.head.state, err))
        return false;
    strata::core::PagePool& ram = ram_.pages().pool();
    const int64_t tokens = h.parts[0]->get_pool_tokens((int64_t) h.live.size());
    p.bytes = ram.pages_for(tokens) * ram.page_bytes() + p.head.state.capacity();
    const uint64_t budget = ram_only ? UINT64_MAX : get_ram_pause_budget();
    while (p.bytes <= budget && get_paused_bytes(true) + p.bytes > budget)
        if (!move_down())
            break;
    const bool in_ram = get_paused_bytes(true) + p.bytes <= budget && ram.grow_conversation(p.serial, tokens).empty();
    if (in_ram) {
        ram.set_conversation_label(p.serial, "Paused conversation " + std::to_string(p.serial));
        ram.set_paused(p.serial, true);
    } else if (ram_only) {
        err = "the RAM's pool has no room for a conversation of " + std::to_string(h.live.size()) + " tokens";
        return false;
    } else {   // the file takes every block the cards' pools gave the conversation
        p.file = get_pause_file(p.serial);
        p.head.cut = get_cut();
        p.bytes = h.get_bytes();
    }
    bool ok = true;
    for (size_t k = 0; in_ram && ok && k < h.parts.size(); ++k) {
        const PagedCard& card = cards_[k];
        const strata::core::OnDevice on(card.dev);
        ok = strata::core::copy_conversation(card.experts.pool(), h.parts[k]->id(), ram, p.serial, err,
                                             model_.get_gpu_span(card), model_.get_ram_span(card.lb, card.le));
    }
    ok = in_ram ? ok : save_pause_file(p, p.file, get_gpu_sections(h), err);
    if (!ok) {
        drop_pages(p);
        return false;
    }
    for (size_t k = 0; k < h.parts.size(); ++k)
        strata::core::count_gpu_traffic(cards_[k].dev, 0, h.parts[k]->bytes());
    if (!in_ram) {
        p.bytes = std::filesystem::file_size(p.file);
        std::vector<uint8_t>().swap(p.head.state);
    }
    say("a conversation of %zu tokens is paused %s (%.0f MiB in %.0f ms)\n", h.live.size(),
        p.file.empty() ? "in RAM" : "on the SSD", (double) p.bytes / 1048576.0, get_ms_since(t0));
    h.release();
    paused_.push_back(std::move(p));
    trim_ssd();
    return true;
}

bool PagedEngine::resume(const Paused& p, Held& h, int64_t tokens, std::string& err,
                         std::optional<int64_t> priority) {
    const Clock::time_point t0 = Clock::now();
    const std::vector<int32_t>& live = p.head.live;
    // the copies below take as many first blocks as `h` holds
    if ((!h.has_pages() && !init_pages(h, err, priority)) || !make_room(h, tokens, err, priority))
        return false;
    strata::core::PagePool& ram = ram_.pages().pool();
    strata::core::PauseStream file;
    strata::core::PauseHeader saved;
    if (!p.file.empty() &&
        (!find_identity(err) || open_pause_file(p.file, *identity_, (uint64_t) facts_.context, file, saved, err) !=
                                    strata::core::SessionError::none))
        return false;
    // sections of cards at another cut come together in the RAM's pool, whose layout has every layer
    const bool through_ram = !p.file.empty() && p.head.cut != get_cut();
    if (through_ram) {
        const int64_t whole = h.parts[0]->get_pool_tokens((int64_t) live.size());   // (sections are read whole)
        if (const std::string why = ram.grow_conversation(p.serial, whole); !why.empty()) {
            err = "the RAM's pool has no room for a conversation paused before the layer cut moved: " + why;
            return false;
        }
        for (size_t k = 0; k <= p.head.cut.size(); ++k) {
            const auto [lb, le] = get_card_layers(p.head.cut, k, facts_.n_layers);
            if (!strata::core::read_conversation_section(file.get(), ram, p.serial, err, model_.get_ram_span(lb, le))) {
                ram.remove_conversation(p.serial);
                return false;
            }
        }
    }
    bool ok = true;
    for (size_t k = 0; ok && k < h.parts.size(); ++k) {
        const PagedCard& card = cards_[k];
        const strata::core::ConversationId id = h.parts[k]->id();
        const strata::core::OnDevice on(card.dev);
        ok = p.file.empty() || through_ram
                 ? strata::core::copy_conversation(ram, p.serial, card.experts.pool(), id, err,
                                                   model_.get_ram_span(card.lb, card.le), model_.get_gpu_span(card))
                 : strata::core::read_conversation_section(file.get(), card.experts.pool(), id, err,
                                                           model_.get_gpu_span(card));
        strata::core::count_gpu_traffic(card.dev, ok ? h.parts[k]->bytes() : 0, 0);
    }
    if (through_ram)
        ram.remove_conversation(p.serial);
    if (!ok || !model_.restore_state(p.file.empty() ? p.head.state : saved.state, h.parts, live, tokens, err))
        return false;
    h.policy = p.policy;
    h.live = live;
    h.last_tokens_at = p.head.last_tokens_at;
    h.images = p.head.images;
    say("a conversation of %zu tokens is back from %s (%.0f ms)\n", live.size(), p.file.empty() ? "RAM" : "the SSD",
        get_ms_since(t0));
    return true;
}

bool PagedEngine::move_down() {
    const auto p = find_lowest(true);
    if (p == paused_.end())
        return false;
    move_to_ssd(p);
    return true;
}

bool PagedEngine::move_to_ssd(std::vector<Paused>::iterator p) {
    std::string err;
    const std::string file = get_pause_file(p->serial);
    p->head.cut = get_cut();
    const bool ok = save_pause_file(*p, file, get_ram_sections(p->serial), err);
    drop_pages(*p);   // (the RAM's pool's: p->file is empty yet)
    if (ok) {
        p->file = file;
        p->bytes = std::filesystem::file_size(file);
        std::vector<uint8_t>().swap(p->head.state);
        trim_ssd();
        return true;
    }
    say("warning: moving a paused conversation to the SSD failed, so it is forgotten: %s\n", err.c_str());
    paused_.erase(p);
    return false;
}

void PagedEngine::trim_ram() {
    while (get_paused_bytes(true) > get_ram_pause_budget() && move_down()) {
    }
}

void PagedEngine::trim_ssd() {
    const uint64_t budget = (uint64_t) settings_.ssd_pause_mib << 20;
    while (!unusable_.empty() && get_ssd_pause_bytes() > budget) {
        const UnusablePauseFile& f = unusable_.front();
        std::error_code ec;
        std::filesystem::remove(f.path, ec);
        say("the unusable pause file %s %s (--ssd-pause-mib %lld)\n", f.path.c_str(),
            ec ? ("cannot be deleted, so it no longer counts: " + ec.message()).c_str() : "is deleted",
            (long long) settings_.ssd_pause_mib);
        unusable_.erase(unusable_.begin());
    }
    while (get_paused_bytes(false) > budget) {
        const auto p = find_lowest(false);
        say("a paused conversation of %zu tokens is forgotten (--ssd-pause-mib %lld)\n", p->head.live.size(),
            (long long) settings_.ssd_pause_mib);
        drop_pages(*p);
        paused_.erase(p);
    }
}

void PagedEngine::drop_pages(const Paused& p) {
    std::error_code ec;
    if (p.file.empty())
        ram_.pages().pool().remove_conversation(p.serial);
    else
        std::filesystem::remove(p.file, ec);
}

uint64_t PagedEngine::get_paused_bytes(bool in_ram) const {
    uint64_t bytes = 0;
    for (const Paused& p : paused_)
        if (p.file.empty() == in_ram)
            bytes += p.bytes;
    return bytes;
}

uint64_t PagedEngine::get_ssd_pause_bytes() const {
    uint64_t bytes = get_paused_bytes(false);
    for (const UnusablePauseFile& f : unusable_)
        bytes += f.bytes;
    return bytes;
}

uint64_t PagedEngine::get_ram_pause_budget() const {
    const strata::core::PagePool& ram = ram_.pages().pool();
    if (ram_placed_)
        return 0;
    // the prompt path borrows its host buffers from the pool's top, and open_ram_pool makes every chunk large
    // enough to hold them, so the paused conversations may have everything below the top chunk
    const uint64_t total = ram.report().total.bytes, below_top = total - std::min(total, ram.chunk_bytes());
    return std::min(ram.pages_for(settings_.tokens_max) * ram.page_bytes(), below_top);
}

std::string PagedEngine::get_pause_file(uint64_t serial) const {
    return pause_prefix_ + std::to_string(serial) + ".bin";
}

std::vector<strata::core::PauseSection> PagedEngine::get_gpu_sections(const Held& h) const {
    std::vector<strata::core::PauseSection> sections;
    for (const PagedCard& card : cards_)
        sections.push_back({&card.experts.pool(), h.parts[card.index]->id(), model_.get_gpu_span(card), card.dev});
    return sections;
}

std::vector<strata::core::PauseSection> PagedEngine::get_ram_sections(uint64_t serial) const {
    std::vector<strata::core::PauseSection> sections;
    for (const PagedCard& card : cards_)
        sections.push_back({&ram_.pages().pool(), serial, model_.get_ram_span(card.lb, card.le)});
    return sections;
}

bool PagedEngine::save_pause_file(const Paused& p, const std::string& path,
                                  const std::vector<strata::core::PauseSection>& sections, std::string& err) {
    return find_identity(err) && strata::core::write_pause_file(path, *identity_, p.head, sections, err);
}

std::vector<Paused>::iterator PagedEngine::find_lowest(bool in_ram) {
    auto lowest = paused_.end();
    for (auto p = paused_.begin(); p != paused_.end(); ++p)
        if (p->file.empty() == in_ram &&
            (lowest == paused_.end() ||
             std::make_pair(p->priority, p->used) < std::make_pair(lowest->priority, lowest->used)))
            lowest = p;
    return lowest;
}

bool PagedEngine::adapt_experts() {
    bool landed = false;
    for (PagedCard& card : cards_) {
        landed = landed || card.experts.is_landing();
        if (!land_moves(card, false))
            return false;
    }
    if (std::string err; landed && !publish_residency(err)) {
        print_error_or_exit(err);
        return false;
    }
    std::vector<float>& usage = model_.get_usage();
    if (usage.empty() || pinned_)
        return true;
    std::vector<int32_t>& residency = model_.get_residency();
    const int64_t n_expert = facts_.n_expert;
    // a card whose layers' experts are all on a GPU (its own or a lender's) has nothing to bring in, however free
    // its pool; choose_expert_swaps passes over the lent ones too
    const auto lacks_experts = [&](const PagedCard& card) {
        for (int64_t i = card.lb * n_expert; i < card.le * n_expert; ++i)
            if (residency[(size_t) i] < 0 && !is_lent(i / n_expert, i % n_expert))
                return true;
        return false;
    };
    const bool roomy = std::any_of(cards_.begin(), cards_.end(), [&](const PagedCard& card) {
        const strata::core::PagePool& pool = card.experts.pool();
        const uint64_t free = pool.report().free.pages, kept = pool.pages_for(settings_.tokens_min);
        return (free - std::min(free, kept)) * pool.page_bytes() > kEveryStepFreeBytes && lacks_experts(card);
    });
    if (steps_ - adapted_at_ < (roomy ? 1 : facts_.adapt_every))
        return true;
    const Clock::time_point t0 = Clock::now();
    seen_.resize(usage.size(), 0.0f);
    for (size_t i = 0; i < usage.size(); ++i)
        if (PagedCard* const holder = usage[i] > seen_[i] ? find_holder(i, residency) : nullptr)
            holder->experts.note_use({(int32_t) (i / (size_t) n_expert), (int32_t) (i % (size_t) n_expert)});
    const std::vector<strata::core::ExpertSwap> swaps = strata::core::choose_expert_swaps(
        usage, residency, (int64_t) (usage.size() / (size_t) n_expert), n_expert, facts_.adapt_min_gain,
        [this](int64_t l, int32_t e) { return is_lent(l, e); }, true);
    const int moved = move_experts(swaps, facts_.adapt_swaps, "moving an expert into the GPU's pool: ");
    if (moved < 0)
        return false;
    std::string err;
    add_routed_since_seen();
    const float decay = (float) std::pow(settings_.popularity_decay, (double) (steps_ - adapted_at_));
    adapted_at_ = steps_;
    for (float& u : usage)
        u *= decay;
    seen_ = usage;
    if (!publish_residency(err)) {
        print_error_or_exit(err);
        return false;
    }
    swapped_ += moved;
    adapt_ms_ += get_ms_since(t0);
    return true;
}

void PagedEngine::add_routed_since_seen() {
    const std::vector<float>& usage = model_.get_usage();
    std::vector<float>& routed = model_.routed_since_start;
    for (size_t i = 0; i < routed.size() && i < usage.size() && i < seen_.size(); ++i)
        routed[i] += std::max(0.0f, usage[i] - seen_[i]);
}

int PagedEngine::move_experts(const std::vector<strata::core::ExpertSwap>& swaps, int most, const char* what) {
    if (swaps.empty() || most <= 0)
        return 0;
    std::string err;
    int moved = 0;
    if (!settings_.adapt_overlap) {
        for (size_t i = 0; i < swaps.size() && moved < most; ++i) {
            const strata::core::ExpertSwap& s = swaps[i];
            PagedCard& card = get_card_of(s.layer);
            // the holding card's device current: the eviction's copy-back (hooks_.leaving) reads its pages
            const strata::core::OnDevice on(card.dev);
            const int got = card.experts.replace({s.layer, s.out}, {s.layer, s.in}, err);
            if (got < 0) {
                print_error_or_exit(what + err);
                return -1;
            }
            moved += got;
        }
        return moved;
    }
    // RAM reuse can inspect every stream from a worker thread once the first copy has been queued.
    for (const PagedCard& card : cards_) {
        const strata::core::OnDevice on(card.dev);
        void*& stream = move_streams_[card.index];
        if (stream == nullptr && (stream = strata::core::gpu_stream_create()) == nullptr) {
            print_error_or_exit(std::string(what) + "no stream for " + card.id + "'s moves");
            return -1;
        }
    }
    std::vector<std::vector<strata::core::ExpertPages::Claim>> claims(cards_.size());
    leaving_.emplace();
    for (size_t i = 0; i < swaps.size() && moved < most; ++i) {
        const strata::core::ExpertSwap& s = swaps[i];
        PagedCard& card = get_card_of(s.layer);
        moved += card.experts.claim({s.layer, s.out}, {s.layer, s.in}, claims[card.index]) ? 1 : 0;
    }
    const Clock::time_point t0 = Clock::now();
    for (const PagedCard& card : cards_) {   // the copies back run first on the card's move stream, before H2D overwrites
        std::vector<strata::core::RamExperts::Leaving> leaving;
        for (const auto& [l, at] : *leaving_)
            if (at == card.index)
                leaving.push_back(l);
        if (leaving.empty())
            continue;
        const strata::core::OnDevice on(card.dev);
        std::vector<bool> copied;
        // Advance before queuing so a worker reading d2h_pending_ after keep_copies unlocks always syncs this copy.
        ram_move_gen_.fetch_add(1, std::memory_order_acq_rel);
        const int n_copied = ram_.keep_copies(leaving, model_.get_usage(), &copied, move_streams_[card.index]);
        copied_back_ += n_copied;
        for (size_t i = 0; i < leaving.size(); ++i)
            if (copied[i])
                strata::core::count_gpu_traffic(card.dev, 0, facts_.expert_bytes[(size_t) leaving[i].key.layer]);
    }
    leaving_.reset();
    copy_back_ms_ += get_ms_since(t0);
    if (!publish_residency(err)) {   // (the experts that left, before anything overwrites them)
        wait_ram_readers();
        ram_.clear_pending_moves();
        print_error_or_exit(err);
        return -1;
    }
    for (PagedCard& card : cards_) {
        if (claims[card.index].empty())
            continue;
        const strata::core::OnDevice on(card.dev);
        if (card.experts.land(claims[card.index], err, true) < 0) {
            wait_ram_readers();
            ram_.clear_pending_moves();
            print_error_or_exit(what + err);
            return -1;
        }
        // Lands the copies that ended already.  Under WDDM, its stream query also submits the copies, which otherwise
        // wait in the driver's buffer until a driver call.
        if (!land_moves(card, false))
            return -1;
    }
    return moved;
}

bool PagedEngine::land_moves(PagedCard& card, bool wait) {
    if (!card.experts.is_landing())
        return true;
    const strata::core::OnDevice on(card.dev);
    void* const stream = move_streams_[card.index];
    const int done = wait ? (strata::core::gpu_stream_synchronize(stream) ? 1 : -1)
                          : strata::core::gpu_stream_query(stream);
    if (done < 0) {
        print_error_or_exit("copying experts into " + card.id + "'s pool failed");
        return false;
    }
    if (done == 0)
        return true;
    card.experts.finish_landing();
    if (std::none_of(cards_.begin(), cards_.end(), [](const PagedCard& c) { return c.experts.is_landing(); })) {
        {
            const std::lock_guard<std::mutex> lock(wait_ram_mu_);
            const uint64_t gen = ram_move_gen_.load(std::memory_order_acquire);
            if (ram_move_synced_.load(std::memory_order_relaxed) < gen)
                ram_move_synced_.store(gen, std::memory_order_release);
        }
        ram_.clear_pending_moves();
    }
    return true;
}

void PagedEngine::wait_ram_readers() {
    const uint64_t need = ram_move_gen_.load(std::memory_order_acquire);
    if (ram_move_synced_.load(std::memory_order_acquire) >= need)
        return;
    const std::lock_guard<std::mutex> lock(wait_ram_mu_);
    const uint64_t target = ram_move_gen_.load(std::memory_order_acquire);
    if (ram_move_synced_.load(std::memory_order_acquire) >= target)
        return;
    for (const PagedCard& card : cards_)
        if (void* const stream = move_streams_[card.index]) {
            const strata::core::OnDevice on(card.dev);
            (void) strata::core::gpu_stream_synchronize(stream);   // (a failure shows at land_moves)
        }
    ram_move_synced_.store(target, std::memory_order_release);
}

bool PagedEngine::fill_experts() {
    uint64_t wait_ms = 0;
    if (fill_round(wait_ms) < 0)
        return false;
    if (wait_ms > 0)
        input_.wait_for_line(std::chrono::milliseconds(wait_ms), [] { return false; });
    return true;
}

bool PagedEngine::finish_fill() {
    int loaded = 1;
    for (uint64_t wait_ms = 0; filling_since_ && loaded > 0;)
        loaded = fill_round(wait_ms);
    return loaded >= 0;
}

bool PagedEngine::admit_claims() {
    if (room_ == nullptr)
        return true;
    const Clock::time_point t0 = Clock::now();
    const std::vector<int32_t>& residency = model_.get_residency();
    std::string err;
    for (const strata::core::ExpertKey key : room_->take_claims()) {
        // (an expert lent to another card stays there; one in the pool came in after its claim; EXPERT_PLACE's
        // pools take none)
        if (residency[(size_t) (key.layer * facts_.n_expert + key.expert)] >= 0 || is_lent(key.layer, key.expert) ||
            pinned_)
            continue;
        PagedCard& card = get_card_of(key.layer);
        const int got = card.experts.replace({-1, -1}, key, err);
        if (got < 0) {
            print_error_or_exit("bringing an expert into the GPU's pool: " + err);
            return false;
        }
        if (got == 0 && !card.experts.may_admit(key))
            room_->refuse(key);
        swapped_ += got;
    }
    if (!publish_residency(err)) {
        print_error_or_exit(err);
        return false;
    }
    update_room();
    adapt_ms_ += get_ms_since(t0);
    return true;
}

void PagedEngine::update_room() {
    for (const PagedCard& card : cards_) {
        const strata::core::PagePool& pool = card.experts.pool();
        uint64_t room = 0, places = 0;
        uint32_t counted = 0;   // (the expert size `places` counts: a card's layers mostly share one)
        for (int64_t l = card.lb; l < std::min(card.le, facts_.n_layers); ++l) {
            if (const uint32_t pages = card.experts.get_expert_pages(l); pages != counted) {
                counted = pages;
                places = pool.count_expert_places(pages, (uint64_t) std::max(card.refill_batch, 0));
            }
            room_->set_layer(l, (int) card.index, places > 0 ? counted : 0);
            room = std::max(room, places * counted);
        }
        room_->set_pool_room((int) card.index, pinned_ ? 0 : room);
    }
}

int PagedEngine::fill_round(uint64_t& wait_ms) {
    std::string err;
    wait_ms = 0;
    int loaded = 0;
    for (PagedCard& card : cards_) {
        uint64_t card_wait_ms = 0;
        const int got = card.experts.is_refill_wanted() ? card.experts.refill(card.refill_batch, card_wait_ms, err) : 0;
        loaded = got < 0 ? -1 : loaded + got;
        if (card_wait_ms > 0 && (wait_ms == 0 || card_wait_ms < wait_ms))
            wait_ms = card_wait_ms;
        if (loaded < 0)
            break;
    }
    if (!gpus_filled_ &&
        std::none_of(cards_.begin(), cards_.end(), [](const auto& card) { return card.experts.is_refill_wanted(); })) {
        const std::vector<int32_t>& residency = model_.get_residency();
        if (!ram_placed_)
            ram_.pages().stop_wanting_if([&](strata::core::ExpertKey k) {
                return residency[(size_t) (k.layer * facts_.n_expert + k.expert)] >= 0;
            });
        gpus_filled_ = true;
    }
    if (loaded == 0 && gpus_filled_ && ram_.pages().is_refill_wanted()) {   // the GPUs' first: hotter experts
        uint64_t ram_wait_ms = 0;
        loaded = ram_.refill(kRefillBatch, ram_wait_ms, err);
        if (ram_wait_ms > 0 && (wait_ms == 0 || ram_wait_ms < wait_ms))
            wait_ms = ram_wait_ms;
    }
    if (loaded < 0 || !publish_residency(err)) {
        say("error: filling the expert pools: %s\n", err.c_str());
        return -1;
    }
    if (!is_fill_wanted()) {
        say(refilling_ ? "the experts a prompt's buffers evicted are back after %.0f ms\n"
                       : "experts loaded after READY in %.0f ms\n", get_ms_since(*filling_since_));
        filling_since_.reset();
        refilling_ = false;
    }
    start_fill_loaded_ += (uint64_t) std::max(loaded, 0);
    say_fill_status(true);
    return loaded;
}

bool PagedEngine::copy_experts(const PagedCard& card, const strata::core::ExpertKey* keys, const int32_t* slots,
                               size_t n, void* stream, std::string& err) {
    std::vector<uint64_t> bytes(n);
    for (size_t i = 0; i < n; ++i)
        bytes[i] = card.experts.get_expert_bytes(keys[i].layer);
    const bool loaded = ram_.use_blobs(keys, bytes.data(), n, [&](const uint8_t* const* from) {
        const strata::core::OnDevice on(card.dev);
        bool ok = true;
        for (size_t i = 0; i < n && ok; ++i) {
            ok = stream == nullptr
                ? strata::core::gpu_copy(card.experts.get_slot_address(slots[i]), from[i], (size_t) bytes[i])
                : strata::core::gpu_copy_2d_async(card.experts.get_slot_address(slots[i]), 0, from[i], 0,
                                                  (size_t) bytes[i], 1, stream);
            if (ok)
                strata::core::count_gpu_traffic(card.dev, bytes[i], 0, 1);
            else
                err = "copying layer " + std::to_string(keys[i].layer) + " expert " +
                      std::to_string(keys[i].expert) + " to " + card.id + " failed";
        }
        // Async copies keep RAM pool pages and gpu_staging_ live via ram_move_gen_ / RamExperts::before_reuse_.
        if (stream != nullptr && !ok)
            (void) strata::core::gpu_stream_synchronize(stream);
        if (stream != nullptr && ok)
            ram_move_gen_.fetch_add(1, std::memory_order_acq_rel);
        return ok;
    });
    if (!loaded && err.empty())
        err = "reading " + std::to_string(n) + " experts for " + card.id + " failed";
    return loaded;
}

bool PagedEngine::is_fill_wanted() const {
    return ram_.pages().is_refill_wanted() ||
           std::any_of(cards_.begin(), cards_.end(), [](const auto& card) { return card.experts.is_refill_wanted(); });
}

uint64_t PagedEngine::count_fill_experts() const {
    const auto count = [](const strata::core::ExpertPages& pages) {
        return std::min<uint64_t>(pages.get_missing_count(), (uint64_t) pages.count_fitting(pages.get_ranking()));
    };
    uint64_t n = count(ram_.pages());
    for (const PagedCard& card : cards_)
        n += count(card.experts);
    return n;
}

void PagedEngine::say_fill_status(bool is_progress) {
    if (start_fill_experts_ == 0)
        return;
    if (!filling_since_) {
        say_status("");
        start_fill_experts_ = 0;
        return;
    }
    const uint64_t percent = std::min<uint64_t>(start_fill_loaded_ * 100 / start_fill_experts_, 99);
    say_status("Loading the experts in the background: " + std::to_string(percent) + "%", is_progress);
}

bool PagedEngine::publish_residency(std::string& err) {
    const bool ram_read = is_ram_read();
    ram_.keep_places(ram_read);
    if (ram_read && !ram_placed_)
        ram_.admit_staged();
    if (!ram_read && !host_at_.empty()) {
        host_at_.clear();
        residency_changed_ = true;
    }
    if (ram_read && (residency_changed_ || host_at_.empty() || ram_.get_places_version() != host_places_)) {
        const std::vector<int32_t>& residency = model_.get_residency();
        host_at_.assign((size_t) (facts_.n_layers * facts_.n_expert), nullptr);
        for (size_t i = 0; i < host_at_.size(); ++i)
            if (residency[i] < 0)
                host_at_[i] = ram_.device_alias((int64_t) i / facts_.n_expert, (int64_t) i % facts_.n_expert);
        host_places_ = ram_.get_places_version();
        residency_changed_ = true;
    }
    if (!residency_changed_)
        return true;
    for (const PagedCard& card : cards_)
        if (!model_.publish_residency(card, host_at_, err))
            return false;
    residency_changed_ = false;
    return true;
}

void PagedEngine::poll_cancellations() {
    for (const auto& h : held_)
        if (h->decoding)
            h->dec.stop |= input_.is_cancel_requested(h->request_id);
}

bool PagedEngine::is_decoding() const {
    return std::any_of(held_.begin(), held_.end(), [](const std::unique_ptr<Held>& h) { return h->decoding; });
}

std::vector<strata::core::HeldConversation> PagedEngine::list_conversations() const {
    std::vector<strata::core::HeldConversation> list;
    for (size_t i = 0; i < at_.size(); ++i) {
        const size_t place = i;
        const Held& h = get_held(place);
        if (h.live.empty() && !h.decoding && &h != reading_)
            continue;
        strata::core::HeldConversation c;
        c.id = "conversation" + std::to_string(h.session);
        c.state = &h == reading_ ? "reading" : h.decoding ? "decoding" : h.live.empty() ? "empty" : "holding";
        c.ids = h.live.data();
        c.n = h.live.size();
        c.capacity = (uint64_t) settings_.conversation_context;
        c.bytes = c.used = h.get_bytes();
        c.last_tokens_at = h.last_tokens_at;
        list.push_back(c);
    }
    for (const Paused& p : paused_) {
        strata::core::HeldConversation c;
        c.id = "parked" + std::to_string(p.serial);
        c.place = p.file.empty() ? "ram" : "disk";
        c.state = "parked";
        c.ids = p.head.live.data();
        c.n = c.capacity = p.head.live.size();
        c.bytes = c.used = p.bytes;
        c.last_tokens_at = p.head.last_tokens_at;
        list.push_back(c);
    }
    return list;
}

void PagedEngine::send_live_stats(std::stop_token stop) const {
    const Clock::time_point t0 = Clock::now();
    std::mutex mu;
    std::condition_variable_any tick;
    std::unique_lock lock(mu);
    while (!tick.wait_for(lock, stop, std::chrono::seconds(1), [&] { return stop.stop_requested(); })) {
        print_response("STATS {\"seconds\":%.3f,\"gpus\":[", get_ms_since(t0) / 1000.0);   // a line ends at its "\n"
        bool first = true;
        for (size_t k = 0; k < cards_.size(); ++k) {
            if (std::any_of(cards_.begin(), cards_.begin() + k,
                            [&](const PagedCard& c) { return c.dev == cards_[k].dev; }))
                continue;
            const strata::core::GpuTraffic t = strata::core::get_gpu_traffic(cards_[k].dev);
            print_response("%s{\"id\":\"%s\",\"to_gpu\":%llu,\"from_gpu\":%llu,\"experts\":%llu}", first ? "" : ",",
                           cards_[k].id.c_str(), (unsigned long long) t.to_gpu, (unsigned long long) t.from_gpu,
                           (unsigned long long) t.experts);
            first = false;
        }
        const LiveTotals& t = totals_;
        const strata::kernels::RoutingCounts r = strata::kernels::get_routing_counts();
        print_response("],\"decode\":{\"steps\":%lld,\"rows\":%lld,\"conversations\":%lld,\"routed_rows\":%lld,"
                       "\"routings\":%lld,\"experts\":%lld,\"cpu_experts\":%lld,\"guesses\":%lld,\"kept\":%lld,"
                       "\"guess_room\":%lld},"
                       "\"prefill\":{\"tokens\":%lld,\"ms\":%.3f}}\n",
                       (long long) t.steps.load(), (long long) t.rows.load(), (long long) t.conversations.load(),
                       (long long) t.rows.load(),   // routed_rows: for Monitors that know older engines
                       (long long) r.routings, (long long) r.experts, (long long) t.cpu_experts.load(),
                       (long long) t.guesses.load(), (long long) t.kept.load(), (long long) t.guess_room.load(),
                       (long long) t.prompt_tokens.load(),
                       (double) t.prompt_us.load() / 1000.0);
    }
}

strata::serve::MemoryReport PagedEngine::describe_memory() const {
    const strata::core::PagePoolReport rr = ram_.pages().pool().report();
    strata::serve::MemoryReport report;
    report.experts_loaded = !filling_since_;
    report.experts_pending = filling_since_ ? ram_.pages().get_missing_count() : 0;
    report.pause_directory = std::filesystem::absolute(pause_prefix_).parent_path().string();
    for (const PagedCard& card : cards_) {
        const strata::core::PagePoolReport r = card.experts.pool().report();
        strata::serve::Memory& gpu = report.at(card.id);
        strata::core::read_reported_gpu_memory(card.dev, gpu.name, gpu.total, gpu.shared, gpu.free, gpu.unified,
                                               gpu.share);
        gpu.add_blocks(card.experts.pool().get_memory_blocks());
        gpu.add_blocks(strata::core::get_memory_manager().get_blocks(card.id));
        gpu.pool_pages = r.total.pages;
        gpu.allocated_pages = r.allocated.pages;
        gpu.fragmented_pages = r.fragmented.pages;
        gpu.setting_weights = get_card_weight_bytes(card);
        gpu.setting = r.total.bytes + gpu.setting_weights;
        gpu.smallest = get_smallest_gpu(card, settings_.tokens_min) + gpu.setting_weights;
        gpu.largest = get_largest_gpu(card, settings_.vram_reserve_mib) + gpu.setting_weights;
        gpu.pool_shared = r.outside.bytes;
        gpu.dedicated_full = card.index < dedicated_full_.size() && dedicated_full_[card.index];
        gpu.kept_free = settings_.get_vram_reserve_bytes();
        if (has_found_share_end(card.dev))
            gpu.dedicated_room = get_dedicated_room(card.dev);
        gpu.traffic = card.experts.traffic().get_counts();
        report.experts_pending += filling_since_ ? card.experts.get_missing_count() : 0;
    }
    strata::serve::Memory& ram = report.at("ram");
    ram.add_blocks(ram_.pages().pool().get_memory_blocks());
    ram.add_blocks(strata::core::get_memory_manager().get_blocks("ram"));
    for (size_t i = 0; i < at_.size(); ++i) {
        const auto& h = get_held(i);
        const std::string id = "conversation" + std::to_string(h.session);
        ram.add_blocks({{{"Checkpoints", "Host checkpoints", "Conversation " + id},
                         model_.get_host_state_bytes(h.parts)}});
    }
    for (const auto& p : paused_)
        ram.add_blocks({{{"Checkpoints", "Host checkpoints", "Paused conversation " + std::to_string(p.serial)},
                         strata::core::get_owned_vector_bytes(p.head.state)}});
    ram.paused_budget = get_ram_pause_budget();
    ram.pool_pages = rr.total.pages;
    ram.allocated_pages = rr.allocated.pages;
    ram.fragmented_pages = rr.fragmented.pages;
    ram.setting = rr.total.bytes + ram_.ring_bytes();
    ram.mapped = strata::core::get_memory_manager().get_mapped_bytes();
    ram.traffic = ram_.pages().traffic().get_counts();
    ram.smallest = get_smallest_ram();
    ram.largest = get_largest_ram();
    if (const uint64_t commit = get_commit_room(); commit != UINT64_MAX)
        ram.commit_room = commit;
    strata::serve::Memory& ssd = report.at("ssd");
    for (int64_t l = 0; l < facts_.n_layers; ++l) {
        uint64_t on_ssd = 0;
        for (int64_t e = 0; e < facts_.n_expert; ++e)
            if (model_.get_residency()[(size_t) (l * facts_.n_expert + e)] < 0 && !is_lent(l, e) && !ram_.holds(l, e))
                on_ssd += facts_.expert_bytes[(size_t) l];
        ssd.add_blocks({{{"experts", "Model files",
            strata::core::get_expert_memory_label((int32_t) l, facts_.expert_bytes[(size_t) l])}, on_ssd}});
    }
    ssd.paused_budget = (uint64_t) settings_.ssd_pause_mib << 20;
    for (const UnusablePauseFile& f : unusable_)
        ssd.add_blocks({{{"paused_unusable", "Unusable pause files",
                          std::filesystem::path(f.path).filename().string()}, f.bytes}});
    const int64_t probe = std::max<int64_t>(facts_.context, 1);   // tokens whose pages give the average
    uint64_t fixed = 0, grown = 0;   // a conversation's pages on every card: at no token, at `probe` tokens
    for (const PagedCard& card : cards_) {
        const strata::core::PagePool& pool = card.experts.pool();
        fixed += pool.pages_for(0) * pool.page_bytes();
        grown += pool.pages_for(probe) * pool.page_bytes();
    }
    const auto on = [](bool b) { return std::string(b ? "on" : "off"); };
    report.add_settings({{"max-context-live", settings_.conversation_context},
                         {"context_capacity", facts_.context},
                         {"concurrent", settings_.step.concurrent},
                         {"vram-conversations", settings_.vram_conversations},
                         {"conversation-idle-seconds", settings_.conversation_idle_seconds},
                         {"decode-share-percent", settings_.decode_share_percent},
                         {"prompt-turn-ms", settings_.prompt_turn_ms},
                         {"slots", get_most_concurrent()},
                         {"rows", settings_.step.rows},
                         {"lookahead", settings_.step.lookahead},
                         {"tokens-min", settings_.tokens_min},
                         {"tokens-max", settings_.tokens_max},
                         {"ssd-pause-mib", settings_.ssd_pause_mib},
                         {"vram-reserve-mib", settings_.vram_reserve_mib},
                         {"ram-mib", get_ram_mib()},
                         {"token_bytes", (int64_t) ((grown - fixed) / probe)},
                         {"conversation_bytes", (int64_t) fixed}});
    report.settings.emplace_back("gpu-mib", get_gpu_mib());
    if (cards_.size() > 1)
        report.add_settings({{"batch-groups", settings_.batch_groups},
                             {"batch_groups_now", step_.settings.groups},
                             {"pipeline_stages", model_.get_pipeline_stages()}});
    report.settings.insert(report.settings.end(),
                           {{"drafter", !facts_.has_drafter ? "off" : settings_.drafter_auto ? "auto"
                                                                    : on(settings_.drafter)},
                            {"draft-rule", strata::kernels::get_draft_rule_name(*settings_.draft_rule)},
                            {"save-on-shutdown", on(settings_.save_on_shutdown)},
                            {"step-profile", on(settings_.step_profile)},
                            {"adapt-overlap", on(settings_.adapt_overlap)},
                            {"copy-back", settings_.copy_back}});
    report.add_settings({{"drafter_loaded", is_model_drafting() ? 1 : 0},   // (whether auto has it loaded now)
                         {"suffix-draft", settings_.suffix_draft},
                         {"lookup-chain", settings_.lookup_chain},
                         {"expert-half-life", get_half_life(settings_.popularity_decay)}});
    if (const int64_t ceiling = model_.get_prompt_ceiling(); ceiling > 0)
        report.add_settings({{"prefill-chunk", settings_.prompt_chunk}, {"prefill_chunk_capacity", ceiling}});
    if (strata::core::ExpertSkips skips; model_.get_expert_skips(skips))
        report.add_settings({{"expert-skip-hack", skips.skip}, {"expert-drop-pct-hack", skips.drop_pct},
                             {"disk-skip-hack", skips.disk_skip},
                             {"expert_skip_hack_max", model_.get_experts_per_token() - 1}});
    if (const int pct = model_.get_route_prior_pct(); pct >= 0)
        report.add_settings({{"route-prior-pct", pct}});
    if (facts_.has_drafter)
        report.add_settings({{"draft-confidence-pct", std::lround(draft_limits_.confidence * 100)},
                             {"draft-cumulative-pct", std::lround(draft_limits_.cumulative * 100)}});
    // Qwen retains conversation snapshots with MTP off; those alone cannot tell us the cost of enabling it.
    uint64_t dense = 0, held = 0;
    for (const PagedCard& card : cards_) {
        dense += model_.get_drafter_weight_bytes(card);
        held += report.at(card.id).get_use("drafter");
    }
    const uint64_t drafter_bytes = facts_.drafter_expert_bytes +
                                  (settings_.drafter ? std::max(dense, held) : dense);
    char cost[32];
    std::snprintf(cost, sizeof cost, "%.1f GiB", (double) drafter_bytes / 1073741824.0);
    const std::string drafter = facts_.drafter_label + " drafter";
    report.details = {{"drafter_label", !facts_.has_drafter ? "No " + drafter + " loaded" :
                                        drafter_bytes == 0 ? "Use " + drafter + " (size known once it is on)" :
                                        "Use " + drafter + " (" + cost + ")"},
                      {"drafter_details", facts_.has_drafter ? "Discovered drafter: " + facts_.drafter_label :
                       "No model drafter was loaded on startup; restart with " + facts_.drafter_start},
                      {"suffix_label", "Use suffix drafter (0 GiB)"},
                      {"kv_quantization", facts_.kv_quantization}};
    // the model's weights, for the benchmark script's share of them in VRAM and its speed bounds
    uint64_t expert_weights = 0;
    const uint64_t weights = get_weight_bytes(expert_weights);
    report.add_settings({{"has_drafter", facts_.has_drafter ? 1 : 0},
                         {"weights_mib", (int64_t) (weights >> 20)},
                         {"expert_weights_mib", (int64_t) (expert_weights >> 20)},
                         {"experts_per_token", model_.get_experts_per_token()},
                         {"experts_per_layer", facts_.n_expert}});
    report.per_conversation = true;
    return report;
}

std::string PagedEngine::get_gpu_mib() const {
    std::string mib;
    for (const PagedCard& card : cards_)
        mib += (mib.empty() ? "" : ",") + std::to_string(get_card_mib(card));
    return mib;
}

int64_t PagedEngine::get_card_mib(const PagedCard& card) const {
    return (int64_t) ((card.experts.pool().report().total.bytes + get_card_weight_bytes(card)) >> 20);
}

int64_t PagedEngine::get_ram_mib() const {
    return (int64_t) ((ram_.pages().pool().report().total.bytes + ram_.ring_bytes()) >> 20);
}

std::string PagedEngine::change_settings(const SettingValues& values, std::string& shortfall) {
    PagedSettings s = settings_;
    std::vector<std::optional<uint64_t>> gpu_bytes(cards_.size());   // per card: its pool and dense weights
    std::optional<uint64_t> ram_bytes;
    bool shared_ok = false;   // this change's GPU pools may grow into shared memory (one change only: no setting)
    strata::MemorySettings change;   // the change's settings, read as the start reads them (read_paged_settings)
    for (const auto& [field, given] : values) {
        const auto [name, text] = strata::get_primary_setting(field, given);
        if (field == "shared_memory") {
            if (text != "on" && text != "off")
                return field + " takes on or off, not " + text;
            shared_ok = text == "on";
            continue;
        }
        if (name == "prefill-chunk" && settings_.prompt_chunk > 0) {
            if (const std::string why = get_value_problem(name, text); !why.empty())
                return field + " takes " + why + ", not " + text;
            s.prompt_chunk = std::strtoll(text.c_str(), nullptr, 10);
            continue;
        }
        if (!is_live_here(name))
            return facts_.name + " has no setting " + field;
        if (const std::string why = get_value_problem(name, text); !why.empty())
            return field + " takes " + why + ", not " + text;
        change.set(name.c_str(), text.c_str());
    }
    if (const std::string why = read_paged_settings(change, s); !why.empty())
        return why;
    if (change.text("ram-mib") != nullptr)
        ram_bytes = round_to_chunks(ram_.pages().pool(), std::max((uint64_t) s.ram_mib << 20, ram_.ring_bytes()) -
                                                         ram_.ring_bytes()) + ram_.ring_bytes();
    if (change.text("gpu-mib") != nullptr)
        for (const PagedCard& card : cards_)
            // (a card given its size now keeps its pool: a change of one card's lists the others' as they are)
            if (const int64_t mib = s.get_gpu_mib(card.index); mib != get_card_mib(card))
                gpu_bytes[card.index] = (uint64_t) mib << 20;
    // every check first, so that a refusal changes nothing
    const auto gib = [](uint64_t b) {
        char text[32];
        std::snprintf(text, sizeof text, "%.2f GiB", (double) b / 1073741824.0);
        return std::string(text);
    };
    const int slots = get_most_concurrent();
    if (s.step.concurrent < 1 || s.step.concurrent > slots)
        return "the conversations at once may be 1 to " + std::to_string(slots) +
               " (the most one step of this model runs)";
    if (const std::string why = get_step_settings_problem(s.step, facts_.max_rows); !why.empty())
        return why;
    if (const std::string why = get_conversation_count_error(s); !why.empty())
        return why;
    if (s.drafter && !facts_.has_drafter)
        return "this engine has no drafter: it needs " + facts_.drafter_start + " at its start";
    // (a start-time count past the model's highest may stay: other changes keep it)
    if (const int most = model_.get_experts_per_token() - 1;
        (s.expert_skip_hack != settings_.expert_skip_hack && (*s.expert_skip_hack > most ||
                                                               *s.expert_skip_hack < -most - 1)) ||
        (s.disk_skip_hack > most && s.disk_skip_hack != settings_.disk_skip_hack))
        return "expert-skip-hack takes " + std::to_string(-most - 1) + " (keep the top " + std::to_string(most + 1) +
               ") to " + std::to_string(most) + ", disk-skip-hack 0 (off) to " + std::to_string(most);
    const int64_t prompt_ceiling = model_.get_prompt_ceiling();
    const int64_t prompt_minimum = std::min(kPromptChunkStep, prompt_ceiling);
    if (s.prompt_chunk < prompt_minimum)
        return "prefill-chunk takes " + std::to_string(prompt_minimum) + " tokens or more";
    if (const std::string why = strata::serve::get_token_limits_error(s.conversation_context, facts_.context,
            s.tokens_min, s.tokens_max); !why.empty())
        return why;
    for (const std::unique_ptr<Held>& h : held_)
        if (h->decoding && (int64_t) h->live.size() + 1 >= s.conversation_context)
            return "a conversation decoding now holds " + std::to_string(h->live.size()) +
                   " tokens and needs room for its next token; the per-conversation limit must exceed " +
                   std::to_string(h->live.size() + 1);
    const auto note = [&shortfall](const char* what, const std::string& why) {
        if (!why.empty())
            shortfall += (shortfall.empty() ? "" : "; ") + (what + why);
    };
    for (const PagedCard& card : cards_) {
        const uint64_t weights = get_card_weight_bytes(card);
        const uint64_t freed = settings_.drafter && !s.drafter ? model_.get_drafter_weight_bytes(card) : 0;
        const uint64_t smallest = get_smallest_gpu(card, s.tokens_min) + weights - freed;
        if (const uint64_t asked = gpu_bytes[card.index].value_or(card.experts.pool().report().total.bytes + weights);
            asked < smallest)
            return "the biggest active conversation, the token minimum and the dense weights need " + gib(smallest) +
                   " of " + card.id + ", not " + gib(asked);
    }
    if (ram_bytes && (*ram_bytes < get_smallest_ram() || *ram_bytes > get_largest_ram()))
        return "the resizable RAM pool may be " + gib(get_smallest_ram()) + " to " + gib(get_largest_ram()) +
               "; cannot allocate " + gib(*ram_bytes);
    // then the changes: those that free memory first, so that those taking memory find it; a higher token minimum
    // waits for the GPU's pool to grow, as the pool may not hold it before
    const int64_t min_first = std::min(s.tokens_min, settings_.tokens_min);
    if (const std::string why = set_token_limits(min_first, s.tokens_max, s.conversation_context); !why.empty())
        return why;
    for (const PagedCard& card : cards_) {
        // (a growth itself finds where the GPU's dedicated memory ends, resize_gpu)
        if (const uint64_t largest = get_largest_gpu(card, s.vram_reserve_mib, true) + get_card_weight_bytes(card);
            gpu_bytes[card.index] && *gpu_bytes[card.index] > largest) {
            note((card.id + ": ").c_str(),
                 "the GPU has room for " + gib(largest) + " of pool and dense weights, not " +
                 gib(*gpu_bytes[card.index]));
            gpu_bytes[card.index] = largest;
        }
    }
    (void) trim_gpu_conversations((int) s.vram_conversations);
    settings_.vram_conversations = s.vram_conversations;
    settings_.conversation_idle_seconds = s.conversation_idle_seconds;
    settings_.decode_share_percent = s.decode_share_percent;
    settings_.prompt_turn_ms = s.prompt_turn_ms;
    if (std::string why; s.prompt_chunk > prompt_ceiling &&
                         (!model_.wait_state(why) || !model_.raise_prompt_ceiling(s.prompt_chunk, why)))
        note("the prompt chunk: ", "it stays at most " + std::to_string(prompt_ceiling) + " tokens (" + why + ")");
    settings_.prompt_chunk = std::min(s.prompt_chunk, model_.get_prompt_ceiling());
    settings_.save_on_shutdown = s.save_on_shutdown;
    settings_.step_profile = s.step_profile;
    settings_.adapt_overlap = s.adapt_overlap;
    settings_.vram_reserve_mib = s.vram_reserve_mib;
    settings_.copy_back = s.copy_back;
    settings_.popularity_decay = s.popularity_decay;
    settings_.expert_skip_hack = s.expert_skip_hack;
    settings_.expert_drop_pct_hack = s.expert_drop_pct_hack;
    settings_.disk_skip_hack = s.disk_skip_hack;
    settings_.route_prior_pct = s.route_prior_pct;
    settings_.draft_confidence_pct = s.draft_confidence_pct;
    settings_.draft_cumulative_pct = s.draft_cumulative_pct;
    settings_.draft_rule = s.draft_rule;
    settings_.drafter_auto = s.drafter_auto;
    std::string err;
    if (!s.drafter && settings_.drafter)
        (void) switch_drafter(false, err);
    settings_.ssd_pause_mib = s.ssd_pause_mib;
    trim_ssd();
    settings_.step = s.step;
    settings_.batch_groups = s.batch_groups;
    settings_.suffix_draft = s.suffix_draft;
    settings_.lookup_chain = s.lookup_chain;
    const uint64_t ram_now = ram_.pages().pool().report().total.bytes + ram_.ring_bytes();
    // Recompute the pool target after a drafter switch, which trades its weights against the pool itself.
    const auto resize = [&](bool shrink) {
        for (PagedCard& card : cards_) {
            const std::optional<uint64_t> asked = gpu_bytes[card.index];
            if (!asked)
                continue;
            const uint64_t now = card.experts.pool().report().total.bytes, weights = get_card_weight_bytes(card);
            const uint64_t pool = round_to_chunks(card.experts.pool(), *asked - std::min(*asked, weights));
            if (pool != now && (pool < now) == shrink)
                note(("the pool of " + card.id + ": ").c_str(), resize_gpu(card, pool, shared_ok));
        }
        if (ram_bytes && *ram_bytes != ram_now && (*ram_bytes < ram_now) == shrink)
            note("the RAM's pool: ", resize_ram(*ram_bytes));
    };
    resize(true);
    if (s.drafter && !settings_.drafter && !switch_drafter(true, err))
        note("", err);
    resize(false);
    if (std::any_of(gpu_bytes.begin(), gpu_bytes.end(), [](const auto& b) { return b.has_value(); })) {
        const std::vector<int64_t> cut = plan_cut();
        const bool move = cut != get_cut();
        if (move && !move_cut(cut, err))
            note("moving the layer cut: ", err);
        if ((!move || cut != get_cut()) && !holder_.empty()) {   // (a cut move places them for its new cut)
            place_card_experts(true);
            if (!publish_residency(err))
                note("", err);
        }
    }
    if (s.tokens_min != min_first)
        note("", set_token_limits(s.tokens_min, s.tokens_max, s.conversation_context));
    apply_settings();
    // the reader holds every setting's value now: the change as given (expert-skip-hack keeps its -R), but the two
    // values the engine may not take as given, and the pools' sizes as they came out
    for (const std::string& variable : change.variable_names()) {
        const std::string name = strata::get_setting_name(variable);
        const std::string value = name == "lookup-chain" ? std::to_string(settings_.lookup_chain)   // (0 to 7)
                                  : name == "drafter"    ? (settings_.drafter_auto ? "auto"   // (switch_drafter)
                                                            : settings_.drafter ? "on" : "off")
                                                         : change.text(name.c_str());
        strata::settings().set(name.c_str(), value.c_str());
    }
    if (ram_bytes)
        strata::settings().set("ram-mib", std::to_string(get_ram_mib()).c_str());
    if (std::any_of(gpu_bytes.begin(), gpu_bytes.end(), [](const auto& b) { return b.has_value(); }))
        strata::settings().set("gpu-mib", get_gpu_mib().c_str());
    if (!shortfall.empty())
        say("warning: CHANGE_SETTINGS changed less than asked: %s\n", shortfall.c_str());
    return {};
}

bool PagedEngine::is_live_here(const std::string& name) const {
    const strata::SettingInfo* info = strata::find_setting(name);
    strata::core::ExpertSkips skips;
    if (info == nullptr || !info->live)
        return false;
    if (name == "expert-skip-hack" || name == "expert-drop-pct-hack" || name == "disk-skip-hack")
        return model_.get_expert_skips(skips);
    return name == "batch-groups" ? cards_.size() > 1 : name != "route-prior-pct" || model_.get_route_prior_pct() >= 0;
}

std::string PagedEngine::get_value_problem(const std::string& name, const std::string& text) {
    // (the live settings are whole numbers or words)
    if (const strata::SettingInfo* info = strata::find_setting(name); info != nullptr &&
                                                                       info->kind != strata::SettingKind::Int)
        return {};
    char* end = nullptr;
    const long long v = std::strtoll(text.c_str(), &end, 10);
    const long long least = name == "expert-skip-hack" ? -INT32_MAX : 0;
    return text.empty() || *end != '\0' || v < least || v > INT32_MAX
               ? "a whole number from " + std::to_string(least) + " to " + std::to_string(INT32_MAX)
               : "";
}

std::string PagedEngine::resize_gpu(PagedCard& card, uint64_t bytes, bool shared_ok) {
    const strata::core::OnDevice on(card.dev);
    strata::core::PagePool& pool = card.experts.pool();
    const Clock::time_point t0 = Clock::now();
    const strata::core::PagePoolReport before = pool.report();
    const uint64_t keep = bytes / pool.chunk_bytes() * pool.chunk_bytes() / pool.page_bytes();   // its pages after
    // the conversations that do not decode and would not fit in the smaller pool at all
    while (Held* h = find_idle(nullptr, [&](const Held& x) {
               return x.parts[card.index]->bytes() / pool.page_bytes() > keep;
           }))
        pause_or_forget(*h);
    std::string shortfall;   // (a growth that stops early keeps the chunks it took)
    const uint64_t spare = get_gpu_keep(card, settings_.vram_reserve_mib);
    const DedicatedHold hold(card.dev, shared_ok && bytes > before.total.bytes ? spare : 0);
    for (;;) {
        const strata::core::PoolResize r = card.experts.resize(bytes, {shared_ok, spare});
        dedicated_full_.resize(cards_.size());
        dedicated_full_[card.index] = r.own_memory_full;
        if (r.refusal.empty() || r.own_memory_full) {
            shortfall = r.own_memory_full ? "the GPU's dedicated memory is full; more would be shared memory" : "";
            break;
        }
        if (r.to_pause.empty())
            return r.refusal;
        const auto in_the_way = [&](const Held& x) {
            return std::find(r.to_pause.begin(), r.to_pause.end(), (strata::core::ConversationId) x.session + 1) !=
                   r.to_pause.end();
        };
        // pausing any conversation makes room for the ones in the way: those that do not decode first
        if (Held* h = find_idle(nullptr, in_the_way); h != nullptr || (h = find_idle(nullptr)) != nullptr) {
            pause_or_forget(*h);
            continue;
        }
        Held* victim = nullptr;
        for (size_t i = 0; i < at_.size(); ++i)
            if (Held& h = get_held(i);
                h.decoding && in_the_way(h) && (victim == nullptr || h.get_yield_order() < victim->get_yield_order()))
                victim = &h;
        if (victim == nullptr)
            return r.refusal;
        end_preempted((size_t) victim->position);
        pause_or_forget(*victim);
    }
    std::string err;
    for (const std::unique_ptr<Held>& h : held_)   // a shrink moved conversation blocks
        if (PagedPart& part = *h->parts[card.index]; part.is_ready() && !part.refresh(err))
            return err;
    if (!publish_residency(err))
        return err;
    report_resize(card.id.c_str(), before, pool.report(), t0);
    return shortfall;
}

std::string PagedEngine::resize_ram(uint64_t bytes) {
    const Clock::time_point t0 = Clock::now();
    const strata::core::PagePoolReport before = ram_.pages().pool().report();
    for (;;) {
        const strata::core::PoolResize r = ram_.resize(bytes);
        if (r.refusal.empty())
            break;
        const auto p = std::find_if(paused_.begin(), paused_.end(), [&](const Paused& x) {
            return x.file.empty() &&
                   std::find(r.to_pause.begin(), r.to_pause.end(), (strata::core::ConversationId) x.serial) !=
                       r.to_pause.end();
        });
        if (p == paused_.end())
            return r.refusal;
        move_to_ssd(p);
    }
    trim_ram();
    report_resize("RAM", before, ram_.pages().pool().report(), t0);
    return {};
}

void PagedEngine::grow_ram() {
    const uint64_t asked = ram_.get_asked_bytes(), largest = get_largest_ram();
    std::string why = resize_ram(std::min(asked, largest));
    const uint64_t got = ram_.pages().pool().report().total.bytes + ram_.ring_bytes();
    if (got + ram_.pages().pool().chunk_bytes() > asked)   // (a size in MiB is seldom whole chunks)
        return;
    if (why.empty())
        why = "it leaves " + std::to_string(kRamReserveBytes >> 20) + " MiB of the RAM and of Windows' commit limit "
              "free";
    say("WARNING: the RAM's page pool got %.2f GiB of the %.2f GiB asked for (%s). The experts it cannot hold are "
        "read from the SSD, which is slower. Close other programs, or ask for less RAM (--ram-mib)\n",
        (double) got / 1073741824.0, (double) asked / 1073741824.0, why.c_str());
}

/// Says on stderr how the pool of memory `name` changed, from `before` to `after`, in the time since `t0`.
void PagedEngine::report_resize(const char* name, const strata::core::PagePoolReport& before,
                                const strata::core::PagePoolReport& after, Clock::time_point t0) const {
    const auto gib = [](const strata::core::PagePoolReport::Use& u) { return (double) u.bytes / 1073741824.0; };
    say("the %s's pool: %.2f -> %.2f GiB in %.0f ms (experts %.2f -> %.2f GiB)\n", name, gib(before.total),
        gib(after.total), get_ms_since(t0), gib(before.experts), gib(after.experts));
}

std::vector<int64_t> PagedEngine::plan_cut() const {
    using namespace strata::core;
    if (cards_.size() < 2)
        return {};
    if (facts_.layer_split != "auto")
        return get_cut();
    const LayerSizes sizes = model_.get_layer_sizes(cards_[0].experts.pool().page_bytes());
    int64_t decoding = 0, tokens = settings_.tokens_min;   // the cards keep room for these conversations' state
    for (const std::unique_ptr<Held>& h : held_)
        if (h->decoding) {
            ++decoding;
            tokens = std::max(tokens, h->dec.pos + h->dec.max_new - h->dec.produced + settings_.step.lookahead + 1);
        }
    std::vector<uint64_t> pools;   // each card's memory setting less the drafter's weights
    std::vector<double> layer_ms, links;
    for (const PagedCard& card : cards_) {
        pools.push_back(std::accumulate(sizes.dense.begin() + card.lb, sizes.dense.begin() + card.le,
                                        card.experts.pool().report().total.bytes));
        layer_ms.push_back(card.layer_ms);
        links.push_back(card.link.to_gbps);
    }
    SplitProblem problem = make_paged_split_problem(sizes, pools, layer_ms, links, std::max<int64_t>(decoding, 1),
                                                    std::min(tokens, facts_.context));
    for (const ExpertKey& key : facts_.split_ranking)
        problem.ranked_layers.push_back(key.layer);
    problem.can_run = [&](int64_t lb, int64_t le) { return model_.can_run_layers(lb, le); };
    const SplitPlan plan = plan_layer_split(problem, (facts_.name + ": the layer cut: ").c_str());
    return plan.cuts.empty() || plan.start_unchecked ? get_cut() : plan.cuts;
}

bool PagedEngine::move_cut(const std::vector<int64_t>& cut, std::string& err) {
    using namespace strata::core;
    const Clock::time_point t0 = Clock::now();
    const std::vector<int64_t> before = get_cut();
    std::vector<std::pair<Held*, Paused>> out;   // the conversations paused here
    // puts back those that decode (`all`: every one), the others staying paused
    const auto bring_back = [&](bool all) {
        for (auto& [h, p] : out) {
            if (!all && !h->decoding) {
                paused_.push_back(std::move(p));
                continue;
            }
            std::string why;
            const bool ok = resume(p, *h, (int64_t) p.head.live.size(), why);
            drop_pages(p);
            if (ok)
                continue;
            say("warning: a conversation could not come back after the layer cut moved, so it is forgotten: %s\n",
                why.c_str());
            h->forget();
            if (h->decoding)
                end_preempted((size_t) h->position);
        }
    };
    for (const std::unique_ptr<Held>& h : held_) {
        if (h->live.empty()) {
            for (const std::unique_ptr<PagedPart>& part : h->parts)
                if (part->is_ready())
                    part->release();
            continue;
        }
        if (!pause(*h, err, true)) {
            bring_back(true);
            return false;
        }
        out.emplace_back(h.get(), std::move(paused_.back()));
        paused_.pop_back();
    }
    std::vector<StateLayout> old_layouts;
    for (size_t k = 0; k < cards_.size(); ++k) {
        PagePool& pool = cards_[k].experts.pool();
        const auto [lb, le] = get_card_layers(cut, k, facts_.n_layers);
        old_layouts.push_back(pool.layout());
        StateLayout layout;
        std::string why;
        if (!model_.get_card_layout(cards_[k], lb, le, layout, why) || !(why = pool.set_layout(layout)).empty()) {
            err = cards_[k].id + "'s pool: " + why;
            for (size_t j = 0; j < k; ++j)
                (void) cards_[j].experts.pool().set_layout(old_layouts[j]);
            bring_back(true);
            return false;
        }
    }
    // the experts lent to other cards leave first: one of a layer its holder takes would stay in `lent`, where the
    // holder's own windows do not look
    if (!holder_.empty())
        place_card_experts(false);
    std::vector<uint64_t> old_pools;
    for (const PagedCard& card : cards_)
        old_pools.push_back(card.experts.pool().report().total.bytes);
    if (!set_layers(cut, err)) {
        const std::string failure = err;
        for (size_t k = 0; k < cards_.size(); ++k)
            (void) cards_[k].experts.pool().set_layout(old_layouts[k]);
        std::string rollback_error;
        if (!set_layers(before, rollback_error, old_pools)) {
            err = failure + "; restoring the old layer owners failed: " + rollback_error;
            fatal_error_ = err;
            for (auto& [h, p] : out)
                drop_pages(p);
            return false;
        }
        place_card_experts(false);
        if (!holder_.empty())
            place_card_experts(true);
        residency_changed_ = true;
        (void) publish_residency(rollback_error);
        bring_back(true);
        err = failure;
        return false;
    }
    // a moved layer's experts leave the card it left, even those it is to hold for the layer's new card: the hook put
    // them in the device's table, not in `lent`
    place_card_experts(false);
    if (!holder_.empty())
        place_card_experts(true);
    residency_changed_ = true;
    bring_back(false);
    trim_ram();   // the conversations left paused went to RAM beyond --tokens-max's budget
    if (!publish_residency(err))
        return false;
    std::string layers;
    for (const PagedCard& card : cards_)
        layers += (layers.empty() ? "" : ", ") + card.id + " layers " + std::to_string(card.lb) + "-" +
                  std::to_string(card.le - 1);
    say("the layer cut moved: K=%s -> K=%s (%s; %zu conversations paused for it) in %.0f ms\n",
        format_cuts(before).c_str(), format_cuts(cut).c_str(), layers.c_str(), out.size(), get_ms_since(t0));
    return true;
}

bool PagedEngine::set_layers(const std::vector<int64_t>& cut, std::string& err, const std::vector<uint64_t>& pools) {
    const std::vector<uint64_t> dense = model_.get_layer_sizes(cards_[0].experts.pool().page_bytes()).dense;
    for (size_t k = 0; k < cards_.size(); ++k) {
        PagedCard& card = cards_[k];
        const auto [lb, le] = get_card_layers(cut, k, facts_.n_layers);
        uint64_t gained = 0, lost = 0;
        for (int64_t l = std::min(lb, card.lb); l < std::max(le, card.le); ++l) {
            const bool runs = l >= card.lb && l < card.le, will_run = l >= lb && l < le;
            if (will_run && !runs)
                gained += dense[(size_t) l];
            else if (runs && !will_run)
                lost += dense[(size_t) l];
        }
        const uint64_t chunk = card.experts.pool().chunk_bytes(), now = card.experts.pool().report().total.bytes;
        const uint64_t given = (gained + chunk - 1) / chunk * chunk;
        if (given > now) {
            err = card.id + "'s pool has " + std::to_string(now >> 20) + " MiB, not the " +
                  std::to_string(given >> 20) + " MiB its new layers' dense weights need";
            return false;
        }
        if (given != 0 && !(err = resize_gpu(card, now - given)).empty()) {
            err = card.id + "'s pool cannot make room for its new layers' dense weights: " + err;
            return false;
        }
        const int64_t old_lb = card.lb, old_le = card.le;
        card.lb = lb;
        card.le = le;
        if (!model_.set_card_layers(card, err)) {
            card.lb = old_lb;
            card.le = old_le;
            if (given != 0)
                (void) resize_gpu(card, now);
            return false;
        }
        for (const std::unique_ptr<Held>& h : held_)
            h->parts[k]->set_layers(card.lb, card.le);
        // Pool chunks are indivisible; rounding the final budget once limits each move's slack to one chunk.
        const uint64_t after = pools.empty() ? (now - gained + lost) / chunk * chunk : pools[k];
        if (after != card.experts.pool().report().total.bytes)
            if (const std::string why = resize_gpu(card, after); !why.empty()) {
                if (!pools.empty()) {
                    err = card.id + "'s pool could not be restored: " + why;
                    return false;
                }
                say("warning: the pool of %s after the layer cut moved: %s\n", card.id.c_str(), why.c_str());
            }
    }
    return true;
}

void PagedEngine::place_card_experts(bool lend) {
    using namespace strata::core;
    const int64_t n_layers = facts_.n_layers, n_expert = facts_.n_expert;
    ExpertPlacement placed;
    const std::vector<ExpertKey>& first = facts_.split_ranking;
    if (lend && !holder_.empty()) {
        const uint64_t page = cards_[0].experts.pool().page_bytes();
        std::vector<CardPool> pools;   // each card's pages less those kept for --tokens-min
        for (const PagedCard& card : cards_) {
            const PagePool& pool = card.experts.pool();
            const uint64_t pages = pool.report().total.pages;
            pools.push_back({card.lb, card.le, (pages - std::min(pages, pool.pages_for(settings_.tokens_min))) * page});
        }
        std::vector<uint64_t> bytes;
        for (const uint64_t b : facts_.expert_bytes)
            bytes.push_back((b + page - 1) / page * page);
        placed = place_experts(pools, first, n_layers, n_expert, bytes,
                               [&](int, int holder) { return is_hop_wanted(cards_[(size_t) holder]); });
    }
    if (!holder_.empty())   // in place: the model's hop holders point into it
        for (int64_t l = 0; l < n_layers; ++l)
            holder_[(size_t) l] = placed.remote.empty() ? -1 : placed.remote[(size_t) l];
    std::string lenders;
    for (PagedCard& card : cards_) {
        int64_t max_experts = facts_.gpu_experts;
        std::vector<ExpertKey> ranking = model_.get_card_ranking(card.lb, card.le, max_experts);
        if (!placed.card.empty()) {   // a drafter's experts, those placed on it, hottest first, then the rest of its layers'
            const auto is_on_card = [&](const ExpertKey& k) {
                return k.layer >= n_layers || placed.card[(size_t) (k.layer * n_expert + k.expert)] == (int32_t) card.index;
            };
            std::vector<ExpertKey> held;
            std::copy_if(ranking.begin(), ranking.end(), std::back_inserter(held),
                         [&](const ExpertKey& k) { return k.layer >= n_layers; });
            std::copy_if(first.begin(), first.end(), std::back_inserter(held), is_on_card);
            max_experts = (int64_t) held.size();
            const int64_t others = std::count_if(held.begin(), held.end(), [&](const ExpertKey& k) {
                return k.layer < card.lb || (k.layer >= card.le && k.layer < n_layers);
            });
            std::remove_copy_if(ranking.begin(), ranking.end(), std::back_inserter(held), is_on_card);
            ranking = std::move(held);
            if (others > 0)
                lenders += (lenders.empty() ? "" : ", ") + card.id + " " + std::to_string(others);
        }
        const OnDevice on(card.dev);
        card.experts.set_ranking(ranking, max_experts);
    }
    if (!lenders.empty())
        say("experts of other cards' layers, computed where they are in one hop: %s\n", lenders.c_str());
}

bool PagedEngine::pin_experts(const std::vector<strata::core::ExpertKey>* experts,
                              const std::vector<strata::core::ExpertKey>* ram, std::string& err) {
    using strata::core::ExpertKey;
    const bool ram_was_placed = ram_placed_;
    ram_placed_ = ram != nullptr;
    pinned_ = experts != nullptr;
    if (!pinned_) {
        place_card_experts(true);
    } else {
        for (PagedCard& card : cards_) {
            std::vector<ExpertKey> ranking;
            std::copy_if(experts->begin(), experts->end(), std::back_inserter(ranking),
                         [&](const ExpertKey& k) { return k.layer >= card.lb && k.layer < card.le; });
            const strata::core::OnDevice on(card.dev);
            card.experts.set_ranking(ranking, (int64_t) ranking.size());
        }
    }
    if (room_ != nullptr)
        update_room();
    if (!fill_placed(err))
        return false;
    if (ram_placed_) {
        std::vector<ExpertKey> order(*ram);
        const auto split = std::stable_partition(order.begin(), order.end(), [&](ExpertKey k) {
            return !is_on_gpus(k);
        });
        // Refill uses free pages only, so retained GPU copies must give way before the full list is ranked.
        const std::vector<ExpertKey> missing(order.begin(), split);
        ram_.place(&missing);
        ram_.place(&order);
    } else if (ram_was_placed) {
        ram_.place(nullptr);   // as after the start-up fill: the RAM's pool leaves the GPUs' experts to them
        const std::vector<int32_t>& residency = model_.get_residency();
        ram_.pages().stop_wanting_if([&](ExpertKey k) {
            return residency[(size_t) (k.layer * facts_.n_expert + k.expert)] >= 0;
        });
    } else {
        return true;
    }
    return fill_placed(err);
}

bool PagedEngine::fill_placed(std::string& err) {
    residency_changed_ = true;
    filling_since_ = Clock::now();
    for (uint64_t wait_ms = 0; filling_since_;) {   // until no pool can take more of them
        const int loaded = fill_round(wait_ms);
        if (loaded < 0) {
            err = "an expert failed to load (see stderr)";
            return false;
        }
        if (loaded == 0 && wait_ms == 0)
            break;
        if (loaded == 0)
            std::this_thread::sleep_for(std::chrono::milliseconds(wait_ms));
    }
    return publish_residency(err);
}

bool PagedEngine::is_hop_wanted(const PagedCard& holder) const {
    const uint64_t row = facts_.row_bytes;
    return settings_.remote_experts == "on" ||
           strata::core::is_hop_cheaper(strata::core::get_hop_ms(holder.link, settings_.step.rows, row, row), 1,
                                        facts_.cpu_expert_ms);
}

std::vector<int64_t> PagedEngine::get_cut() const {
    std::vector<int64_t> cut;
    for (size_t k = 1; k < cards_.size(); ++k)
        cut.push_back(cards_[k].lb);
    return cut;
}

std::string PagedEngine::set_token_limits(int64_t min, int64_t max, int64_t context) {
    while (gpu_token_budget_.get_used() > (uint64_t) max) {
        Held* victim = find_idle(nullptr);
        if (!victim)
            victim = find_decoding_victim();
        if (!victim)
            return "the GPU conversation budget cannot be reduced while its request is on the control channel";
        pause_for_capacity(*victim);
    }
    while (Held* h = find_idle(nullptr, [context](const Held& h) { return (int64_t) h.live.size() >= context; }))
        pause_or_forget(*h);
    // Pool spans include padding and spare KV cells; logical tokens share the engine's budget instead.
    for (PagedCard& card : cards_) {
        strata::core::PagePool& pool = card.experts.pool();
        if (const std::string why = pool.set_token_limits(min, pool.tokens_max()); !why.empty()) {
            for (size_t k = 0; k < card.index; ++k) {   // the cards before it go back to the old minimum
                strata::core::PagePool& done = cards_[k].experts.pool();
                (void) done.set_token_limits(settings_.tokens_min, done.tokens_max());
            }
            return why;
        }
    }
    (void) gpu_token_budget_.try_set_limit((uint64_t) max);
    for (const auto& h : held_)
        if (h->decoding)
            h->dec.max_new = std::min(h->dec.max_new, h->dec.produced +
                std::max<int64_t>(0, context - h->dec.pos - 1));
    settings_.conversation_context = context;
    settings_.tokens_min = min;
    settings_.tokens_max = max;
    trim_ram();
    return {};
}

bool PagedEngine::switch_drafter(bool on, std::string& err) {
    std::vector<uint64_t> targets, previous;
    for (const PagedCard& card : cards_) {
        const auto& pool = card.experts.pool();
        const uint64_t bytes = model_.get_drafter_weight_bytes(card) / pool.chunk_bytes() * pool.chunk_bytes();
        const uint64_t now = pool.report().total.bytes;
        previous.push_back(now);
        if (on && (bytes > now || now - bytes < get_smallest_gpu(card, settings_.tokens_min))) {
            err = "the pool cannot make room for the drafter's dense weights";
            return false;
        }
        targets.push_back(on ? now - bytes : now + bytes);
    }
    if (!on) {
        if (!model_.switch_drafter(false, err))
            return false;
        for (PagedCard& card : cards_)
            if (const std::string why = targets[card.index] == card.experts.pool().report().total.bytes
                    ? std::string{} : resize_gpu(card, targets[card.index]); !why.empty())
                say("warning: the freed drafter memory could not all join the pool: %s\n", why.c_str());
        settings_.drafter = false;
        say("the drafter is off, its memory given back\n");
        return true;
    }
    for (PagedCard& card : cards_)
        if (const std::string why = targets[card.index] == card.experts.pool().report().total.bytes
                ? std::string{} : resize_gpu(card, targets[card.index]); !why.empty()) {
            err = why;
            return false;
        }
    if (!model_.switch_drafter(true, err)) {
        for (PagedCard& card : cards_)
            if (previous[card.index] != card.experts.pool().report().total.bytes)
                (void) resize_gpu(card, previous[card.index]);
        err = "the drafter could not be loaded: " + err;
        return false;
    }
    for (const std::unique_ptr<Held>& h : held_)
        model_.forget_drafts(h->session);
    if (!filling_since_ && is_fill_wanted())   // the drafter's experts, which the model ranked again, come in between steps
        filling_since_ = Clock::now();
    settings_.drafter = true;
    say("the drafter is on\n");
    return true;
}

bool PagedEngine::steer_drafter(int64_t tokens) {
    if (!settings_.drafter_auto || !facts_.has_drafter || is_drafter_wanted() == settings_.drafter) {
        drafter_disagreed_ = 0;
        return true;
    }
    if (tokens >= 0 && (drafter_disagreed_ += tokens) < drafter_switch_at_)
        return true;
    drafter_disagreed_ = 0;
    if (!wait_model_state())
        return false;
    std::string err;
    const bool switched = switch_drafter(!settings_.drafter, err);
    if (!switched)
        say("warning: --drafter auto: %s\n", err.c_str());
    else
        apply_settings();
    drafter_switch_at_ = switched ? kAutoDrafterDebounceTokens : kAutoDrafterRetryTokens;
    return true;
}

bool PagedEngine::is_drafter_wanted() const {
    const int conversations = std::max<int>(1, (int) get_decoding_conversations().size());
    return settings_.step.lookahead > 0 && settings_.step.rows > conversations &&
           get_gpu_weight_share() > kAutoDrafterMinGpuShare;
}

double PagedEngine::get_gpu_weight_share() const {
    uint64_t gpu = 0, experts = 0;
    for (const PagedCard& card : cards_)
        gpu += card.experts.pool().report().total.bytes + get_card_weight_bytes(card) -
               (settings_.drafter ? model_.get_drafter_weight_bytes(card) : 0);
    const uint64_t weights = get_weight_bytes(experts);
    return weights == 0 ? 0 : (double) gpu / (double) weights;
}

uint64_t PagedEngine::get_weight_bytes(uint64_t& experts) const {
    experts = 0;
    for (const uint64_t expert : facts_.expert_bytes)
        experts += expert * (uint64_t) facts_.n_expert;
    const uint64_t page_bytes = cards_.empty() ? 0 : cards_.front().experts.pool().page_bytes();
    const std::vector<uint64_t> dense = model_.get_layer_sizes(page_bytes).dense;
    return std::accumulate(dense.begin(), dense.end(), experts);
}

void PagedEngine::apply_settings() {
    step_.settings = settings_.step;
    const int stages = model_.get_pipeline_stages();
    const int concurrent = settings_.step.concurrent;
    int groups = settings_.batch_groups == 0 ? std::min(stages, concurrent) : (int) settings_.batch_groups;
    if (settings_.batch_groups == 0) {
        while (groups > 1 && concurrent % groups != 0)
            --groups;
    }
    step_.settings.groups = stages > 1 && groups > 1 && concurrent % groups == 0 ? groups : 1;
    if (!is_model_drafting() && settings_.suffix_draft == 0 && settings_.lookup_chain == 0)
        step_.settings.lookahead = 0;
    draft_limits_ = facts_.draft_limits;
    if (settings_.draft_confidence_pct >= 0)
        draft_limits_.confidence = (float) settings_.draft_confidence_pct / 100.0f;
    if (settings_.draft_cumulative_pct >= 0)
        draft_limits_.cumulative = (float) settings_.draft_cumulative_pct / 100.0f;
    if (strata::core::ExpertSkips skips; model_.get_expert_skips(skips)) {
        if (settings_.expert_skip_hack)
            skips.skip = strata::core::get_expert_skip_count(*settings_.expert_skip_hack, model_.get_experts_per_token());
        if (settings_.expert_drop_pct_hack >= 0)
            skips.drop_pct = (int) settings_.expert_drop_pct_hack;
        if (settings_.disk_skip_hack >= 0)
            skips.disk_skip = (int) settings_.disk_skip_hack;
        model_.set_expert_skips(skips);
        // the room only once a setting turned a skip on: strata-qwen4's own default (set_expert_skip_default) keeps its
        // answers as they were
        const bool rooming = (skips.skip > 0 && settings_.expert_skip_hack) ||
                             (skips.drop_pct > 0 && settings_.expert_drop_pct_hack >= 0) ||
                             (skips.disk_skip > 0 && settings_.disk_skip_hack >= 0);
        if (rooming != (room_ != nullptr)) {   // (between steps: no model thread claims now)
            std::unique_ptr<strata::core::ExpertRoom> room =
                rooming ? std::make_unique<strata::core::ExpertRoom>(facts_.n_layers, facts_.n_expert,
                                                                     (int) cards_.size())
                        : nullptr;
            model_.set_expert_room(room.get());
            room_ = std::move(room);
            if (room_ != nullptr)
                update_room();
        }
    }
    if (settings_.route_prior_pct >= 0 && model_.get_route_prior_pct() >= 0)
        model_.set_route_prior_pct((int) settings_.route_prior_pct);
    model_.set_draft_rule(*settings_.draft_rule);
}

uint64_t PagedEngine::get_smallest_gpu(const PagedCard& card, int64_t tokens_min) const {
    const strata::core::PagePool& pool = card.experts.pool();
    uint64_t pages = pool.pages_for(tokens_min);
    for (const std::unique_ptr<Held>& h : held_)
        if (h->decoding) {
            const int64_t end = h->dec.pos + h->dec.max_new - h->dec.produced + settings_.step.lookahead + 1;
            const PagedPart& part = *h->parts[card.index];
            pages = std::max(pages, pool.pages_for(part.get_pool_tokens(std::min(end, facts_.context))));
        }
    const uint64_t chunk = pool.chunk_bytes();
    return std::max<uint64_t>((pages * pool.page_bytes() + chunk - 1) / chunk, 1) * chunk;
}

uint64_t PagedEngine::get_largest_gpu(const PagedCard& card, int64_t reserve_mib, bool past_dedicated) const {
    const strata::core::PagePool& pool = card.experts.pool();
    const uint64_t chunk = pool.chunk_bytes();
    return (pool.report().total.bytes + get_gpu_room(card.dev, get_gpu_keep(card, reserve_mib), past_dedicated)) /
           chunk * chunk;
}

uint64_t PagedEngine::get_gpu_keep(const PagedCard& card, int64_t reserve_mib) const {
    return ((uint64_t) reserve_mib << 20) + model_.get_gpu_keep(card);
}

uint64_t PagedEngine::get_card_weight_bytes(const PagedCard& card) const {
    const std::vector<uint64_t> dense = model_.get_layer_sizes(card.experts.pool().page_bytes()).dense;
    return std::accumulate(dense.begin() + card.lb, dense.begin() + card.le,
                           settings_.drafter ? model_.get_drafter_weight_bytes(card) : 0);
}

uint64_t PagedEngine::get_smallest_ram() const {
    return ram_.pages().pool().chunk_bytes() + ram_.ring_bytes();
}

uint64_t PagedEngine::get_largest_ram() const {
    const strata::core::PagePool& pool = ram_.pages().pool();
    const uint64_t chunk = pool.chunk_bytes();
    const uint64_t room = get_ram_room(0);   // (its headroom would leave the commit room whole)
    return (pool.report().total.bytes + room - std::min(room, kRamReserveBytes)) / chunk * chunk + ram_.ring_bytes();
}

strata::spec::StepModel PagedEngine::get_step_model() {
    strata::spec::StepModel model;
    model.begin = [this](int count) { model_.begin_step(count); };
    model.make_room = [this](int session, int64_t tokens) {
        std::string err;
        if (time_step_if(settings_.step_profile, pages_ms_,
                         [&] { return make_room(*held_[(size_t) session], tokens, err); }))
            return true;
        say("error: %s\n", err.c_str());
        return false;
    };
    model.run = [this](const std::vector<strata::spec::StepRow>& rows, std::vector<int32_t>& picks,
                       std::string& err) {
        count_step_rows(rows);
        std::vector<const std::vector<int32_t>*> histories;
        histories.reserve(rows.size());
        for (const auto& row : rows)
            histories.push_back(&held_[(size_t) row.session]->live);
        model_.set_step_histories(histories);
        const Clock::time_point t0 = Clock::now();
        if (!time_step_if(settings_.step_profile, verify_ms_, [&] { return model_.run_rows(rows, picks, err); }))
            return false;
        telemetry_.add_window(rows, t0, Clock::now());
        return true;
    };
    if (model_.get_pipeline_stages() > 1) {
        model.run_groups = [this](std::vector<strata::spec::StepGroup>& groups, std::string& err) {
            strata::spec::StageModel stages;
            stages.stages = model_.get_pipeline_stages();
            stages.prepare = [this](int group, strata::spec::StepGroup& g, std::string& err) {
                std::vector<const std::vector<int32_t>*> histories;
                for (const auto& row : g.rows)
                    histories.push_back(&held_[(size_t) row.session]->live);
                model_.set_step_histories(histories);
                return g.rows.empty() || model_.prepare_group(group, g.rows, err);
            };
            stages.launch = [this](int stage, int group, std::string& err) {
                const Clock::time_point started = Clock::now();
                if (!model_.launch_group(stage, group, err))
                    return false;
                telemetry_.start_stage(stage, started);
                return true;
            };
            stages.poll = [this](int stage, int group, strata::spec::StepGroup& g, std::string& err) {
                const int done = model_.poll_group(stage, group, g.picks, err);
                if (done == 1)
                    telemetry_.end_stage(stage, Clock::now());
                return done;
            };
            stages.finish = [this](int group, strata::spec::StepGroup& g, std::string& err) {
                return model_.finish_group(group, g.picks, err);
            };
            for (const auto& g : groups)
                count_step_rows(g.rows);
            // No admission, page trade, restore or settings command runs until this wave has drained.
            int peak = 0;
            stages.peak_in_flight = &peak;
            const Clock::time_point t0 = Clock::now();
            const bool ok = time_step_if(settings_.step_profile, verify_ms_,
                [&] { return strata::spec::run_stage_groups(std::move(stages), groups, err); });
            if (ok) {
                const Clock::time_point drained = Clock::now();
                for (const auto& g : groups)
                    telemetry_.add_window(g.rows, t0, drained);
            }
            if (peak > pipeline_peak_) {
                pipeline_peak_ = peak;
                say("pipeline: groups=%zu stages=%d peak_in_flight=%d\n", groups.size(),
                    model_.get_pipeline_stages(), peak);
            }
            return ok;
        };
        model.keep_group = [this](int group, const std::vector<strata::spec::StepRow>& rows,
                                  const std::vector<int>& kept, std::string& err) {
            return time_step_if(settings_.step_profile, commit_ms_,
                [&] { return model_.keep_group(group, rows, kept, is_model_drafting(), err); });
        };
    }
    model.keep = [this](const std::vector<strata::spec::StepRow>& rows, const std::vector<int>& kept,
                        std::string& err) {
        return time_step_if(settings_.step_profile, commit_ms_,
            [&] { return model_.keep_rows(rows, kept, is_model_drafting(), err); });
    };
    if (facts_.has_drafter)
        model.propose = [this](int session, int32_t token, int64_t pos, int n, int32_t* out,
                               strata::spec::DraftContext* draft) {
            if (!is_model_drafting())
                return 0;
            Held& h = *held_[(size_t) session];
            std::string err;
            if (n > 0 && !time_step_if(settings_.step_profile, pages_ms_,
                                      [&] { return make_room(h, pos + 1 + n, err); }))
                n = 0;
            const int got = time_step_if(settings_.step_profile, draft_ms_,
                [&] { return model_.propose(*h.parts.back(), session, token, pos, n, out, err, draft); });
            if (got >= 0)
                return got;
            say("warning: the drafter: %s\n", err.c_str());
            return 0;
        };
    if (facts_.has_drafter && model_.has_batched_drafter())
        model.propose_batch = [this](std::vector<strata::spec::DraftRequest>& requests) {
            if (!is_model_drafting())
                return;
            std::string err;
            for (auto& request : requests) {
                Held& h = *held_[(size_t) request.session];
                if (request.limit > 0 && !time_step_if(settings_.step_profile, pages_ms_,
                        [&] { return make_room(h, request.pos + 1 + request.limit, err); }))
                    request.limit = 0;
            }
            if (!time_step_if(settings_.step_profile, draft_ms_,
                              [&] { return model_.propose_batch(requests, err); })) {
                for (auto& request : requests)
                    request.count = 0;
                say("warning: the drafter: %s\n", err.c_str());
            }
        };
    return model;
}

void PagedEngine::count_step_rows(const std::vector<strata::spec::StepRow>& rows) {
    step_rows_ += (int) rows.size();
    strata::spec::for_each_window(rows, [this](size_t, size_t) { ++step_conversations_; });
}

std::optional<strata::spec::DraftPolicy> PagedEngine::find_draft_policy(const std::vector<int64_t>& ids,
                                                                        const ImageKeys& images) const {
    /// Refers to a cached conversation without copying its token history.
    struct Candidate {
        const std::vector<int32_t>& live;
        const std::optional<strata::spec::DraftPolicy>& policy;
        const ImageKeys& images;
        uint64_t used;
    };
    std::vector<Candidate> candidates;
    candidates.reserve(held_.size() + paused_.size());
    for (const auto& h : held_)
        candidates.push_back({h->live, h->policy, h->images, h->used});
    for (const Paused& p : paused_)
        candidates.push_back({p.head.live, p.policy, p.head.images, p.used});
    std::optional<strata::spec::DraftPolicy> policy;
    std::pair<size_t, uint64_t> best{};
    for (const Candidate& c : candidates) {
        const size_t n = std::min(c.live.size(), ids.size());
        if (c.policy && n > 0 && std::pair{n, c.used} > best &&
            std::equal(c.live.begin(), c.live.begin() + n, ids.begin()) &&
            strata::core::get_image_match_end(c.images, images) >= n) {
            policy = c.policy;
            best = {n, c.used};
        }
    }
    return policy;
}

void PagedEngine::say(const char* format, ...) const {
    std::fprintf(stderr, "%s: ", facts_.name.c_str());
    va_list args;
    va_start(args, format);
    std::vfprintf(stderr, format, args);
    va_end(args);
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

bool PagedEngine::wait_model_state() {
    std::string err;
    if (model_.wait_state(err) && fatal_error_.empty())
        return true;
    if (!fatal_error_.empty())
        err = fatal_error_;
    print_error_or_exit(err);
    return false;
}

}  // namespace
}  // namespace strata::serve
