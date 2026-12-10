// include/strata/models/qwen38/model.hpp - the Qwen3.8 engine's loaded model: the weights, the head, the per-layer
// embeddings, the session, the drafter, the expert sources and cache, the CPU pool and the layer split's stages.
//
// `Model::load` is the loader that used to be inline in the first engine's main(), which strata-qwen4's paged model
// (paged_model.cpp) now calls. Its members are the loader's former local variables, public so that the paged model can
// work on them.
#pragma once

#include "strata/models/qwen38/options.hpp"
#include "strata/common/experts/hit_hook.hpp"
#include "strata/common/experts/layer_split.hpp"
#include "strata/common/experts/nibble_cache.hpp"
#include "strata/common/kernels/cpu/pool.hpp"
#include "strata/common/kernels/rope_scaling.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/core/remote_experts.hpp"
#include "strata/core/weights.hpp"
#include "strata/models/qwen38/kernels/ngram.hpp"
#include "strata/models/qwen38/layer.hpp"
#include "strata/models/qwen38/mtp.hpp"
#include "strata/models/qwen38/native_dense.hpp"
#include "strata/models/qwen38/native_head.hpp"
#include "strata/models/qwen38/prefill/prefill.hpp"
#include "strata/models/qwen38/session.hpp"
#include "strata/models/qwen38/verify.hpp"

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace strata::qwen38 {
/// What Qwen3.8's prompt path measured for the layer cut's prompt price (both of its planners, through
/// get_prompt_price).  Expert share: the mean of four prompts on IQ3_S (48% of a layer's experts at 256 tokens, 66% at
/// 1,024, 86% at 8,192; docs/ENGINE_NOTES_RTX_3000.md); tokens chosen independently would reach 97% by the profile's
/// frequencies.  Token-layer ratio: an RTX 3080 (sm_86, IQ3_S, 7K-token chunks of a 14K prompt: STRATA_PREFILL_TIMING's
/// GPU time less its wait for copies) took 9.1-9.4 us per token and layer against its decode layer_ms of 0.62; on an
/// RTX 3060 that predicts 21.3 us, and 21-23 was measured.
constexpr strata::core::PromptPrice kPromptPrice{0.66, 0.015};

/// Gets the loaded model's prompt price for the layer cut (Model::load and PagedQwen::get_layer_sizes): kPromptPrice
/// for Qwen3.8 (core::FlashNext), zero for a model that has not measured its own (Qwen4-35B-A3B).
inline strata::core::PromptPrice get_prompt_price() {
    return strata::core::with_kernel_shape([]<class Shape>() {
        return std::is_same_v<Shape, strata::core::FlashNext> ? kPromptPrice : strata::core::PromptPrice{};
    });
}

/// The pool's adapter plus the routing trace.
struct Drive {
    strata::core::ExpertDispatch d;
    /// THE ROUTING TRACE, which is P0.S8 and a stated prerequisite of Phase 3.  `drive_pool` is called once
    /// per layer from the main loop - the workers live inside `expert_pool_dispatch` - so a single FILE* here
    /// needs no locking.  `d.layers` is the CURRENT layer on entry (the adapter increments it as it walks the
    /// blob), which is why the layer index comes from there rather than from a counter of our own.
    std::FILE* routing = nullptr;
};

/// Plan v0.3 P6: the pool for a verify window, with the CPU experts' Default arithmetic as every decode has always run.
void drive_pool_multi(void* user, const strata::models::LaneRequest& req, strata::models::LaneAnswer& answer);
/// The same with the window-invariant CPU arithmetic that a probabilistic (STRATA_SPEC_PROB) decode uses, so a row's
/// target distribution does not depend on its window.
void drive_pool_multi_invariant(void* user, const strata::models::LaneRequest& req,
                                strata::models::LaneAnswer& answer);

/// Layer split: every verify stage shares one Drive (its counters, usage and failure flags); the GPU plan, the expert
/// cache and the PCIe share the pool uses for a layer are those of the stage that runs it.
struct SplitDrive {
    static constexpr int kMax = 8;
    Drive* base = nullptr;
    int n = 0;                                    ///< stages
    int64_t end[kMax] = {};                       ///< stage i runs the layers from end[i - 1] (0) below end[i]
    strata::core::GpuPlanSink* plan[kMax] = {};
    const uint8_t* cache_base[kMax] = {};
    const uint64_t* cache_slot_off[kMax] = {};
    int pcie_num[kMax] = {};
    /// strata-qwen4: per layer, the stage whose pool holds the layer's experts that its own stage's does not, which
    /// computes them in one hop (`hop` of that stage), or -1; null: the pool's peer (`Drive`'s) stays as it is
    const int32_t* holder = nullptr;
    strata::core::PeerExperts* hop[kMax] = {};
};
/// Layer split: the pool for a verify window, routed to the stage that runs the layer (`user` is a SplitDrive).
void drive_pool_split(void* user, const strata::models::LaneRequest& req, strata::models::LaneAnswer& answer);
/// drive_pool_split with the window-invariant CPU arithmetic (drive_pool_multi_invariant).
void drive_pool_split_invariant(void* user, const strata::models::LaneRequest& req,
                                strata::models::LaneAnswer& answer);

/// Layer split across GPUs: a later stage on its own device, with its own copy of the dense weights, a session, an
/// expert cache for its layers, a verify window and a prompt path; the last one also holds the head (the drafter
/// lives on its device too).
struct GpuStage {
    int dev = 0;
    int64_t lb = 0, le = 0;
    double pcie_frac = 0.0;
    double link_gbps = 0.0;   ///< this card's probed host->device bandwidth (PcieAuto's per-stage share)
    strata::core::WeightTable wt;
    strata::core::NativeDense dense;
    std::map<int64_t, void*> layer_arenas;   ///< the device memory of each of its layers' canonical tensors
    strata::core::NativeHead head;
    strata::core::SessionState ss;
    cudaStream_t stream = nullptr;
    strata::core::ExpertCache cache;
    std::vector<std::pair<int32_t, int32_t>> profile;   ///< its layers' share of the profile, hottest first
    int32_t* d_res = nullptr;                            ///< the residency table on its device
    strata::core::Verifier ver;
    strata::core::Verifier ver_b;                        ///< --pipeline-windows: the odd windows' verifier
    strata::prefill::Prefill sp;
    cudaStream_t adapt_stream = nullptr;
    cudaEvent_t adapt_ev = nullptr;
    bool adapt_live = false;                             ///< swaps of this request are in flight on it
    int32_t* mrope = nullptr;                            ///< --vision: the image-position table on its device
};

/// Qwen3.8's model as strata-qwen4 loads it from its settings: weights, head, per-layer embeddings, session, drafter,
/// expert sources, expert cache and CPU pool, and the stages of a layer split. Owns them; the GPU buffers held as raw
/// pointers (`arena`, `sbuf`, `d_parts`, `d_logits`, ...) are freed by the program that loaded it, at its end.
class Model {
public:
    /// Keeps `o`, which load() reads and adjusts (for example the expert cache's size when it is `auto`).
    explicit Model(Options& o) : o(o) {}
    /// Frees the token path's scratch.
    ~Model();

    /// Applies the process-wide settings in `o`, checks them, and loads everything this class holds. Returns 0 when the
    /// model is up, otherwise the exit status for main() (the reason has been printed).
    int load();

    /// Fills the expert residency table from the loaded caches and uploads it (the hit path the verify windows decide
    /// on the device; not with `dumping_layers`, --dump-layers) and sets up the token path's scratch.  Call once,
    /// after load().  Returns 0, otherwise the exit status for main() (the reason has been printed).
    int build_hit_tables(bool dumping_layers);
    /// strata-qwen4's drafter switch: gives back the MTP drafter's weights and buffers.  ConversationDrafter::init
    /// binds a drafter loaded again (load_drafter).
    void unload_drafter();
    /// Sets the MTP drafter's options from --mtp-* and loads it from --mtp on its card (get_drafter_stage), for load()
    /// and again after unload_drafter; false (and `err`) when it could not.
    bool load_drafter(std::string& err);
    /// Gets the layer split's stage whose card runs the MTP drafter, which binds that stage's weights and head; null
    /// when the drafter is on CUDA0 (no split).
    GpuStage* get_drafter_stage() const { return last_st; }
    /// Gets how many (layer, expert) pairs a live slot of their stage's expert cache holds (a slot past the live ones
    /// was given back).
    int64_t count_gpu_held() const;
    /// Copies `host_res` to the device table `dst` (CUDA0's or a stage's) and waits for the copy.
    cudaError_t put_residency(int32_t* dst) const;
    /// Gets what a verify window on CUDA0 knows of the expert cache: the residency tables and the slots.
    strata::core::VerifyHits get_verify_hits() const;
    /// Gets what a layer split's later stage `st`'s verify windows know of its own expert cache.
    strata::core::VerifyHits get_verify_hits(const GpuStage& st) const;

    /// Tells whether the host has the memory for the prompt path's default CPU share (and says why not on stderr).
    bool is_cpu_share_default_ok();
    /// Arms the prompt path's CPU share as a one-conversation run does: by default when one GPU's cache leaves experts
    /// for the CPU and the host has the memory for it.
    void arm_prompt_cpu_share();

    /// Tells the prompt path the share of the expert bytes that are pinned in RAM (it sizes its streamed ring and the
    /// slots it may borrow by it).
    void set_prompt_pinned_share();
    /// strata-qwen4: makes `source` the one the CPU pool and the prompt path read experts from (it outlives the model),
    /// in place of the files.  Before the prompt path is made.
    void use_expert_source(strata::core::ExpertSource& source);

    /// Gets the stage that runs layer `l` with a layer split (0: CUDA0's).
    int stage_of(int64_t l) const;
    /// Gets the canonical tensors of layers [lb, le) that a card of a layer split loads into its arenas (the PLE's,
    /// which every card holds, and `card_skip` left out).
    std::set<std::string> get_layer_names(int64_t lb, int64_t le) const;
    /// Gets the device memory load_card_layers takes for each layer on a card whose canonical tensors are `held` (an
    /// empty table: a card that holds none yet), reading the pack's index and the GGUF headers only.
    bool get_layer_bytes(const strata::core::WeightTable& held, std::vector<uint64_t>& out, std::string& e);
    /// Loads the dense weights of layers [lb, le) that a card of a layer split lacks: each layer's canonical tensors
    /// into `card_wt` in a device allocation of its own (kept in `arenas` by layer, so that one layer can be given
    /// back), and their native projections into `dense`.  The card's device must be current.
    bool load_card_layers(strata::core::WeightTable& card_wt, strata::core::NativeDense& dense,
                          std::map<int64_t, void*>& arenas, int64_t lb, int64_t le, std::string& e);
    /// Frees the dense weights a card of a layer split holds for layers outside [lb, le) (load_card_layers' arguments),
    /// when strata-qwen4 moves its layer cut.  Nothing may still read them.
    void release_card_layers(strata::core::WeightTable& card_wt, strata::core::NativeDense& dense,
                             std::map<int64_t, void*>& arenas, int64_t lb, int64_t le);
    /// Loads layer `l`'s canonical tensors into `card_wt` in a device allocation of its own, for load_card_layers.
    bool load_card_layer(strata::core::WeightTable& card_wt, std::map<int64_t, void*>& arenas, int64_t l,
                         std::string& e);

    Options& o;                      ///< the engine's settings, owned by the caller
    int primary_device = 0;          ///< STRATA_PRIMARY_DEVICE: the visible device the engine's own session runs on
    bool pcie_given = false;         ///< --pcie-frac was given: every stage takes that share, no probe
    std::vector<int64_t> split_at;   ///< --layer-split: the first layer of each later stage
    std::vector<int> split_devs;     ///< the device of each later stage
    bool split_auto = false;         ///< --layer-split auto: the split points are searched once the weights are in
    /// A layer split across GPUs; cleared by --split-skip-if-fits before any stage loads
    bool multi_gpu = false;
    bool remote_caches = false;      ///< --expert-cache-remote asks for a helper GPU's expert cache
    strata::kernels::RopeScaling rope_cfg;   ///< the context extension, resolved from the flags and the model file
    std::string err;                 ///< the last failure's message
    bool native_pack = false;        ///< the pack holds native (IQ / Q-K) experts, run by verify windows only
    strata::core::ModelGeometry g;
    int64_t K = 0;                   ///< experts per token
    uint64_t pool_bytes = 0;         ///< the size of `arena`
    void* arena = nullptr;           ///< the device memory the pack's dense weights live in
    /// A layer split: the device memory of each of CUDA0's layers' canonical tensors (`arena` holds the model-wide ones)
    std::map<int64_t, void*> layer_arenas;
    /// The canonical tensors no card loads, because another form serves them (load_card_layers)
    std::set<std::string> card_skip;
    strata::core::WeightTable wt;
    strata::core::NativeDense native_dense;
    int32_t* d_mrope = nullptr;       ///< --vision: each cell's (t, h, w) for the rope kernels, on the device
    std::vector<int32_t> mrope_host;  ///< ... and its host copy
    std::string cvec_summary = "0";   ///< the loaded control vectors as INFO reports them
    uint64_t cvec_digest = 0;         ///< identifies the loaded control vectors, for session files (0: none)
    strata::core::SessionState ss;    ///< the engine's own session
    void* sbuf = nullptr;             ///< `ss`'s memory, sized to CUDA0's own layer range after the layer-split search
    cudaStream_t main_stream = nullptr;
    void* main_cs = nullptr;          ///< `main_stream` as the session functions take it
    uint64_t half_stride = 0;         ///< --dump-halves: the floats of one layer's record
    std::FILE* half_dump = nullptr;   ///< --dump-halves: the file
    float* half_stage = nullptr;      ///< --dump-halves: the pinned staging buffer the graphs copy into
    strata::core::Doorbell db;        ///< the GPU's hand-off to the CPU expert pool
    strata::kernels::PleTable ple_table;   ///< the per-layer embedding table (in the model's second GGUF shard)
    /// The residency policy, not --ple-io ram, locked `ple_table` in RAM: the conversation cache may give the lock back
    /// (#4518)
    bool ple_lock_by_policy = false;
    /// strata-qwen4: the bytes its RAM page pool will take (--ram-mib), which the PLE table's residency rule counts in
    /// place of the expert arena; < 0: the arena (every expert's blob)
    int64_t ram_pool_bytes = -1;
    float* d_parts = nullptr;         ///< the CPU pool's expert outputs, K rows, on the device
    std::vector<std::unique_ptr<GpuStage>> stages;   ///< a layer split's later stages, in layer order
    GpuStage* last_st = nullptr;      ///< the last of `stages` (it holds the head), or null without a split
    std::vector<std::pair<int32_t, int32_t>> profile;          ///< CUDA0's (layer, expert) pairs, hottest first
    int64_t split_pf_mib = 0;         ///< a layer split's own prompt buffers per stage, MiB (0: no --prefill chunk)
    std::vector<std::pair<int32_t, int32_t>> profile_all;      ///< a layer split's whole ranking, before stages' shares
    strata::core::MtpDrafter mtp;
    const strata::core::WeightRef* wo = nullptr;   ///< the canonical head's weight (output.weight)
    int64_t n_vocab = 0;
    strata::core::NativeHead native_head;
    std::vector<float> logits;          ///< one row of logits on the host
    float* d_logits = nullptr;          ///< one row of logits on the device
    strata::core::FileExpertSource src;   ///< the experts read from the files in place
    strata::core::ExpertSource* srcp = nullptr;   ///< the source the engine reads experts from (null: none yet)
    /// The CPU expert pool. In an optional because it starts its threads when constructed, after the expert source
    std::optional<strata::kernels::cpu::ExpertPool> cpu_pool;
    /// The CPU-expert lane that answers the verify windows' layers on `cpu_pool` (strata-qwen4: start_lane).
    std::unique_ptr<strata::models::CpuExpertLane> lane;
    strata::core::ExpertCache xcache;   ///< CUDA0's expert cache (VRAM slots)
    /// strata-qwen4: opens `xcache` in the pages of the GPU's page pool, for at most the given number of experts, in
    /// place of the cache's own sizing; load() calls it when it would open the cache, before the profile fills it.
    std::function<bool(int64_t max_experts, std::string& err)> open_expert_pages;
    /// strata-qwen4: opens a layer split's later stage's expert cache `st.cache` in the pages of its card's page pool,
    /// in place of load()'s sizing of it from `st.profile` (load() then fills it as before).  Empty: load() sizes it.
    std::function<bool(GpuStage& st, std::string& err)> open_stage_pages;
    bool auto_cache = false;            ///< --expert-cache auto: the cache was sized to the free VRAM
    /// STRATA_EXPERT_NIBBLE: the prompt chunk before load() adjusted it (an explicit --prefill N must stay N)
    int64_t nib_chunk_asked = 0;
    /// STRATA_EXPERT_NIBBLE: CUDA0's expert cache's converted slots (STRATA_EXPERT_NIBBLE_RECHECK hashes them again)
    strata::core::NibbleCache nib_x;
    std::vector<strata::core::NibbleCache> nib_st;   ///< ... and each layer-split stage's, in `stages` order
    bool reserve_adapted = false;       ///< #496: the auto sizing lowered the reserve so a small card's cache fits
    std::array<strata::core::RemoteExperts, 3> remote_experts;   ///< --expert-cache-remote: the helper GPUs' caches
    strata::core::PeerExperts peer;     ///< --peer-device: the second GPU's expert tier
    Drive drive;                        ///< the CPU pool's adapter, which the layers call with their missed experts
    std::FILE* routing = nullptr;       ///< --dump-routing: the file
    strata::core::PoolFn pool_fn = nullptr;   ///< what a layer calls for its missed experts (null: --no-pool)
    strata::core::HitFn hit_fn = nullptr;     ///< what a layer calls for its cached experts (null: no cache)
    void* pool_user = nullptr;                ///< `pool_fn`'s argument
    strata::core::SessionGraphs gr;     ///< the captured layer graphs (a canonical pack only)

    // build_hit_tables():
    strata::core::SessionLoopScratch loop_scratch;   ///< the token path's pinned staging, reused by every token
    /// Which VRAM slot holds each (layer, expert), `layer * n_expert + expert` (kNotResident: none); empty when the
    /// hits are decided on the host.  With a layer split a slot of the cache of the stage that owns the layer.
    std::vector<int32_t> host_res;
    int32_t* d_res = nullptr;           ///< `host_res` on CUDA0
    int32_t* d_hit_count = nullptr;     ///< the device hit path's count of hits
    strata::core::TokenHits thits;      ///< the device hit path (`on()` false: none)
    /// The experts' hits can be decided on the device: a cache filled from the profile, and the CPU pool on
    bool graph_hits = false;

private:
    struct LoadState;   // src/models/qwen38/model_load.hpp

    // load()'s phases, in the order it runs them. Each returns 0 or main()'s exit status (it has printed the reason).
    /// Applies the process-wide settings in `o`, reads the layer split and checks the options.
    int apply_options(LoadState& ls);
    /// Reads the model's geometry from its file, selects the compiled shape the kernels run, and reads the file's rope
    /// keys and PLE hash constants.
    int read_geometry(LoadState& ls);
    /// Resolves the rope scaling from the flags and the model file's keys, and hands it to the kernels.
    int resolve_rope(LoadState& ls);
    /// Loads the pack's expert layout and checks that every layer's expert formats have GPU kernels.
    int load_expert_layout(LoadState& ls);
    /// Makes the primary device current, readies the helper GPUs' contexts and sets the PCIe share of the missed
    /// experts from a probe of the link.
    int select_devices(LoadState& ls);
    /// Checks the CPU's expert kernels and loads a native pack's token embedding.
    int load_embedding(LoadState& ls);
    /// Lists the canonical tensors that another form serves (`card_skip`), which no card loads.
    int find_skipped_tensors(LoadState& ls);
    /// The layer split's spill walk: when a card of `--layer-split auto` is short of memory, chooses the split from
    /// what each card has free before anything loads, leaving out the cards that cannot hold a share.
    int plan_split_spill(LoadState& ls);
    /// Allocates CUDA0's dense weight arena and loads the pack's weights and the native projections (with an explicit
    /// layer split, of CUDA0's layers only).
    int load_dense_weights(LoadState& ls);
    /// Sets the layer kernels' switches and makes what the layers' graphs capture: the image-position table, the
    /// control vectors, the main stream, the half dump and the doorbell.
    int configure_layers(LoadState& ls);
    /// Opens the per-layer embedding (PLE) table and wires it and its weights into the session, then allocates the CPU
    /// pool's expert outputs.
    int load_ple(LoadState& ls);
    /// --split-skip-if-fits: drops the layer split when CUDA0 alone holds every profiled expert.
    int skip_split_if_fits(LoadState& ls);
    /// Creates a layer split's later stages on their devices: their streams and tables, their PCIe shares and (an
    /// explicit split) their dense weights.
    int create_stages(LoadState& ls);
    /// Reads the expert profile the caches fill from (without one, an order that alternates across the layers).
    int load_expert_profile(LoadState& ls);
    /// Places the layer split's cut points (searching them for `auto`) and gives each stage its layers and its share of
    /// the profile.
    int place_layer_split(LoadState& ls);
    /// `--layer-split auto`: loads each card's dense weights now that its layers are known.
    int load_late_weights(LoadState& ls);
    /// Allocates and initializes the sessions of CUDA0 and of each later stage (the last stage also loads the head).
    int create_sessions(LoadState& ls);
    /// Loads the MTP drafter, the native head and the logits buffer before the expert cache takes the free memory, then
    /// readies the other helper GPUs' contexts.
    int load_drafter_and_head(LoadState& ls);
    /// Reports the GPU, checks that this build has code for it, and opens the experts' source in the model's files.
    int open_expert_source(LoadState& ls);
    /// Starts the CPU expert pool and reports where its threads run.
    int start_cpu_pool(LoadState& ls);
    /// Sizes CUDA0's expert cache (`--expert-cache auto`: from the free memory).
    int size_expert_cache(LoadState& ls);
    /// Opens CUDA0's expert cache, with slots sized per layer or by the profile for a native pack.
    int open_expert_cache(LoadState& ls);
    /// Opens each later stage's expert cache and fills it from its share of the profile.
    int open_stage_caches(LoadState& ls);
    /// STRATA_EXPERT_NIBBLE: refuses the start unless every expert is in VRAM, then seals the expert caches.
    int check_nibble_residency(LoadState& ls);
    /// `--layer-split auto`: checks on the live free memory that every stage can start the prompt path.
    int probe_split_start(LoadState& ls);
    /// Opens the helper GPUs' expert caches (--expert-cache-remote) and the peer GPU's expert tier (--peer-device).
    int open_remote_experts(LoadState& ls);
    /// Connects the layers to the CPU pool's adapter, the GPU hit path, the stage timing and the routing trace.
    int wire_expert_paths(LoadState& ls);
    /// Captures the layer graphs (a canonical pack) and refuses the --no-capture combinations that would run without
    /// the experts or write empty dumps.
    int capture_graphs(LoadState& ls);

    /// Creates the context of a helper GPU `dev`'s expert cache; false after saying why it could not.
    bool ready_remote_context(int dev);
    /// Loads a layer split's later stage's dense weights on its device (the caller has made it current): the model-wide
    /// tensors (all but `wide_skip`) in one arena, then the layers it runs, [lb, le); false after saying why not.
    bool load_stage_weights(GpuStage& st, int64_t lb, int64_t le, const std::set<std::string>& wide_skip);
    /// Gets the device memory a layer split's card `dev` (-1: the current one) has for its session and expert cache
    /// after its reserve: a later stage's (`later`), the one with the drafter (`drafter`); `search`: for the split
    /// search, which keeps no room for the prompt buffers.
    int64_t get_stage_room(int dev, bool later, bool drafter, bool search = false) const;

    strata::core::NativeEmbed native_embed;   ///< the native pack's embedding table, which set_native_embed points to
    std::vector<float> ple_emb_host;          ///< the per-layer embedding row `ss.ple` stages on the host
};

/// Allocates the hand-offs of a layer split's verify windows (`hand`: one per boundary between stages, of `rows` rows
/// of geometry `g`), zeroed, in mapped page-locked memory that a stage on any card reads; false when one did not fit.
bool alloc_split_handoffs(const strata::core::ModelGeometry& g, int rows, std::vector<float*>& hand);
/// Round 0216 (STRIX-NEXT): true on an integrated GPU (a Strix Halo) whose expert complement is page-locked in RAM.  There the free figure the
/// serve checks read counts that pinned memory about twice (the figure is the driver's hipMemGetInfo, src/core/device.cu only lowers it by the DXGI
/// budget gap: 12,244 MiB after the cache, then 2.0 x the complement + 691 MiB less once it is pinned; RESULTS-STRIX2.md), so it reads 0 on a start
/// that works and a larger --vram-reserve-mib only moves experts from the cache into the complement.  The checks say so instead of advising a reserve.
/// Set by Model::pin_resident_experts; read by the serve loop's VRAM checks.
extern std::atomic<bool> g_uma_pinned_complement;
/// Tells whether a start short of VRAM may be moved off the GPU (strata/core/spill_gate.hpp): a discrete card only,
/// not an integrated GPU (Strix Halo and the other APUs share the host's RAM).
bool spill_discrete_gpu();
/// Gets " (N MiB of M MiB VRAM free on this GPU)" for an allocation's failure message (clears the CUDA error first).
std::string vram_free_note();
/// Gets the share (%) of an expert cache's slots the prompt path may borrow with --prefill auto.
int64_t get_auto_lend_pct();
/// Prints the VRAM left after a step of the startup when STRATA_TRACE is set (and checks the device with 2).
void mem_mark(const char* where);
/// Tells whether PcieAuto also refines a layer split's shares (strata/core/pcie_share_rule.hpp: on for a discrete
/// CUDA card, opt-in STRATA_PCIE_AUTO_SPLIT=1 on HIP and an integrated GPU).
bool pcie_auto_split_ok();
/// Gets the share of a layer's missed experts that a link of `link_gbps` GB/s should carry against a CPU pool computing
/// `pool_gbps` GB/s of expert bytes: strata/core/pcie_share_rule.hpp's rule with this computer's ceiling and pool
/// factor (0.2.10.1 on a discrete card: ceiling 0.95 and a factor falling with the pool rate - 2 workers 31 -> 63 tok/s,
/// 4 workers 56 -> 79; an integrated GPU, whose "link" is the shared memory, and STRATA_DEFAULTS=026 keep 0.60 and
/// 1.85; STRATA_PCIE_SHARE_MAX / STRATA_PCIE_K_RULE=0 or 1 set either by hand).
double get_pcie_share(double link_gbps, double pool_gbps);
/// Tells whether the HIP defaults of the decode speed push apply to the current card (gfx12; always on CUDA).
bool decode_defaults_arch_ok();
/// Sets strata-qwen4's default --expert-skip-hack (strata::core::set_expert_skips): the picks after each token's first
/// 7 (3 of Qwen3.8's 10) may be left out when they are missing from the GPU, where the card and the serving
/// configuration allow it, else none. Logs the choice with the prefix `who`. `gpu_experts` is the total planned
/// capacity of the engine's expert caches, which fill on demand. Used by strata-qwen4's start-up when no setting gives
/// the skip.
void set_expert_skip_default(const Model& m, int64_t gpu_experts, const char* who);
/// Refines the share of the missed experts that the PCIe link carries from what the CPU pool measures in the first
/// decode windows (0.1.42; CUDA serve without --pcie-frac).  The balance share is link / (link + CPU rate): the link
/// is the start-up probe, the CPU rate the expert bytes over the pool's wall time per missed expert
/// (ExpertDispatch::ms_run / multi_misses).  The best shares measured with the route tail skip on (RTX 3060 0.15-0.20,
/// Tesla P100 0.20, RTX A4000 flat from 0.15 to 0.40; the 0.1.41 rule gave 0.55, 0.29, 0.30) lie within one 0.05 step
/// of link / (link + 1.85 x pool rate).  Three updates at most (after 48, then 96 and 96 more windows), each rounded to
/// 0.05, so a noisy window cannot move the share by less than a step and it stops moving after the third.
/// STRATA_PCIE_FRAC_DEFAULT=old keeps the 0.1.41 rule.  Used by strata-qwen4
/// (paged_model.cpp).
struct PcieAuto {
    bool on = false;
    double link_gbps = 0.0, blob_bytes = 0.0;   ///< the probed link; the experts' mean blob size
    double mark_ms = 0.0;
    int64_t mark_jobs = 0;
    double acc_ms = 0.0;
    int64_t acc_jobs = 0;
    int acc_win = 0, updates = 0;
    void mark(double ms_run, int64_t jobs) { mark_ms = ms_run; mark_jobs = jobs; }
    /// After a decode window: gets the new share, or -1 while there is nothing to change.  `tc_us`/`rate` get the
    /// reading (microseconds per missed expert, GB/s of expert bytes).
    double window(double ms_run, int64_t jobs, double cur, double* tc_us, double* rate) {
        if (!on) return -1.0;
        acc_ms += ms_run - mark_ms;
        acc_jobs += jobs - mark_jobs;
        mark(ms_run, jobs);
        ++acc_win;
        if (acc_win < (updates == 0 ? 48 : 96)) return -1.0;
        if (acc_jobs < 300) {          // too few missed experts to read the pool's speed (everything hits): look again
            if (acc_win >= 2000) on = false;
            return -1.0;
        }
        const double tc = acc_ms * 1000.0 / (double) acc_jobs;
        acc_ms = 0.0;
        acc_jobs = 0;
        acc_win = 0;
        if (++updates >= 3) on = false;
        if (!(tc > 1.0) || !(blob_bytes > 0.0) || !(link_gbps > 0.0)) return -1.0;
        const double r = blob_bytes / (tc * 1e-6) / 1e9;
        const double f = get_pcie_share(link_gbps, r);
        *tc_us = tc;
        *rate = r;
        return std::fabs(f - cur) < 0.025 ? -1.0 : f;
    }
};
#if !defined(_WIN32)
/// Tells whether `path` is on a rotational disk (1), not (0) or unknown (-1), from sysfs; `dev` gets the disk's name.
int on_rotational_disk(const std::string& path, std::string& dev);
#endif

}  // namespace strata::qwen38
