// src/common/serve/paged_start.cpp - what every model's start does before the paged engine runs it (paged_engine.hpp,
// "a model's start"): the engine's own options, the runtime's environment, the cards' links, the pools' sizes.
#include "strata/base/settings.hpp"
#include "strata/common/serve/paged_engine.hpp"

#include "strata/base/gpu/links.hpp"
#include "strata/base/gpu/memory_info.hpp"
#include "strata/base/gpu/on_device.hpp"
#include "strata/base/gpu/runtime.hpp"
#include "strata/base/gpu/vmm.hpp"
#include "strata/base/platform/io_priority.hpp"
#include "strata/base/platform/memory_manager.hpp"
#include "strata/common/experts/card_rules.hpp"
#include "strata/common/experts/split_rules.hpp"
#include "strata/common/serve/chunk_pieces.hpp"
#include "strata/common/serve/request.hpp"
#include "strata/common/serve/protocol.hpp"
#include "strata/common/settings_list.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <new>
#include <set>
#include <thread>
#include <tuple>

namespace strata::serve {

/// The bytes each way that measure a GPU's link to RAM at start: the old engine's probe's burst (probe_pcie_h2d_gbps
/// in src/models/qwen38/model.cpp), about 10 ms on PCIe 4.0 x16 and 90 ms on 3.0 x4.
constexpr size_t kLinkProbeBytes = 256ull << 20;

namespace {
/// Gets a GPU pool's chunk of the bytes asked for and sets `outside` when Windows put (some of) it outside an
/// integrated GPU's dedicated memory (ChunkMemory::is_outside); null on allocation or watched-reading failure.
using TakeChunk = std::function<uint8_t*(uint64_t bytes, bool& outside)>;
strata::core::ChunkMemory track_outside(strata::core::ChunkMemory memory, TakeChunk take);
/// Per integrated GPU: every program's bytes in its dedicated memory when a pool's chunk last landed outside it.
std::map<int, uint64_t> share_tops;
std::mutex share_tops_mutex;   ///< guards share_tops

/// Tells whether the memory a GPU pool takes lands outside integrated GPU `dev`'s dedicated memory: Windows puts what
/// no longer fits there in the system RAM the GPU shares, where it is slower.  Memory did when this process's bytes in
/// the GPU's apertures (read_share_use) grew by half its size or more with it. Lagging counters or concurrent frees
/// can hide a spill, and unrelated aperture allocations can look like one;
/// get_share_top then gets what every program held in the dedicated memory before it.  How full the dedicated memory
/// gets depends on the allocations' sizes and on the other programs, so each growth finds it anew.  Used by
/// get_gpu_chunk_memory and DedicatedHold.
class ShareWatch {
public:
    /// Starts watching integrated GPU `dev`; other GPUs need no landing check.
    ShareWatch(int dev, bool watched)
        : dev_(dev), watched_(watched), reading_(!watched || strata::core::read_share_use(dev, last_)) {}

    /// Sets `outside` for the bytes taken since the previous reading; false when a watched reading fails.
    bool read_landing(uint64_t bytes, bool& outside) {
        outside = false;
        if (!watched_)
            return true;
        strata::platform::GpuLocalMemory now;
        if (!reading_ || !(reading_ = strata::core::read_share_use(dev_, now)))
            return false;
        outside = now.mine_elsewhere >= last_.mine_elsewhere &&
                  now.mine_elsewhere - last_.mine_elsewhere >= (bytes + 1) / 2;
        if (outside) {   // the latest spill: a growth's last one is where its smallest pieces stopped fitting
            const std::lock_guard<std::mutex> lock(share_tops_mutex);
            share_tops[dev_] = last_.all;
        }
        last_ = now;
        return true;
    }

private:
    int dev_;
    strata::platform::GpuLocalMemory last_;   ///< the reading before the next physical piece
    bool watched_;
    bool reading_;
};
strata::core::LinkSpeed get_host_link(int dev);
void print_memory_speeds_if_asked(const std::string& program, const PagedCard& card);
double measure_ram_gbps(size_t bytes);
}  // namespace

int take_paged_options(int& argc, char** argv, const std::string& program, PagedSettings& s) {
    if (strata::print_settings_if_asked(argc, argv, program))
        return 0;
    strata::report_unknown_settings(program);
    if (!strata::take_setting_args(argc, argv, program))
        return 2;
    if (strata::settings().is_on("raise-io-priority", false))
        strata::platform::restore_normal_io_priority();
    s.gpu_experts_only = strata::settings().is_on("gpu-experts-only", false);
    s.step.lookahead = s.step.concurrent = s.step.model_lookahead = -1;   // chosen after reading unless given
    if (const std::string why = read_paged_settings(strata::settings(), s); !why.empty()) {
        std::fprintf(stderr, "error: %s: %s\n", program.c_str(), why.c_str());
        return 2;
    }
    return -1;
}

void set_planned_draft_defaults(PagedSettings& s, bool has_drafter) {
    // (with one guess the next step can be launched early, which lookups of many rows would prevent)
    if (has_drafter && s.step.lookahead != 1 && strata::settings().text("suffix-draft") == nullptr)
        s.suffix_draft = 3;
    if (s.step.lookahead < 0)
        s.step.lookahead = has_drafter || s.suffix_draft > 0 || s.lookup_chain > 0 ? 7 : 0;
}

std::string read_paged_settings(const strata::Settings& from, PagedSettings& s) {
    s.tokens_min = from.i64_or("tokens-min", s.tokens_min);
    s.tokens_max = from.i64_or("tokens-max", s.tokens_max);
    s.conversation_context = from.i64_or("max-context-live", s.conversation_context);
    s.vram_conversations = from.i64_or("vram-conversations", s.vram_conversations);
    s.conversation_idle_seconds = from.i64_or("conversation-idle-seconds", s.conversation_idle_seconds);
    s.decode_share_percent = std::clamp<int64_t>(from.i64_or("decode-share-percent", s.decode_share_percent), 0,
                                                 INT32_MAX);
    s.prompt_turn_ms = std::clamp<int64_t>(from.i64_or("prompt-turn-ms", s.prompt_turn_ms), 0, INT32_MAX);
    s.ram_mib = from.i64_or("ram-mib", s.ram_mib);
    s.vram_reserve_mib = from.i64_or("vram-reserve-mib", s.vram_reserve_mib);
    s.ssd_pause_mib = from.i64_or("ssd-pause-mib", s.ssd_pause_mib);
    s.step.rows = (int) std::clamp<int64_t>(from.i64_or("rows", s.step.rows), 0, INT32_MAX);
    s.step.lookahead = (int) std::clamp<int64_t>(from.i64_or("lookahead", s.step.lookahead), -1, INT32_MAX);
    s.step.lookup_rows = (int) std::clamp<int64_t>(from.i64_or("lookup-rows", s.step.lookup_rows), 1,
                                                   strata::spec::DraftPolicy::kMaxT);
    s.step.concurrent = (int) std::clamp<int64_t>(from.i64_or("concurrent", s.step.concurrent), -1, INT32_MAX);
    if (const int64_t mtp_rows = from.i64_or("mtp-max-t", 0); mtp_rows > 0)
        s.step.model_lookahead = (int) std::min<int64_t>(mtp_rows - 1, 7);
    s.lookup_chain = std::clamp<int64_t>(from.i64_or("lookup-chain", s.lookup_chain), 0, 7);
    s.lookup_chain_min = std::clamp<int64_t>(from.i64_or("lookup-chain-min", s.lookup_chain_min), 3, INT32_MAX);
    s.suffix_draft = std::clamp<int64_t>(from.i64_or("suffix-draft", s.suffix_draft), 0, INT32_MAX);
    if (from.text("expert-skip-hack") != nullptr)
        s.expert_skip_hack = from.i64_or("expert-skip-hack", 0);
    s.expert_drop_pct_hack = from.i64_or("expert-drop-pct-hack", s.expert_drop_pct_hack);
    s.disk_skip_hack = from.i64_or("disk-skip-hack", s.disk_skip_hack);
    s.route_prior_pct = from.i64_or("route-prior-pct", s.route_prior_pct);
    s.draft_confidence_pct = from.i64_or("draft-confidence-pct", s.draft_confidence_pct);
    s.draft_cumulative_pct = from.i64_or("draft-cumulative-pct", s.draft_cumulative_pct);
    if (const char* v = from.text("pause-dir"))
        s.pause_dir = v;
    // the settings that take one of a few words: (setting, its value given, its value now, the words)
    std::string drafter = s.drafter_auto ? "auto" : s.drafter ? "on" : "off", save = s.save_on_shutdown ? "on" : "off";
    std::string profile = s.step_profile ? "on" : "off", overlap = s.adapt_overlap ? "on" : "off";
    const char* profile_given = from.text("step-profile");   // (also 1 or 0)
    if (profile_given != nullptr && (profile_given == std::string("1") || profile_given == std::string("0")))
        profile_given = profile_given[0] == '1' ? "on" : "off";
    for (const auto& [name, given, word, words] :
         {std::tuple{"copy-back", from.text("copy-back"), &s.copy_back, "auto|on|off"},
          {"remote-experts", from.text("remote-experts"), &s.remote_experts, "auto|on|off"},
          {"prompt-order", from.text("prompt-order"), &s.prompt_order, "auto|layer|chunk"},
          {"drafter", from.text("drafter"), &drafter, "auto|on|off"},
          {"save-on-shutdown", from.text("save-on-shutdown"), &save, "on|off"},
          {"step-profile", profile_given, &profile, "on|off"},
          {"adapt-overlap", from.text("adapt-overlap"), &overlap, "on|off"}}) {
        if (given != nullptr)
            *word = given;
        if (word->find('|') != std::string::npos ||
            ("|" + std::string(words) + "|").find("|" + *word + "|") == std::string::npos)
            return std::string(name) + " takes " + words + ", not " + *word;
    }
    s.drafter_auto = drafter == "auto";
    if (!s.drafter_auto)   // (auto keeps the drafter as it is loaded now, for steer_drafter to change)
        s.drafter = drafter == "on";
    s.save_on_shutdown = save == "on";
    s.step_profile = profile == "on";
    s.adapt_overlap = overlap == "on";
    if (const char* v = from.text("draft-rule")) {
        strata::kernels::DraftRule rule;
        if (!strata::kernels::parse_draft_rule(v, rule))
            return std::string("draft-rule takes ") + strata::kernels::kDraftRuleChoices + ", not " + v;
        s.draft_rule = rule;
    }
    if (const char* v = from.text("batch-groups")) {
        const std::string groups = std::strcmp(v, "auto") == 0 ? "0" : v;
        if (groups.empty() || groups.find_first_not_of("0123456789") != std::string::npos ||
            (s.batch_groups = std::strtoll(groups.c_str(), nullptr, 10)) > INT32_MAX)
            return "batch-groups takes auto (or 0) or a whole number of groups";
    }
    if (from.text("expert-popularity-decay") != nullptr &&
        !((s.popularity_decay = from.double_or("expert-popularity-decay", 0)) > 0 && s.popularity_decay <= 1))
        return "expert-popularity-decay takes a factor above 0 and at most 1";
    if (const int64_t half_life = from.i64_or("expert-half-life", -1); half_life != -1) {   // (-1: as unset)
        if (half_life < -1 || half_life > INT32_MAX)
            return "expert-half-life takes decode steps from 0 (never fades) to " + std::to_string(INT32_MAX);
        s.popularity_decay = get_popularity_decay(half_life);
    }
    if (std::string err; from.text("gpu-mib") != nullptr && !parse_i64_list(from.text("gpu-mib"), s.gpu_mib, err))
        return "gpu-mib takes MiB, one per card of a layer split: " + err;
    if (s.vram_reserve_mib < 0 || s.vram_reserve_mib > INT32_MAX)
        return "vram-reserve-mib takes MiB from 0 to " + std::to_string(INT32_MAX);
    // (the model's experts per token bound the counts only once it is loaded)
    if (std::min(s.disk_skip_hack, s.expert_drop_pct_hack) < -1 || s.expert_drop_pct_hack > 100)
        return "disk-skip-hack takes 0 (off) or more experts, expert-drop-pct-hack 0 (off) to 100";
    if (s.route_prior_pct < -1 || s.route_prior_pct > 10000)
        return "route-prior-pct takes 0 (off) to 10000";
    if (std::min(s.draft_confidence_pct, s.draft_cumulative_pct) < -1 ||
        std::max(s.draft_confidence_pct, s.draft_cumulative_pct) > 100)
        return "draft-confidence-pct and draft-cumulative-pct take 0 to 100";
    return {};
}

void set_paged_runtime_env(const PagedSettings& s, bool hops_possible, bool drafts_beside_early_windows) {
#if defined(STRATA_USE_HIP) && defined(_WIN32)
    // ROCclr on Windows keeps freed memory in its resource cache and gives none of it back (on the Strix Halo, 8 GiB
    // freed with hipHostFree or hipFree stayed taken from Windows' RAM), so the pools could not shrink
    strata::settings().set_default("GPU_RESOURCE_CACHE_SIZE", "0");
#endif
    // A hop needs a free queue beside the owner's spinning verify window. Extra queues are requested only for
    // separate GPUs: same-GPU stages cannot hop (get_hop_refusal). Whether separate NVIDIA cards need the extra
    // connections remains to be measured on an NVIDIA PC.
    if (s.remote_experts != "off" && hops_possible) {
        strata::settings().set_default("GPU_MAX_HW_QUEUES", "16");
        strata::settings().set_default("CUDA_DEVICE_MAX_CONNECTIONS", "32");
    }
    // A drafter's pass needs one too beside a window launched early, which spins at its gate until the host stages
    // its inputs: on HIP, a drafter stream that shares the window's hardware queue waits behind it, and the host behind
    // the drafter (Strix Halo, Qwen3.6, the parity tool: 4 of 4 starts ended at the window's 30 s gate with the
    // default queues, 0 of 1 with 16). Unknown on NVIDIA, so only HIP's queues are raised.
#if defined(STRATA_USE_HIP)
    if (drafts_beside_early_windows)
        strata::settings().set_default("GPU_MAX_HW_QUEUES", "16");
#else
    (void) drafts_beside_early_windows;
#endif
    // Each model reads its switch at its first prompt (STRATA_LM_HIP: Qwen3.8's opt-in on AMD); one the user set wins.
    if (s.prompt_order != "auto")
        for (const char* name : {"prefill-layer-major", "ds4-layer-major", "lm-hip"})
            strata::settings().set_default(name, s.prompt_order == "layer" ? "1" : "0");
}

PagedCard& add_paged_card(PagedCards& cards, int dev, int64_t lb, int64_t le, const std::string& program,
                          uint64_t expert_bytes) {
    get_protocol().set_doing("Setting up the memory pools");
    PagedCard& card = cards.emplace_back();
    card.index = cards.size() - 1;
    card.dev = dev;
    card.lb = lb;
    card.le = le;
    const bool shared = std::any_of(cards.begin(), cards.end() - 1, [&](const PagedCard& c) { return c.dev == dev; });
    card.id = "gpu" + std::to_string(dev) + (shared ? "." + std::to_string(card.index) : "");
    const strata::core::LinkSpeed link = card.link = get_host_link(dev);
    card.refill_batch = strata::core::get_refill_batch(link, expert_bytes, kRefillBudgetMs, kRefillBatch);
    std::fprintf(stderr, "%s: %s's link to RAM: %.1f GB/s to the GPU, %.1f GB/s back, %.3f ms a round trip\n",
                 program.c_str(), card.id.c_str(), link.to_gbps, link.from_gbps, link.latency_ms);
    print_memory_speeds_if_asked(program, card);
    card.layer_ms = strata::program::split_rules::get_layer_ms(strata::core::get_card_speed(dev));
    return card;
}

std::function<strata::core::MemoryLabel(strata::core::ExpertKey, uint64_t)> get_expert_labels(int64_t n_layers) {
    return [n_layers](strata::core::ExpertKey key, uint64_t bytes) {
        return strata::core::MemoryLabel{key.layer >= n_layers ? "drafter_experts" : "experts", "",
            strata::core::get_expert_memory_label(key.layer, bytes)};
    };
}

CardPoolPlan plan_card_pool(const PagedCard& card, const PagedSettings& s, const strata::core::StateLayout& layout,
                            int64_t max_context, uint64_t page_bytes, const std::vector<uint64_t>& blob_bytes,
                            const std::vector<strata::core::ExpertKey>& ranking, int64_t max_experts, uint64_t keep,
                            uint64_t weights) {
    uint64_t most = get_conversation_bytes(layout, max_context, page_bytes);
    for (size_t i = 0; i < ranking.size() && (int64_t) i < max_experts; ++i)
        most += (blob_bytes[(size_t) ranking[i].layer] + page_bytes - 1) / page_bytes * page_bytes;
    CardPoolPlan plan;
    plan.gpu_mib = s.get_gpu_mib(card.index);
    plan.room = get_gpu_room(card.dev, keep);
    plan.weights = weights;
    const uint64_t asked = plan.gpu_mib >= 0 ? (uint64_t) plan.gpu_mib << 20 : 0;
    plan.bytes = plan.gpu_mib >= 0 ? std::min(asked - std::min(asked, weights), plan.room) : std::min(plan.room, most);
    plan.config.page_bytes = page_bytes;
    plan.config.chunk_bytes = get_chunk_bytes(plan.bytes, page_bytes);
    plan.config.tokens_min = std::clamp<int64_t>(s.tokens_min, 0, max_context);
    return plan;
}

std::string fill_split_cuts(SplitStages& stages, const PagedSettings& s, uint64_t keep,
                            const strata::core::LayerSizes& sizes, std::vector<int32_t> ranked_layers,
                            const std::string& program) {
    const std::vector<int>& devices = stages.devices;
    const int64_t n_layers = (int64_t) sizes.expert.size();
    if (!stages.cuts.empty())
        return find_cuts_problem(stages.cuts, devices.size(), n_layers);
    std::vector<uint64_t> pools;
    std::vector<double> layer_ms, links;
    for (size_t i = 0; i < devices.size(); ++i) {
        const int dev = devices[i];
        const int64_t mib = s.get_gpu_mib(i);
        pools.push_back(mib < 0 ? get_gpu_room(dev, keep) / std::count(devices.begin(), devices.end(), dev) :
                                  (uint64_t) mib << 20);
        layer_ms.push_back(strata::program::split_rules::get_layer_ms(strata::core::get_card_speed(dev)));
        links.push_back(get_host_link(dev).to_gbps);
    }
    strata::core::SplitProblem problem =
        strata::core::make_paged_split_problem(sizes, pools, layer_ms, links, 1, s.tokens_min);
    problem.ranked_layers = std::move(ranked_layers);
    const std::string prefix = program + ": layer split auto: ";
    const strata::core::SplitPlan plan = strata::core::plan_layer_split(problem, prefix.c_str());
    strata::core::print_layer_split(plan, problem.ranked_layers.size(), prefix.c_str());
    stages.cuts = plan.cuts;
    return find_cuts_problem(stages.cuts, devices.size(), n_layers);
}

strata::core::ChunkMemory get_gpu_chunk_memory(int dev, uint64_t chunk_bytes, bool zeroed) {
    strata::core::ChunkMemory memory;
    memory.copy = [dev](uint8_t* to, const uint8_t* from, uint64_t n) {
        const strata::core::OnDevice on(dev);
        return strata::core::gpu_copy(to, from, (size_t) n);
    };
    const strata::core::OnDevice on(dev);
    std::string name;
    uint64_t total = 0, free = 0;
    bool unified = false;
    strata::core::read_gpu_memory(dev, name, total, free, unified);
    strata::platform::GpuLocalMemory share;
    const bool watched = strata::core::read_share_use(dev, share);
    if (watched)
        memory.get_own_room = [dev] { return get_dedicated_room(dev); };
    auto range = std::make_shared<strata::core::VmmRange>();
    const uint64_t granularity = strata::core::vmm_min_granularity();
    if (granularity > 0 && chunk_bytes % granularity == 0 && range->reserve(total, chunk_bytes)) {
        memory.contiguous = true;
        memory.free = [dev, range](uint8_t* p) {
            const strata::core::OnDevice on(dev);
            strata::core::get_memory_manager().remove(p);
            range->free_chunk((int64_t) ((uint64_t) (p - range->base()) / range->chunk_bytes()));
        };
        // the lowest chunk not mapped; on an integrated GPU under Windows, in pieces (take_chunk_in_pieces)
        return track_outside(std::move(memory), [dev, zeroed, watched, range](uint64_t n, bool& outside) -> uint8_t* {
            const strata::core::OnDevice on(dev);
            int64_t i = 0;
            while (i < range->chunks() && range->mapped(i))
                ++i;
            if (n != range->chunk_bytes() || i == range->chunks())
                return nullptr;
            const auto take = [&](uint64_t piece_bytes) {
                ShareWatch watch(dev, watched);
                bool any_outside = false;
                if (!range->map_pieces(i, piece_bytes, [&](uint8_t* piece, uint64_t bytes) {
                        if (zeroed && !(strata::core::gpu_memset_async(piece, 0, (size_t) bytes, nullptr) &&
                                        strata::core::gpu_stream_synchronize(nullptr)))
                            return false;
                        bool piece_outside = false;
                        if (!watch.read_landing(bytes, piece_outside))
                            return false;
                        any_outside |= piece_outside;
                        return true;
                    }))
                    return ChunkLanding::none;
                return any_outside ? ChunkLanding::outside : ChunkLanding::inside;
            };
            const ChunkLanding landing =
                watched ? take_chunk_in_pieces(n, take, [&] { range->free_chunk(i); }) : take(n);
            if (landing == ChunkLanding::none)
                return nullptr;
            outside = landing == ChunkLanding::outside;
            uint8_t* p = range->base() + (uint64_t) i * n;
            strata::core::get_memory_manager().add(p, n, "gpu" + std::to_string(dev), {});
            return p;
        });
    }
    memory.free = [dev](uint8_t* p) {
        const strata::core::OnDevice on(dev);
        strata::core::gpu_free(p);
    };
    return track_outside(std::move(memory), [dev, zeroed, watched](uint64_t n, bool& outside) {
        const strata::core::OnDevice on(dev);
        ShareWatch watch(dev, watched);
        // Adapters initialize pages on use; touching free runs can page active weights out under WDDM.
        auto* p = (uint8_t*) (zeroed ? strata::core::gpu_alloc_zeroed((size_t) n) :
                                      strata::core::gpu_alloc((size_t) n));
        if (p != nullptr && !watch.read_landing(n, outside)) {
            strata::core::gpu_free(p);
            return (uint8_t*) nullptr;
        }
        return p;
    });
}

std::optional<uint64_t> get_share_top(int dev) {
    strata::platform::GpuLocalMemory share;
    if (!strata::core::read_share_use(dev, share))
        return std::nullopt;
    const std::lock_guard<std::mutex> lock(share_tops_mutex);
    const auto it = share_tops.find(dev);
    return it != share_tops.end() ? it->second : share.size;
}

bool has_found_share_end(int dev) {
    const std::lock_guard<std::mutex> lock(share_tops_mutex);
    return share_tops.count(dev) > 0;
}

std::optional<uint64_t> get_dedicated_room(int dev) {
    strata::platform::GpuLocalMemory share;
    const std::optional<uint64_t> top = get_share_top(dev);
    if (!top || !strata::core::read_share_use(dev, share))
        return std::nullopt;
    return *top - std::min(*top, share.all);
}

DedicatedHold::DedicatedHold(int dev, uint64_t bytes) : dev_(dev) {
    strata::platform::GpuLocalMemory share;
    if (bytes == 0 || !strata::core::read_share_use(dev, share))
        return;
    const strata::core::OnDevice on(dev);
    ShareWatch watch(dev, true);
    const auto free_piece = [](void* p) { strata::core::gpu_free(p); };
    try {
        while ((uint64_t) pieces_.size() * kPieceBytes < bytes) {
            std::unique_ptr<void, decltype(free_piece)> piece(strata::core::gpu_alloc(kPieceBytes), free_piece);
            bool outside = false;
            if (!piece || !watch.read_landing(kPieceBytes, outside) || outside)
                break;
            pieces_.push_back(piece.get());
            piece.release();
        }
    } catch (...) {
        for (void* held : pieces_)
            strata::core::gpu_free(held);
        throw;
    }
}

DedicatedHold::~DedicatedHold() {
    const strata::core::OnDevice on(dev_);
    for (void* piece : pieces_)
        strata::core::gpu_free(piece);
}

uint64_t get_conversation_bytes(const strata::core::StateLayout& layout, int64_t tokens, uint64_t page_bytes) {
    uint64_t bytes = layout.bytes_for(tokens);
    for (const strata::core::StateRegion& r : layout.regions)
        bytes += strata::core::choose_block_pages(r, page_bytes) * page_bytes;
    return bytes;
}

uint64_t get_chunk_bytes(uint64_t pool_bytes, uint64_t page_bytes) {
    const uint64_t granularity = strata::core::vmm_min_granularity();
    const uint64_t unit = granularity > 0 ? std::lcm(page_bytes, granularity) : page_bytes;
    return std::max<uint64_t>(std::min(kChunkBytes, pool_bytes) / unit, 1) * unit;
}

void say_gpu_pool(const std::string& program, const PagedCard& card, const CardPoolPlan& plan) {
    const strata::core::PagePool& pool = card.experts.pool();
    char capped[128] = "";
    if (plan.gpu_mib >= 0 && ((uint64_t) plan.gpu_mib << 20) > plan.room + plan.weights)
        std::snprintf(capped, sizeof capped, "; --gpu-mib %lld asked for more than the GPU has room for",
                      (long long) plan.gpu_mib);
    const std::string layers =
        card.le > card.lb ? "layers " + std::to_string(card.lb) + "-" + std::to_string(card.le - 1) : "no layers";
    std::fprintf(stderr, "%s: the page pool of %s (%s): %.2f GiB (of %.2f GiB it could take) beside "
                         "%.2f GiB of dense weights, in chunks "
                         "of %.0f MiB%s, pages of %llu bytes, for the experts and the conversations, %lld tokens of it "
                         "kept for the conversations%s\n",
                 program.c_str(), card.id.c_str(), layers.c_str(),
                 (double) pool.report().total.bytes / 1073741824.0, (double) plan.room / 1073741824.0,
                 (double) plan.weights / 1073741824.0,
                 (double) pool.chunk_bytes() / 1048576.0,
                 card.experts.is_contiguous() ? " mapped back to back in one virtual range" : "",
                 (unsigned long long) pool.page_bytes(),
                 (long long) pool.tokens_min(), capped);
}

std::string get_gpu_pool_error(const PagedCard& card, const CardPoolPlan& plan, const std::string& err) {
    char text[160];
    std::snprintf(text, sizeof text, "the page pool of %s did not open with %.2f GiB (the GPU had room for %.2f GiB): ",
                  card.id.c_str(), (double) plan.bytes / 1073741824.0, (double) plan.room / 1073741824.0);
    return text + err + ". Close other programs, or ask for a smaller pool (--gpu-mib)";
}

int run_paged_main(const char* program, int (*run)(int, char**), int argc, char** argv) {
    // Other programs can take memory between the startup checks and allocations.
    try {
        return run(argc, argv);
    } catch (const std::bad_alloc&) {
        std::fprintf(stderr, "error: %s: out of memory: a RAM allocation failed. "
#if defined(_WIN32)
                             "Check the Windows commit limit (RAM and the page file). "
#endif
                             "Close other programs, or ask for smaller pools (--gpu-mib, --ram-mib)\n", program);
        return 1;
    }
}

uint64_t get_ram_pool_bytes(const PagedSettings& s, uint64_t headroom, uint64_t most) {
    return s.ram_mib < 0 ? std::min(get_ram_room(headroom), most) : (uint64_t) s.ram_mib << 20;
}

strata::core::PagePoolConfig get_ram_pool_config(const PagedCard& card) {
    strata::core::PagePoolConfig config;
    config.page_bytes = card.experts.pool().page_bytes();
    config.chunk_bytes = kChunkBytes / config.page_bytes * config.page_bytes;
    return config;
}

std::vector<strata::core::ExpertKey> get_ram_ranking(const std::vector<strata::core::ExpertKey>& profile,
                                                     const std::vector<uint64_t>& blob_bytes, int64_t n_expert) {
    const auto at = [&](int64_t l, int64_t e) { return (size_t) (l * n_expert + e); };
    std::vector<strata::core::ExpertKey> ranking = profile;
    std::vector<uint8_t> ranked(blob_bytes.size() * (size_t) n_expert, 0);
    for (const strata::core::ExpertKey& k : profile)
        ranked[at(k.layer, k.expert)] = 1;
    for (int32_t l = 0; l < (int32_t) blob_bytes.size(); ++l)
        for (int32_t e = 0; e < (int32_t) n_expert; ++e)
            if (!ranked[at(l, e)])
                ranking.push_back({l, e});
    return ranking;
}

bool open_ram_pool(const std::string& program, const PagedSettings& s, strata::core::ExpertFiles& files,
                   uint64_t headroom, int ring, const strata::core::StateLayout& layout, PagedCards& cards,
                   const std::vector<uint64_t>& blob_bytes, int64_t n_expert,
                   const std::vector<strata::core::ExpertKey>& profile, const std::vector<const uint8_t*>& gpu_bytes,
                   uint64_t prompt_bytes, strata::core::RamExperts& ram, std::string& err) {
    uint64_t every = 0;
    for (const uint64_t b : blob_bytes)
        every += b * (uint64_t) n_expert;
    const uint64_t bytes = get_ram_pool_bytes(
        s, headroom, every + (uint64_t) ring * *std::max_element(blob_bytes.begin(), blob_bytes.end()));
    const auto open_t0 = std::chrono::steady_clock::now();
    strata::core::PagePoolConfig config = get_ram_pool_config(cards.front());
    // (a lent run stays inside one chunk: the RAM's chunks are separate allocations)
    config.chunk_bytes = std::max(config.chunk_bytes, (prompt_bytes + config.page_bytes - 1) / config.page_bytes *
                                                          config.page_bytes);
    if (!ram.open(files, bytes, ring, layout, config, blob_bytes, n_expert,
                  get_ram_ranking(profile, blob_bytes, n_expert), err))
        return false;
    const double open_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - open_t0).count();
    // the best of three: on the Strix Halo single copies measured 3.3 to 57 GB/s, single SSD reads 0.3 to 2.4 GB/s
    double ssd = 0;
    std::vector<double> back(cards.size(), 0.0);
    for (int round = 0; round < 3; ++round) {
        ssd = std::max(ssd, ram.time_ssd_reads(round));
        // each card over its own link (an RTX 3060 on x4 copies at a quarter of a 3080's x16)
        for (const PagedCard& card : cards) {
            const strata::core::OnDevice on(card.dev);
            // (no more than its first chunk holds: a small GPU pool's chunk is smaller than the staging ring)
            const uint64_t timed = std::min(ram.ring_bytes(), card.experts.pool().chunk_bytes());
            back[card.index] = std::max(back[card.index], ram.time_copy_in(gpu_bytes[card.index], timed));
        }
    }
    std::string evicted;   // what each card does with an expert its pool evicts, and why
    for (PagedCard& card : cards) {
        card.copy_back_gain = strata::core::get_copy_back_gain(back[card.index], ssd);
        const double gain = get_copy_back_gain_for(s.copy_back, card.copy_back_gain);
        char one[160];
        std::snprintf(one, sizeof one, "%s%s: %s (copying it back: %.1f GB/s)", evicted.empty() ? "" : "; ",
                      card.id.c_str(),
                      strata::core::is_copy_back_worth(gain, false) ? "copied back to RAM"
                      : strata::core::is_copy_back_worth(gain, true)
                          ? "copied back to RAM when a prompt's buffers evict it, else dropped"
                          : "dropped",
                      back[card.index]);
        evicted += one;
    }
    std::fprintf(stderr, "%s: the RAM's page pool: %.2f GiB%s, opened in %.1f s, grows towards %.2f GiB when the "
                         "engine starts serving; it takes experts while the engine serves, and an expert it does not "
                         "hold is read from the SSD %s.  An expert a GPU evicts is, by card: %s (reading the SSD: "
                         "%.1f GB/s; --copy-back %s)\n",
                 program.c_str(), (double) (ram.pages().pool().report().total.bytes) / 1073741824.0,
                 ram.is_page_locked() ? ", page-locked" : "", open_s, (double) bytes / 1073741824.0,
                 files.is_direct() ? "without the file cache"
                                   : "THROUGH the file cache (the files cannot be read unbuffered here)",
                 evicted.c_str(), ssd, s.copy_back.c_str());
    return true;
}

double get_copy_back_gain_for(const std::string& mode, double measured) {
    return mode == "on" ? HUGE_VAL : mode == "off" ? 0.0 : measured;
}

double get_popularity_decay(int64_t half_life) {
    return half_life > 0 ? std::pow(0.5, 1.0 / (double) half_life) : 1.0;
}

int64_t get_half_life(double decay) {
    return decay < 1 ? std::clamp<int64_t>(std::llround(std::log(0.5) / std::log(decay)), 1, INT32_MAX) : 0;
}

namespace {

/// Gets `memory` with `take` as its alloc and chunks that tell whether they landed outside an integrated GPU's
/// dedicated memory (ChunkMemory::is_outside).
strata::core::ChunkMemory track_outside(strata::core::ChunkMemory memory, TakeChunk take) {
    auto outside = std::make_shared<std::set<const uint8_t*>>();
    memory.alloc = [take = std::move(take), outside](uint64_t n) {
        bool out = false;
        uint8_t* p = take(n, out);
        if (out)
            outside->insert(p);
        return p;
    };
    memory.free = [free = std::move(memory.free), outside](uint8_t* p) {
        outside->erase(p);
        free(p);
    };
    memory.is_outside = [outside](const uint8_t* p) { return outside->count(p) > 0; };
    return memory;
}

/// Reuses each GPU's first successful probe for the start split and all its cards.
strata::core::LinkSpeed get_host_link(int dev) {
    static std::map<int, strata::core::LinkSpeed> measured;
    strata::core::LinkSpeed& link = measured[dev];
    if (!link.is_known())
        link = strata::core::measure_host_link(dev, kLinkProbeBytes);
    return link;
}

/// With the setting measure-memory on, prints the read speed of `card`'s memory and, with the first card, the RAM's,
/// for the benchmark script.
void print_memory_speeds_if_asked(const std::string& program, const PagedCard& card) {
    if (!strata::settings().is_on("measure-memory", false))
        return;
    if (card.index == 0)
        std::fprintf(stderr, "%s: the RAM's speed: %.1f GB/s\n", program.c_str(), measure_ram_gbps(kLinkProbeBytes));
    std::fprintf(stderr, "%s: %s's memory speed: %.1f GB/s\n", program.c_str(), card.id.c_str(),
                 strata::core::measure_card_memory_gbps(card.dev, kLinkProbeBytes));
}

/// Gets the RAM's read speed in GB/s: every CPU thread reads its slice of `bytes` kRamSweeps times (so that starting
/// the threads costs little of the time); the best of four after a pass that brings the pages in.  0 when the memory
/// could not be had.
double measure_ram_gbps(size_t bytes) {
    constexpr int kRamSweeps = 4;
    const size_t words = bytes / sizeof(uint64_t);
    const std::unique_ptr<uint64_t[]> data(new (std::nothrow) uint64_t[words]);
    if (!data)
        return 0;
    std::memset(data.get(), 1, words * sizeof(uint64_t));
    const size_t threads = std::max(1u, std::thread::hardware_concurrency()), slice = words / threads;
    std::atomic<uint64_t> sink{0};   // takes each thread's XOR so that the reads are not optimized away
    const auto read = [&](int sweeps) {
        std::vector<std::thread> workers;
        for (size_t t = 0; t < threads; ++t)
            workers.emplace_back([&, t] {
                const uint64_t* p = data.get() + t * slice;
                const size_t n = t + 1 < threads ? slice : words - t * slice;
                uint64_t a = 0, b = 0, c = 0, d = 0;   // independent chains, which the compiler vectorizes
                for (int sweep = 0; sweep < sweeps; ++sweep)
                    for (size_t i = 0; i + 4 <= n; i += 4) {
                        a ^= p[i];
                        b ^= p[i + 1];
                        c ^= p[i + 2];
                        d ^= p[i + 3];
                    }
                sink.fetch_xor(a ^ b ^ c ^ d, std::memory_order_relaxed);
            });
        for (std::thread& worker : workers)
            worker.join();
    };
    read(1);
    double best = 0;
    for (int round = 0; round < 4; ++round) {
        const auto t0 = std::chrono::steady_clock::now();
        read(kRamSweeps);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        best = std::max(best, (double) kRamSweeps * (double) (words * sizeof(uint64_t)) / s / 1e9);
    }
    return best;
}

}  // namespace

}  // namespace strata::serve
