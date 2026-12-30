// src/models/nemochonk/paged_model.cpp - see include/strata/models/nemochonk/paged_model.hpp.
#include "strata/models/nemochonk/paged_model.hpp"

#include "strata/base/gpu/device.hpp"
#include "strata/base/gpu/memory_info.hpp"
#include "strata/base/gpu/on_device.hpp"
#include "strata/base/gpu/runtime.hpp"
#include "strata/base/platform/os.hpp"
#include "strata/base/settings.hpp"
#include "strata/common/experts/card_rules.hpp"
#include "strata/common/kernels/routing_stats.hpp"
#include "strata/common/serve/paged_engine.hpp"
#include "strata/common/settings_list.hpp"
#include "strata/common/state/conversation_block_tables.hpp"
#include "strata/common/state/restore_points.hpp"
#include "strata/core/gpu_defaults.hpp"
#include "strata/models/common/adapt_decay.hpp"
#include "strata/models/common/empty_part.hpp"
#include "strata/models/common/one_gpu_model.hpp"
#include "strata/models/common/prompt_images.hpp"
#include "strata/models/common/read_number_tokens.hpp"
#include "strata/models/nemochonk/conversation_state.hpp"
#include "strata/models/nemochonk/model.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <memory>
#include <numeric>
#include <optional>

namespace strata::nemochonk {
namespace {

using core::ExpertKey;
using serve::PagedCard;
using serve::PagedCards;
using serve::PagedParts;
using serve::PagedSettings;

const std::string kProgram = "strata-nemochonk";
constexpr uint64_t kRamHeadroom = 8ull << 30;   ///< the RAM that the RAM's pool leaves free at its largest
constexpr int kStagedExperts = 16;              ///< the RAM pool's buffers for experts read from the SSD
/// The most tokens of a prompt that go through a layer before the next layer's experts replace its own: 1.1 GiB of
/// buffers that a long prompt borrows from the pool.
constexpr int kMostPromptTokens = 20480;
constexpr int kPointsInRun = 3;                 ///< the restore points that such a run can keep on its way

struct ProgramOptions {
    std::string model;
    std::string drafter;           ///< --mtp: the drafter's GGUF file; empty: none
    int64_t context = 32768;       ///< --max-context
    /// The tokens of a prompt that the GPU's kernels take at a time, and the most that go through a layer before the
    /// next one (--prefill-chunk; 0: auto).
    int prompt_tokens = 0, prompt_ceiling = 0;
    std::vector<int64_t> end_tokens{2};   ///< --eos-ids
    int batch = 0;                 ///< --batch
    serve::SplitOptions split;     ///< (auto: take_lenders comes before a split of the layers)
    int64_t gpu_experts = -1;      ///< --expert-cache: the most experts in the GPUs' pools; -1: as many as fit
    // --adapt-every, --adapt-swaps, --adapt-min-gain, --adapt-decay; below 0: choose_adaption's
    int adapt_every = -1, adapt_swaps = -1;
    float adapt_min_gain = -1, adapt_decay = -1;
    bool swaps_across_layers = false;   ///< PagedModelFacts::swaps_across_layers, by choose_adaption
    /// Gets the factor by which each token lets the counts of the experts' uses fade.
    float get_use_decay() const { return std::pow(adapt_decay, 0.25f); }
};

/// Gets the first `most` experts (-1: all) of the model's layers, those of the same number in each layer together, so
/// that a pool holds the same share of every layer.  (No profile of their use exists yet; the adaptive tier learns it.)
std::vector<ExpertKey> get_ranking(const Weights& weights, int64_t most) {
    std::vector<ExpertKey> ranking;
    for (int64_t e = 0; e < weights.geometry().n_expert; ++e)
        for (size_t l = 0; l < weights.layers().size(); ++l)
            if (weights.layers()[l].moe.expert.bytes > 0)
                ranking.push_back({(int32_t) l, (int32_t) e});
    if (most >= 0 && ranking.size() > (size_t) most)
        ranking.resize((size_t) most);
    return ranking;
}

uint64_t choose_page_bytes(const Weights& weights) {
    std::vector<uint64_t> experts;   // (the drafter's do not count)
    for (const LayerWeights& w : weights.layers())
        if (w.moe.expert.bytes > 0)
            experts.push_back(w.moe.expert.bytes);
    return core::choose_expert_page_bytes(experts);
}

/// Prices each layer for the layer split's planner, an expert in pages of `page` bytes.
core::LayerSizes get_split_sizes(const Weights& weights, uint64_t page) {
    const Geometry& g = weights.geometry();
    core::LayerSizes sizes;
    // Only the hand-off then goes over an earlier card's link while it writes an answer.  An RTX 3060 on PCIe 3.0 x4
    // got 8 layers instead of 14 beside an RTX 3080 (docs/ENGINE_NOTES_RTX_3000.md).
    sizes.fills_cards_in_order = true;
    sizes.dense = weights.get_layer_bytes();
    for (size_t l = 0; l < g.layers.size(); ++l) {
        const bool is_gdp = g.layers[l].mixer == Mixer::Gdp;
        sizes.expert.push_back((weights.layers()[l].moe.expert.bytes + page - 1) / page * page);
        sizes.fixed_state.push_back(is_gdp ? get_state_bytes(g) + get_history_bytes(g) : 0);
        sizes.token_bytes.push_back(is_gdp ? 0 : MqaCache::kKvBytes + MqaCache::kIndexBytes);
    }
    return sizes;
}

/// Which part of the vocabulary a conversation uses, so that the drafter scores no more than that: scoring all of it
/// takes more than half of a guess's time.  The first 65536 tokens are the common ones: 92 to 94% of the tokens of this
/// repository's documents and code, 86 to 89% of German, Spanish and French texts, 79% of Russian and Chinese ones and
/// 64% of Japanese ones.
class TokenCensus {
public:
    void count(const std::vector<int32_t>& tokens) {
        for (int32_t token : tokens)
            rare_share_ += ((float) (token >= kCommonTokens) - rare_share_) / kMemory;
    }
    /// Gets below which token the drafter should look for its guess.
    int get_vocabulary() const { return rare_share_ < kMostRare ? kCommonTokens : INT_MAX; }

private:
    static constexpr int kCommonTokens = 65536;
    static constexpr float kMemory = 100.0f;    ///< tokens that count for about two thirds of the share
    static constexpr float kMostRare = 0.15f;
    float rare_share_ = 0;
};

/// Gets where the recurrent state of a card's `regions` is in a copy of it at `at`.
ConversationState find_recurrent_state(const Geometry& g, const ConversationRegions& regions, uint8_t* at) {
    ConversationState state;
    state.gdp.resize(g.layers.size());
    state.mqa.resize(g.layers.size());
    for (size_t l = (size_t) regions.lb; l < (size_t) regions.le; ++l)
        if (g.layers[l].mixer == Mixer::Gdp)
            state.gdp[l] = {(float*) (at + regions.gdp[l]), (float*) (at + regions.gdp[l] + get_state_bytes(g))};
    if (regions.recurrent_bytes > regions.last_hidden)   // (only the drafter's card has it)
        state.last_hidden = (float*) (at + regions.last_hidden);
    return state;
}

/// A conversation's state on a card: its regions in the card's pool and its restore points.  Every card has points at
/// the same tokens, as each point is kept, used and dropped on all of them together.
struct Part final : serve::PagedPart {
    const Model& model;
    const ConversationRegions& regions;   ///< its card's now
    const int device;
    const int64_t context;
    core::ConversationBlockTables tables;
    ConversationState state;             ///< where the kernels find it
    int64_t pos = 0;                     ///< the tokens its recurrent state holds
    RestorePoints points;
    uint64_t clock = 0;                  ///< of the points' uses
    TokenCensus census;                  ///< (the last card's, for the drafter)

    Part(const Model& m, const ConversationRegions& r, int dev, int64_t max_tokens)
        : model(m), regions(r), device(dev), context(max_tokens) {}

    bool is_ready() const override { return tables.is_ready(); }
    bool init(core::PagePool& pool, core::ConversationId id, std::string& err) override {
        std::vector<core::ConversationBlockTables::TableSize> sizes(regions.layout.regions.size());
        for (size_t r = 1; r < sizes.size(); ++r)
            sizes[r].entries = (int64_t) (context / get_rows_per_block(pool, r) + 2);
        if (!tables.attach(pool, id, device, sizes, 0, err))
            return false;
        pool.set_conversation_label(id, "Conversation " + std::to_string(id));
        return find_state(tables.grow(0, err));
    }
    bool reserve(int64_t tokens, std::string& err) override { return find_state(tables.grow(tokens, err)); }
    bool can_reserve_without_growth(int64_t tokens) const override { return tables.has_blocks_for(tokens); }
    void truncate(int64_t tokens) override { tables.truncate(tokens); }
    void release() override {
        points.clear();
        pos = 0;
        tables.release();
    }
    bool refresh(std::string& err) override { return find_state(tables.refresh(err)); }
    void clear_state() override {
        const core::OnDevice on(device);
        core::gpu_memset_async(tables.get_fixed_address(ConversationRegions::kRecurrent), 0,
                               (size_t) regions.recurrent_bytes, model.stream());
        model.wait();
        points.clear();
        pos = 0;
    }
    void set_layers(int64_t, int64_t) override {}   // (PagedNemoChonk::set_card_layers has changed `regions`)
    uint64_t bytes() const override { return tables.bytes(); }
    core::ConversationId id() const override { return tables.id(); }
    int64_t get_pool_tokens(int64_t tokens) const override { return tokens; }

    /// Keeps the state after token `at` as a restore point, giving up an older one when there are `most`: `copy`, or
    /// without one the state at `pos`.
    bool keep_point(int64_t at, const uint8_t* copy, bool is_shared, int most, std::string& err) {
        const core::OnDevice on(device);
        RestorePoint* const p = core::make_restore_point_room(points, clock, at, is_shared, most, core::mark_victim);
        if (!p)
            return true;   // (kept already, or not worth another's place)
        p->state.resize((size_t) regions.recurrent_bytes);
        if (model.wait() && core::gpu_copy(p->state.data(), copy ? copy : get_recurrent(), p->state.size()))
            return true;
        points.pop_back();
        err = "the recurrent state could not be copied from the GPU";
        return false;
    }
    /// Queues a copy of the recurrent state to `copy`, or back from it.
    void copy_recurrent_to(uint8_t* copy) const { queue_copy(copy, get_recurrent()); }
    void copy_recurrent_from(const uint8_t* copy) const { queue_copy(get_recurrent(), copy); }
    /// Goes back to the restore point at `tokens`, dropping those after it.
    bool go_back(int64_t tokens, std::string& err) {
        if (tokens == pos)
            return true;
        const core::OnDevice on(device);
        const RestorePoint* const p = core::touch_restore_point(points, clock, tokens);
        if (!p || !model.wait() || !core::gpu_copy(get_recurrent(), p->state.data(), p->state.size()) ||
            !core::gpu_stream_synchronize(nullptr)) {   // (the copy may still run when gpu_copy returns)
            err = "no restore point at token " + std::to_string(tokens);
            return false;
        }
        pos = tokens;
        std::erase_if(points, [&](const RestorePoint& x) { return x.pos > tokens; });
        return true;
    }

private:
    void queue_copy(uint8_t* to, const uint8_t* from) const {
        const core::OnDevice on(device);
        const size_t bytes = (size_t) regions.recurrent_bytes;
        core::gpu_copy_2d_async(to, bytes, from, bytes, bytes, 1, model.stream());
    }
    uint8_t* get_recurrent() const { return tables.get_fixed_address(ConversationRegions::kRecurrent); }
    int64_t get_rows_per_block(const core::PagePool& pool, size_t region) const {
        return (int64_t) (pool.block_bytes(region) / regions.layout.regions[region].unit_bytes);
    }
    MqaCache get_cache(size_t layer) const {
        return {get_rows(regions.kv[layer]), get_rows(regions.kv[layer] + 1)};
    }
    models::KvRows get_rows(size_t region) const {
        models::KvRows rows;
        rows.blocks = (uint8_t* const*) tables.table(region);
        rows.host_blocks = tables.blocks(region).data();
        rows.per_block = (uint32_t) get_rows_per_block(tables.pool(), region);
        rows.bytes = (uint32_t) regions.layout.regions[region].unit_bytes;
        return rows;
    }
    /// Notes where the state is after `ok`, a change of its blocks.
    bool find_state(bool ok) {
        if (!ok)
            return false;
        const Geometry& g = model.geometry();
        state = find_recurrent_state(g, regions, get_recurrent());
        for (size_t l = (size_t) regions.lb; l < (size_t) regions.le; ++l)
            if (g.layers[l].mixer == Mixer::Mqa)
                state.mqa[l] = get_cache(l);
        if (model.runs_drafter())
            state.drafter = get_cache(g.layers.size());
        return true;
    }
};

/// The model for the paged engine, on one GPU or on the cards of a layer split, each with a Model of its own that runs
/// its layers; or on one GPU with others that lend it experts, which come before it among the engine's cards and run no
/// layers.  A GPU computes the experts of its pool.  The CPU computes those of no GPU's while the GPU runs the rest of
/// the layer; a prompt's go to the GPU instead.
class PagedNemoChonk final : public models::TextModel {
public:
    /// `models`: per card that runs layers, with those that the layer cut `cuts` gives it (one GPU: no cuts).
    /// `lent`: what computes the experts of each GPU that lends some; there is one model then.
    /// `cpu_takes_ram`: as in Model::set_cpu_experts.
    PagedNemoChonk(std::deque<Model>& models, const std::vector<int64_t>& cuts, std::deque<LentExperts>& lent,
                   CpuExperts& cpu, core::RamExperts& ram, bool cpu_takes_ram, PagedCards& cards,
                   const ProgramOptions& o, bool drafting)
        : TextModel(models[0].geometry().n_vocab, kWindowTokens), models_(models), m_(models.back()), lent_(lent),
          cpu_(cpu), ram_(ram), cpu_takes_ram_(cpu_takes_ram), cards_(cards), o_(o),
          whole_(describe_layers(0, m_.geometry().n_layers())), sessions_(models.size()), drafting_(drafting) {
        const Geometry& g = m_.geometry();
        for (size_t k = 0; k < models.size(); ++k) {
            const auto [lb, le] = serve::get_card_layers(cuts, k, g.n_layers());
            regions_.push_back(describe_layers(lb, le));
        }
        facts.name = kProgram;
        facts.n_layers = g.n_layers();
        facts.n_expert = g.n_expert;
        facts.shared_experts = 1;
        facts.context = o.context;
        facts.max_rows = kWindowTokens;
        facts.end_tokens = o.end_tokens;
        facts.kv_quantization = "fp16";
        facts.draft_rule = {kernels::DraftRule::Exact};
        // Checking a guess takes a sixth of a step's time and making it a tenth.  Strix Halo wrote 36.5 tokens a second
        // with this limit and up to three guesses, 34.1 without a limit and 29.2 without guesses.
        facts.draft_limits.confidence = facts.draft_limits.cumulative = 0.2f;
        facts.restore_points = core::get_restore_point_cap(whole_.recurrent_bytes, kMaxRestorePoints);
        for (const LayerWeights& w : get_weights().layers())
            facts.expert_bytes.push_back(w.moe.expert.bytes);
        facts.gpu_experts = o.gpu_experts;
        if (lent.empty())   // (or the engine would move layers to the lenders)
            facts.layer_split = o.split.layer_split;
        if (models.size() + lent.size() > 1)
            facts.split_ranking = get_ranking(get_weights(), o.gpu_experts);
        facts.adapt_every = o.adapt_every;
        facts.adapt_swaps = o.adapt_swaps;
        facts.adapt_min_gain = o.adapt_min_gain;
        facts.adapt_decay = o.adapt_decay;
        facts.row_bytes = (uint64_t) g.n_embd * sizeof(float);
        facts.lends_for_prompts = facts.adapts_lent_experts = true;
        facts.points_while_reading = kPointsInRun;
        facts.borrows_only_alone = true;
        facts.keeps_read_start = true;   // (get_state_copy)
        std::vector<uint64_t> sizes = facts.expert_bytes;
        std::erase(sizes, 0);
        facts.swaps_across_layers = o.swaps_across_layers && models.size() == 1 && !sizes.empty() &&
                                    std::count(sizes.begin(), sizes.end(), sizes[0]) == (ptrdiff_t) sizes.size();
        facts.adapts_while_guessing = facts.swaps_across_layers;
        facts.plans_drafts = true;
        facts.numbers = models::read_number_tokens(get_weights().get_file_paths()[0]);
        facts.drafter_start = "--mtp FILE.gguf";
        facts.drafter_label = "MTP";
        if (const DrafterWeights* const d = get_weights().drafter()) {
            facts.has_drafter = true;
            facts.drafter_expert_bytes = d->layer.moe.expert.bytes * (uint64_t) g.n_expert;
        }
        const size_t experts = (size_t) ((g.n_layers() + facts.has_drafter) * g.n_expert);
        residency_.assign(experts, core::kNotResident);
        if (o.adapt_every > 0 && o.adapt_swaps > 0)
            usage_.assign(experts, 0.0f);
    }

    ~PagedNemoChonk() override {
        // The streams also use the hand-offs, pools and CPU service, which are released before the models.
        std::string err;
        (void) wait_state(err);
    }

    /// Makes the page-locked memory for the copies of the recurrent state that a prompt's run needs, and that through
    /// which each card hands the residual to the next one; false without room.
    bool make_host_buffers() {
        void* unused = nullptr;
        state_copies_.reset((float*) core::gpu_host_alloc_mapped((kPointsInRun + 1) * whole_.recurrent_bytes, &unused));
        if (!state_copies_)
            return false;
        const size_t floats = (size_t) std::max(o_.prompt_tokens, kWindowTokens) * (size_t) m_.get_hand_off_floats();
        for (size_t k = 1; k < models_.size(); ++k) {
            void* on_gpu = nullptr;
            hand_offs_.emplace_back((float*) core::gpu_host_alloc_mapped(floats * sizeof(float), &on_gpu));
            if (!hand_offs_.back())
                return false;
        }
        return true;
    }
    const Weights& get_weights() const { return m_.weights(); }
    /// Gets the regions of a conversation in the RAM's pool: every layer's, whatever the layer cut is.
    const core::StateLayout& get_whole_layout() const { return whole_.layout; }
    /// Gets the bytes of an expert of each layer, the drafter's (when there is one) last.
    std::vector<uint64_t> get_all_expert_bytes() const {
        std::vector<uint64_t> bytes = facts.expert_bytes;
        if (facts.has_drafter)
            bytes.push_back(get_weights().drafter()->layer.moe.expert.bytes);
        return bytes;
    }

    // ---- per card

    PagedParts make_parts(PagedCard& card, size_t, size_t count, std::string&) override {
        PagedParts parts;
        for (size_t i = 0; i < count; ++i) {
            if (is_lender(card)) {
                parts.push_back(std::make_unique<models::EmptyPart>());
                continue;
            }
            const size_t k = get_model_index(card);
            auto part = std::make_unique<Part>(models_[k], regions_[k], card.dev, facts.context);
            sessions_[k].push_back(part.get());
            parts.push_back(std::move(part));
        }
        return parts;
    }
    bool get_card_layout(const PagedCard&, int64_t lb, int64_t le, core::StateLayout& layout,
                         std::string&) const override {
        layout = lb == le ? models::EmptyPart::get_layout() : describe_layers(lb, le).layout;
        return true;
    }
    std::vector<ExpertKey> get_card_ranking(int64_t lb, int64_t le, int64_t& max_experts) const override {
        std::vector<ExpertKey> ranking;   // the drafter's first: it goes without those that the GPU lacks
        for (int64_t e = 0; drafting_ && le == facts.n_layers && e < facts.n_expert; ++e)
            ranking.push_back({(int32_t) facts.n_layers, (int32_t) e});
        for (const ExpertKey& key : get_ranking(get_weights(), o_.gpu_experts))
            if (key.layer >= lb && key.layer < le)
                ranking.push_back(key);
        max_experts = (int64_t) ranking.size();
        return ranking;
    }
    bool set_card_layers(const PagedCard& card, std::string& err) override {
        const size_t k = get_model_index(card);
        if (!models_[k].set_layers(card.lb, card.le, err))
            return false;
        regions_[k] = describe_layers(card.lb, card.le);
        return true;
    }
    /// A card needs a recurrent layer, as its pool has a region for their state.
    bool can_run_layers(int64_t lb, int64_t le) const override {
        const std::vector<Layer>& layers = m_.geometry().layers;
        return std::any_of(layers.begin() + lb, layers.begin() + le, [](const Layer& l) {
            return l.mixer == Mixer::Gdp;
        });
    }
    core::RegionSpan get_gpu_span(const PagedCard& card) const override {
        if (is_lender(card))
            return models::EmptyPart::get_span();
        const ConversationRegions& own = regions_[get_model_index(card)];
        return get_card_span(own, own);
    }
    core::RegionSpan get_ram_span(int64_t lb, int64_t le) const override {
        return lb == le ? models::EmptyPart::get_span() : get_card_span(whole_, describe_layers(lb, le));
    }
    std::vector<int32_t>& get_residency() override { return residency_; }
    /// (The start made what computes the experts that a lender holds.)
    bool attach_hop(PagedCard& card, std::string& err) override {
        return !lent_.empty() || TextModel::attach_hop(card, err);
    }
    bool publish_residency(const PagedCard& card, const std::vector<const uint8_t*>& host, std::string& err) override {
        if (is_lender(card))   // (told with the last card, whose layers it lends to)
            return true;
        std::vector<prefill::ExpertPlace> places(residency_.size());
        const size_t n = (size_t) facts.n_expert;
        // (the card with the last layer has the drafter's experts too, which follow)
        const size_t end = card.le == facts.n_layers ? places.size() : (size_t) card.le * n;
        for (size_t i = (size_t) card.lb * n; i < end; ++i)
            if (residency_[i] != core::kNotResident)
                places[i] = {card.experts.pool().page_address((core::PageId) residency_[i]), false};
            else if (i < host.size())
                places[i] = {host[i], true};
        std::vector<uint8_t> is_lent(places.size());
        for (size_t s = 0; s < lent_.size(); ++s) {
            const PagedCard& lender = cards_[s];
            std::vector<const uint8_t*> at(lender.lent.size());
            for (size_t i = 0; i < at.size(); ++i)
                if (lender.lent[i] != core::kNotResident) {
                    at[i] = lender.experts.pool().page_address((core::PageId) lender.lent[i]);
                    is_lent[i] = 1;
                    places[i] = {};
                }
            if (!lent_[s].set_addresses(std::move(at), err))
                return false;
        }
        return models_[get_model_index(card)].set_expert_places(std::move(places), err, std::move(is_lent));
    }
    /// (a prompt gets the experts' places in RAM itself, with RamPlaces, when a step does not need them)
    bool reads_ram_experts() const override { return !cpu_takes_ram_; }
    std::vector<float>& get_usage() override { return usage_; }
    int64_t get_cpu_experts() const override { return cpu_.get_computed(); }
    core::LayerSizes get_layer_sizes(uint64_t page) const override { return get_split_sizes(get_weights(), page); }

    // ---- per conversation

    bool save_state(const PagedParts& parts, std::vector<uint8_t>& state, std::string& err) const override;
    bool restore_state(const std::vector<uint8_t>& state, const PagedParts& parts, const std::vector<int32_t>& live,
                       int64_t kept, std::string& err) const override;
    bool get_session_identity(core::SessionFileIdentity& id, std::string& err) const override {
        std::vector<core::SessionModelFile> files;
        for (const std::string& path : get_weights().get_file_paths())
            files.push_back({"weights " + std::to_string(files.size()), path});
        core::SessionIdentityBuilder config(0x4e454d4f43484f4eull);
        config.i64("context", facts.context);
        config.i64("drafter", facts.has_drafter);
        id.config = config.digest();
        return core::session_model_fingerprint(files, id.model, err);
    }
    bool keep_restore_point(const PagedParts& parts, const std::vector<int64_t>&, int64_t tokens, bool shared,
                            std::string& err) override {
        const int64_t pos = get_part(parts, 0).pos;
        if (pos == tokens)
            return keep_points(parts, shared, err);
        err = "the recurrent state is at token " + std::to_string(pos) + ", not " + std::to_string(tokens);
        return false;
    }
    std::vector<int64_t> get_rewind_points(const PagedParts& parts) const override {
        std::vector<int64_t> at;
        for (const RestorePoint& p : get_part(parts, 0).points)
            at.push_back(p.pos);
        return at;
    }
    uint64_t get_host_state_bytes(const PagedParts& parts) const override {
        uint64_t bytes = 0;
        for (size_t k = 0; k < models_.size(); ++k)
            for (const RestorePoint& p : get_part(parts, k).points)
                bytes += p.state.capacity();
        return bytes;
    }
    bool rewind(const PagedParts& parts, int64_t tokens, std::string& err) override {
        return change_parts(parts, [&](Part& p) { return p.go_back(tokens, err); });
    }
    void forget_drafts(int) override {}   // (its state is in the pages)
    bool prepare_images(const serve::Command& request, const std::vector<int64_t>& ids,
                        std::vector<core::ConversationImageKey>& images, std::string& err) override;

    // ---- the prompt and the step

    /// (as few runs as possible, of the same size; short ones beside other conversations, which wait for them)
    int64_t get_prompt_chunk(int64_t tokens, bool alone) const override {
        const int64_t most = alone ? std::max(o_.prompt_tokens, lent_tokens_) : o_.prompt_tokens;
        const int64_t runs = std::max<int64_t>((tokens + most - 1) / most, 1);
        return (tokens + runs - 1) / runs;
    }
    int64_t get_prompt_ceiling() const override { return o_.prompt_ceiling > o_.prompt_tokens ? o_.prompt_ceiling : 0; }
    serve::PromptBuffers get_prompt_buffers(const PagedCard& card, int64_t chunk, int64_t tokens) const override {
        if (is_lender(card) || std::min(chunk, tokens) <= o_.prompt_tokens)   // (the model has room for these)
            return {};
        return {(uint64_t) chunk * m_.get_prompt_row_bytes(), 0};
    }
    bool lay_out_prompt(const PagedCard& card, int64_t chunk, uint8_t* device, uint8_t*, std::string&) override {
        if (is_lender(card))
            return true;
        lent_tokens_ = device ? (int) chunk : 0;
        m_.lend_prompt_rows(device, lent_tokens_);
        return true;
    }
    bool read_prompt(const PagedParts& parts, const std::vector<int64_t>& ids, int64_t from, int64_t n, bool,
                     const PromptControl& control, int64_t& took, std::string& err) override;
    bool run_rows(const std::vector<spec::StepRow>& rows, std::vector<int32_t>& picks, std::string& err) override;
    bool keep_rows(const std::vector<spec::StepRow>& rows, const std::vector<int>& kept, bool,
                   std::string& err) override;
    // The engine may pause a conversation or move its pages after a step, with copies that do not wait for the models'
    // streams
    bool wait_state(std::string& err) override {
        bool ok = true;
        for (const Model& model : models_)
            ok = model.wait() && ok;
        if (!ok)
            err = "the GPU failed while waiting for the model's state";
        return ok;
    }
    int propose(serve::PagedPart& last, int session, int32_t token, int64_t pos, int n, int32_t* out,
                std::string& err, spec::DraftContext* draft) override;
    bool switch_drafter(bool on, std::string& err) override;
    void set_draft_rule(kernels::DraftRule rule) override { sampler().set_draft_rule(rule); }
    int get_experts_per_token() const override { return (int) m_.geometry().n_expert_used; }
    void describe(Json& info) const override {
        info.add("engine", STRATA_VERSION).add("kv", facts.kv_quantization)
            .add("converted_to_8_bit", get_weights().has_converted());
    }

private:
    struct FreeHost {
        void operator()(float* p) const { core::gpu_host_free(p); }
    };

    ConversationRegions describe_layers(int64_t lb, int64_t le) const {
        return describe_conversation(m_.geometry(), lb, le, get_weights().drafter() != nullptr);
    }
    /// Tells whether `card` runs no layers, but computes experts of the last one's.
    bool is_lender(const PagedCard& card) const { return card.index < lent_.size(); }
    /// Gets which of `models_` runs the layers of `card`, which is no lender.
    size_t get_model_index(const PagedCard& card) const { return card.index - lent_.size(); }
    const PagedCard& get_model_card(size_t k) const { return cards_[lent_.size() + k]; }
    /// Gets a conversation's part on the card of model `k`.
    Part& get_part(const PagedParts& parts, size_t k) const { return static_cast<Part&>(*parts[lent_.size() + k]); }
    /// Runs `change(part)` on a conversation's part of every model while it returns true.
    template <class Change> bool change_parts(const PagedParts& parts, Change change) const {
        return std::all_of(parts.begin() + (ptrdiff_t) lent_.size(), parts.end(), [&](const auto& part) {
            return change(static_cast<Part&>(*part));
        });
    }
    bool keep_points(const PagedParts& parts, bool shared, std::string& err) const {
        return change_parts(parts, [&](Part& p) {
            return p.keep_point(p.pos, nullptr, shared, facts.restore_points, err);
        });
    }
    /// Gets where model `k`'s part of copy `i` of a conversation's recurrent state is.
    uint8_t* get_state_copy(size_t i, size_t k) const {
        return (uint8_t*) state_copies_.get() + i * whole_.recurrent_bytes + whole_.gdp[(size_t) regions_[k].lb];
    }
    /// Reads the prompt's tokens `ids[at, at + n)` in one run, or as a step when they are few.
    bool read_run(const PagedParts& parts, const std::vector<int64_t>& ids, int64_t at, int n,
                  const PromptControl& control, std::string& err);
    /// Runs `tokens` through every card's layers in turn; `windows`: per model, with the state there; `prompt`: per
    /// model, for a prompt.
    bool run_cards(const std::vector<std::vector<Window>>& windows, const std::vector<int32_t>& tokens,
                   PictureRows pictures, std::string& err, const std::vector<PromptRun>& prompt = {});
    void count_uses(size_t n_rows);
    /// Counts the experts that a prompt's last `n` tokens used, as if they had been decoded.
    void count_prompt_uses(int64_t n);
    /// While it lives, the GPUs know where RAM has the experts they lack, and these stay there.
    class RamPlaces;

    std::deque<Model>& models_;                  ///< per card that runs layers
    Model& m_;                                   ///< the last card's, which has the head and the drafter
    std::deque<LentExperts>& lent_;              ///< per card that lends experts to it
    CpuExperts& cpu_;
    core::RamExperts& ram_;
    const bool cpu_takes_ram_;
    PagedCards& cards_;                          ///< the lenders', then the models'
    const ProgramOptions o_;
    const ConversationRegions whole_;            ///< of one GPU that runs every layer
    std::vector<ConversationRegions> regions_;   ///< per model; the conversations' parts refer to them
    std::vector<std::unique_ptr<float, FreeHost>> hand_offs_;   ///< from each card to the next
    /// While a prompt's run reads: the conversation's recurrent state before it, then those at its restore points
    /// (get_state_copy).
    std::unique_ptr<float, FreeHost> state_copies_;
    int lent_tokens_ = 0;                        ///< of a run, in the memory that lay_out_prompt gave
    std::vector<std::vector<Part*>> sessions_;   ///< per model, then per session
    bool drafting_;                              ///< whether the last card's pool should hold the drafter's experts
    std::vector<int32_t> residency_;
    std::vector<float> usage_;
    std::vector<int32_t> routes_;   ///< copy_window_routes' of the last step
    // prepare_images' of the last request, whose prompt is the one that is read
    std::vector<float> picture_floats_;
    std::vector<const float*> picture_rows_;   ///< per token of the prompt, as PictureRows; empty: no pictures
};

class PagedNemoChonk::RamPlaces {
public:
    RamPlaces(PagedNemoChonk& model, std::string& err) : model_(model) {
        core::RamExperts& ram = model.ram_;
        ram.keep_places(true);
        const int64_t E = model.facts.n_expert;
        std::vector<const uint8_t*> host((size_t) (model.facts.n_layers * E));
        for (size_t i = 0; i < host.size(); ++i)
            if (model.residency_[i] == core::kNotResident && model.facts.expert_bytes[i / (size_t) E] > 0)
                host[i] = ram.device_alias((int64_t) i / E, (int64_t) i % E);
        ok_ = std::all_of(model.cards_.begin(), model.cards_.end(), [&](const PagedCard& card) {
            return model.publish_residency(card, host, err);
        });
    }
    ~RamPlaces() {
        model_.ram_.keep_places(false);
        model_.ram_.admit_staged();
    }
    RamPlaces(const RamPlaces&) = delete;
    RamPlaces& operator=(const RamPlaces&) = delete;
    bool ok() const { return ok_; }

private:
    PagedNemoChonk& model_;
    bool ok_ = false;
};

bool PagedNemoChonk::prepare_images(const serve::Command& request, const std::vector<int64_t>& ids,
                                    std::vector<core::ConversationImageKey>& images, std::string& err) {
    picture_rows_.clear();
    const std::string *const file = request.find("pictures"), *const keys = request.find("img_keys");
    return !file || models::read_prompt_images(*file, ids, kImageToken, m_.geometry().n_embd,
                                               keys ? serve::parse_hex_list(*keys) : std::vector<uint64_t>{}, nullptr,
                                               picture_floats_, picture_rows_, images, err);
}

bool PagedNemoChonk::read_prompt(const PagedParts& parts, const std::vector<int64_t>& ids, int64_t from, int64_t n,
                                 bool, const PromptControl& control, int64_t& took, std::string& err) {
    Part& last = get_part(parts, models_.size() - 1);
    took = 0;
    std::optional<RamPlaces> places;
    if (cpu_takes_ram_ && n > kWindowTokens && !places.emplace(*this, err).ok())
        return false;
    if (!rewind(parts, from, err))
        return false;
    while (took < n) {
        if (control.should_stop && control.should_stop()) {
            err = "cancelled";   // (between chunks: the state is where on_chunk last said)
            return false;
        }
        const int64_t at = from + took;
        int64_t now = std::min<int64_t>(n - took, m_.get_most_prompt_tokens());
        const auto point = std::find_if(control.points.begin(), control.points.end(), [&](const core::MarkAt& p) {
            return p.pos > at && (p.pos == at + now || now <= kWindowTokens);   // (a step keeps none on its way)
        });
        if (point != control.points.end())
            now = std::min(now, point->pos - at);
        if (!read_run(parts, ids, at, (int) now, control, err))
            return false;
        if (point != control.points.end() && point->pos == at + now && !keep_points(parts, point->shared, err))
            return false;
        took += now;
        if (control.on_progress)
            control.on_progress(at + now);
        if (!control.on_chunk(at, now, err))
            return false;
        if (took < n && control.should_yield && control.should_yield())
            return true;
    }
    // the conversation's next prompt leaves this one at its end or, when its last token is read again, before it
    return last.pos + 1 < (int64_t) ids.size() || keep_points(parts, false, err);
}

bool PagedNemoChonk::read_run(const PagedParts& parts, const std::vector<int64_t>& ids, int64_t at, int n,
                              const PromptControl& control, std::string& err) {
    const std::vector<int32_t> tokens(ids.begin() + at, ids.begin() + at + n);
    const PictureRows pictures = picture_rows_.empty() ? nullptr : &picture_rows_[(size_t) at];
    const size_t cards = models_.size();
    std::vector<core::MarkAt> points = control.points;
    std::erase_if(points, [&](const core::MarkAt& p) { return p.pos <= at || p.pos >= at + n; });
    std::vector<std::vector<Window>> windows;
    std::vector<PromptRun> runs(cards);
    std::deque<ConversationState> copies;
    bool stopped = false;
    for (size_t k = 0; k < cards; ++k) {
        const Part& part = get_part(parts, k);
        windows.push_back({{&part.state, at, 0, n, true}});
        part.copy_recurrent_to(get_state_copy(0, k));
        for (size_t i = 0; i < points.size(); ++i) {
            copies.push_back(find_recurrent_state(m_.geometry(), regions_[k], get_state_copy(i + 1, k)));
            runs[k].points.push_back({(int) (points[i].pos - at), &copies.back()});
        }
        runs[k].drafter_reads = facts.has_drafter;   // (also while it is off, so that it can guess once it is on)
        runs[k].go_on = [&, k](double share) {
            if (control.on_progress)
                control.on_progress(at + (int64_t) (((double) k + share) / (double) cards * n));
            stopped = control.should_stop && control.should_stop();
            return !stopped;
        };
    }
    if (!run_cards(windows, tokens, pictures, err, runs)) {
        if (stopped) {   // (the state goes back to where on_chunk last said)
            err = "cancelled";
            for (size_t k = 0; k < cards; ++k)
                get_part(parts, k).copy_recurrent_from(get_state_copy(0, k));
            std::string failed;
            if (!wait_state(failed))
                err = failed;
        }
        return false;
    }
    Part& last = get_part(parts, cards - 1);
    if (facts.has_drafter) {
        if (n <= kWindowTokens)
            m_.note_tokens(last.state, tokens.data(), n, at, 0, pictures);
        last.census.count(tokens);
    }
    if (!m_.wait()) {
        err = "the GPU failed while it read the prompt";
        return false;
    }
    count_prompt_uses(n);
    for (size_t k = 0; k < cards; ++k) {
        Part& part = get_part(parts, k);
        part.pos = at + n;
        for (size_t i = 0; i < points.size(); ++i)
            if (!part.keep_point(points[i].pos, get_state_copy(i + 1, k), points[i].shared, facts.restore_points, err))
                return false;
    }
    return true;
}

bool PagedNemoChonk::run_cards(const std::vector<std::vector<Window>>& windows, const std::vector<int32_t>& tokens,
                               PictureRows pictures, std::string& err, const std::vector<PromptRun>& prompt) {
    for (size_t k = 0; k < models_.size(); ++k) {
        // (Nothing still reads a hand-off when the next run writes it: a card waits for its own work before it hands
        // over, and the callers wait for the last card.)
        const float* const from = k > 0 ? hand_offs_[k - 1].get() : nullptr;
        float* const to = k < hand_offs_.size() ? hand_offs_[k].get() : nullptr;
        if (!models_[k].run(windows[k], tokens.data(), pictures, from, to, prompt.empty() ? PromptRun{} : prompt[k])) {
            err = get_model_card(k).id + " failed while it ran its layers";
            return false;
        }
    }
    return true;
}

bool PagedNemoChonk::run_rows(const std::vector<spec::StepRow>& rows, std::vector<int32_t>& picks, std::string& err) {
    picks.assign(rows.size(), -1);
    if ((int) rows.size() > kWindowTokens) {
        err = "a step of " + std::to_string(rows.size()) + " rows, of at most " + std::to_string(kWindowTokens);
        return false;
    }
    if (rows.empty())
        return true;
    std::vector<int32_t> tokens;
    for (const spec::StepRow& row : rows)
        tokens.push_back(row.token);
    std::vector<std::vector<Window>> windows(models_.size());
    for (size_t k = 0; k < windows.size(); ++k) {
        const bool ok = spec::for_each_window(rows, [&](size_t first, size_t end) {
            Part& p = *sessions_[k][(size_t) rows[first].session];
            // a row without guesses is kept in any case, so its state moves on at once
            windows[k].push_back({&p.state, rows[first].pos, (int) first, (int) (end - first), end == first + 1});
            return p.go_back(rows[first].pos, err);
        });
        if (!ok)
            return false;
    }
    if (!run_cards(windows, tokens, nullptr, err))
        return false;
    for (size_t k = 0; k < windows.size(); ++k)
        for (const Window& w : windows[k])
            sessions_[k][(size_t) rows[(size_t) w.row].session]->pos += w.keep;
    const core::OnDevice on(cards_.back().dev);   // (the sampler's)
    const bool has_picks = pick_tokens(rows, m_.compute_logits(0, (int) rows.size()), picks, m_.stream(), err);
    count_uses(rows.size());
    return has_picks;
}

bool PagedNemoChonk::keep_rows(const std::vector<spec::StepRow>& rows, const std::vector<int>& kept, bool,
                               std::string&) {
    size_t window = 0;
    spec::for_each_window(rows, [&](size_t first, size_t end) {
        const int n = kept[window++];
        if (n == 0)
            return;
        const size_t session = (size_t) rows[first].session;
        if (facts.has_drafter) {
            Part& last = *sessions_.back()[session];
            std::vector<int32_t> tokens;
            for (size_t r = first; r < first + (size_t) n; ++r)
                tokens.push_back(rows[r].token);
            m_.note_tokens(last.state, tokens.data(), n, rows[first].pos, (int) first);
            last.census.count(tokens);
        }
        if (end == first + 1)   // (run_rows kept it)
            return;
        for (size_t k = 0; k < models_.size(); ++k) {
            Part& p = *sessions_[k][session];
            models_[k].keep_tokens(p.state, n, (int) first);
            p.pos += n;
        }
    });
    return true;   // (wait_state waits)
}

int PagedNemoChonk::propose(serve::PagedPart& last, int session, int32_t token, int64_t pos, int n, int32_t* out,
                            std::string& err, spec::DraftContext* draft) {
    if (n <= 0)
        return 0;
    const Part& p = static_cast<Part&>(last);
    const auto keep = [&](int i, float probability) {
        if (draft && draft->probs)
            draft->probs[i] = probability;
        return !draft || draft->keep_draft(i, probability);
    };
    const bool draws = sampler().wants_drawn_drafts(session);
    const int before = m_.count_drafted();
    const int got = m_.draft(p.state, token, pos, std::min(n, kWindowTokens - 1), p.census.get_vocabulary(), out, keep,
                             while_guessing, draws ? &sampler().get_sampling(session) : nullptr);
    if (got < 0) {
        err = "the GPU failed while the drafter guessed";
        return -1;
    }
    if (draws && got > 0)
        sampler().set_draft_lists(session, pos, {out, out + got}, m_.get_draft_lists(before));
    return got;
}

bool PagedNemoChonk::switch_drafter(bool on, std::string&) {
    drafting_ = on;
    if (!on && !usage_.empty())   // (or the adaptive tier brings its experts back)
        std::fill(usage_.begin() + (ptrdiff_t) (facts.n_layers * facts.n_expert), usage_.end(), 0.0f);
    PagedCard& card = cards_.back();
    int64_t most = 0;
    std::vector<ExpertKey> ranking = get_card_ranking(card.lb, card.le, most);
    std::erase_if(ranking, [&](const ExpertKey& key) {   // (a lender has it already)
        return key.layer < facts.n_layers && std::any_of(cards_.begin(), cards_.end(), [&](const PagedCard& c) {
            return !c.lent.empty() && c.lent[(size_t) (key.layer * facts.n_expert + key.expert)] != core::kNotResident;
        });
    });
    card.experts.set_ranking(ranking, std::min((int64_t) ranking.size(), card.experts.count_fitting(ranking)));
    return true;
}

/// Counts the experts that the step's first `n_rows` rows and its guesses used, for the adaptive tier.
void PagedNemoChonk::count_uses(size_t n_rows) {
    if (!m_.take_draft_routes(routes_) || usage_.empty())
        return;
    for (const int32_t expert : routes_)
        usage_[(size_t) (facts.n_layers * facts.n_expert + expert)] += 1.0f;
    const size_t K = (size_t) m_.geometry().n_expert_used;
    for (size_t k = 0; k < models_.size(); ++k) {
        if (!models_[k].copy_window_routes(routes_))
            return;
        const PagedCard& card = get_model_card(k);
        for (size_t l = (size_t) card.lb; l < (size_t) card.le; ++l)
            for (size_t i = 0; i < n_rows * K; ++i) {
                const int32_t expert = routes_[l * (size_t) kWindowTokens * K + i];
                if (expert >= 0)
                    usage_[l * (size_t) facts.n_expert + (size_t) expert] += 1.0f;
            }
    }
}

void PagedNemoChonk::count_prompt_uses(int64_t n) {
    const float left = std::pow(o_.get_use_decay(), (float) n);
    for (size_t k = 0; k < models_.size(); ++k) {
        const std::vector<float> uses = models_[k].take_prompt_uses();
        const PagedCard& card = get_model_card(k);
        const size_t E = (size_t) facts.n_expert,
                     end = std::min({(size_t) card.le * E, uses.size(), usage_.size()});
        for (size_t i = (size_t) card.lb * E; i < end; ++i)
            usage_[i] = usage_[i] * left + uses[i];
    }
}

// The state beside the pages: the position and the restore points.
bool PagedNemoChonk::save_state(const PagedParts& parts, std::vector<uint8_t>& state, std::string&) const {
    std::vector<const RestorePoints*> cards;
    for (size_t k = 0; k < models_.size(); ++k)
        cards.push_back(&get_part(parts, k).points);
    state = pack_restore_points(get_part(parts, 0).pos, cards);
    return true;
}

bool PagedNemoChonk::restore_state(const std::vector<uint8_t>& state, const PagedParts& parts,
                                   const std::vector<int32_t>& live, int64_t, std::string& err) const {
    std::vector<uint64_t> card_bytes;
    for (const ConversationRegions& regions : regions_)
        card_bytes.push_back(regions.recurrent_bytes);
    int64_t pos = 0;
    std::vector<RestorePoints> points;
    if (!unpack_restore_points(state, card_bytes, pos, points) || pos != (int64_t) live.size()) {
        err = "the paused conversation's restore points are damaged";
        return false;
    }
    for (size_t k = 0; k < models_.size(); ++k) {
        Part& p = get_part(parts, k);
        p.pos = pos;
        p.points = std::move(points[k]);
        p.census = {};
    }
    get_part(parts, models_.size() - 1).census.count(live);
    return true;
}

/// Reads the program's own options from `argv`, which holds no others.  -1: go on, else the exit status.
int read_options(int argc, char** argv, ProgramOptions& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = get_primary_option(argv[i]);
        if (a == "--serve")
            continue;
        if (i + 1 >= argc) {
            std::fprintf(stderr, "error: %s: unknown option %s, or one without its value\n", kProgram.c_str(),
                         a.c_str());
            return 2;
        }
        const std::string v = argv[++i];
        if (a == "--model")
            o.model = v;
        else if (a == "--mtp")
            o.drafter = v;
        else if (a == "--max-context")
            o.context = std::atoll(v.c_str());
        else if (a == "--prefill-chunk")
            o.prompt_ceiling = v == "auto" ? 0 : std::clamp(std::atoi(v.c_str()), kWindowTokens, kMostPromptTokens);
        else if (a == "--batch")
            o.batch = std::max(0, std::atoi(v.c_str()));
        else if (a == "--layer-split")
            o.split.layer_split = v;
        else if (a == "--split-device")
            o.split.split_device = v;
        else if (a == "--expert-cache")
            o.gpu_experts = v == "auto" ? -1 : std::atoll(v.c_str());
        else if (a == "--adapt-every")
            o.adapt_every = std::atoi(v.c_str());
        else if (a == "--adapt-swaps")
            o.adapt_swaps = std::atoi(v.c_str());
        else if (a == "--adapt-min-gain")
            o.adapt_min_gain = (float) std::atof(v.c_str());
        else if (a == "--adapt-decay")
            o.adapt_decay = program::adapt_decay_checked(std::atof(v.c_str()));
        else if (a == "--eos-ids") {
            std::string err;
            if (!serve::parse_i64_list(v.c_str(), o.end_tokens, err)) {
                std::fprintf(stderr, "error: %s: --eos-ids: %s\n", kProgram.c_str(), err.c_str());
                return 2;
            }
        } else {
            std::fprintf(stderr, "error: %s: unknown option %s\n", kProgram.c_str(), a.c_str());
            return 2;
        }
    }
    if (!o.model.empty() && o.context > 0)
        return -1;
    std::fprintf(stderr, "error: %s: --model FILE.gguf is needed, and a --max-context above 0\n", kProgram.c_str());
    return 2;
}

/// Chooses how many tokens of a prompt the GPUs read at a time.  The most expensive part, copying the experts from RAM,
/// costs little more for 2048 tokens than for 512.  With `has_long_runs` it is done once for up to prompt_ceiling
/// tokens, which go through each layer 2048 at a time.
void choose_prompt_tokens(const std::vector<int>& devices, bool has_long_runs, ProgramOptions& o) {
    constexpr uint64_t kLargeGpu = 11ull << 30;
    const bool are_large = std::all_of(devices.begin(), devices.end(), [](int device) {
        return core::device_info(device).total_bytes >= kLargeGpu;
    });
    const int chosen = are_large ? 2048 : 512, most = has_long_runs ? kMostPromptTokens : chosen;
    if (o.prompt_ceiling == 0)
        o.prompt_ceiling = most;
    o.prompt_tokens = has_long_runs ? std::min(chosen, o.prompt_ceiling) : std::min(o.prompt_ceiling, 4096);
    o.prompt_ceiling = has_long_runs ? (int) std::min<int64_t>(o.prompt_ceiling, std::max<int64_t>(o.context, 1))
                                     : o.prompt_tokens;
}

/// Gets about what a GPU's work buffers for prompts of `tokens` tokens at a time take, the kernel libraries among them.
uint64_t get_buffer_bytes(int tokens) { return (uint64_t) tokens * (600ull << 10) + (600ull << 20); }

/// Opens the card's page pool for the conversations and the experts of the layers of its `model`, or for every layer's
/// experts when it only lends some (null).
bool open_card_pool(const PagedNemoChonk& paged, const Model* model, const PagedSettings& s, int64_t context,
                    PagedCard& card, std::string& err) {
    const uint64_t keep = s.get_vram_reserve_bytes();
    int64_t most = 0;
    const std::vector<ExpertKey> ranking = paged.get_card_ranking(card.lb, card.le, most);
    const std::vector<ExpertKey> wanted = model ? ranking : paged.facts.split_ranking;
    const std::vector<uint64_t> expert_bytes = paged.get_all_expert_bytes();
    core::StateLayout layout;
    if (!paged.get_card_layout(card, card.lb, card.le, layout, err))
        return false;
    serve::CardPoolPlan plan = serve::plan_card_pool(card, s, layout, context, choose_page_bytes(paged.get_weights()),
                                                     expert_bytes, wanted, (int64_t) wanted.size(), keep,
                                                     model ? model->weights().get_gpu_bytes() : 0);
    if (plan.bytes < serve::kChunkBytes) {   // (layers without experts need less than the pool's least step)
        plan.bytes = std::min(plan.room, serve::kChunkBytes);
        plan.config.chunk_bytes = serve::get_chunk_bytes(plan.bytes, plan.config.page_bytes);
    }
    plan.config.label_expert = serve::get_expert_labels(paged.facts.n_layers);
    const core::OnDevice on(card.dev);
    if (!card.experts.open(serve::get_gpu_chunk_memory(card.dev, plan.config.chunk_bytes), plan.bytes, layout,
                           plan.config, expert_bytes, paged.facts.n_expert, most, ranking, {false, keep}, err)) {
        err = serve::get_gpu_pool_error(card, plan, err);
        return false;
    }
    card.experts.set_ranking(ranking, most);
    serve::say_gpu_pool(kProgram, card, plan);
    return true;
}

/// Chooses how the GPUs' pools follow the experts in use, where the options do not say.
void choose_adaption(bool counts_prompts, ProgramOptions& o) {
    // Beside a separate GPU each missing expert costs a step 0.12 ms, and a text uses its experts in bursts: the counts
    // halve every 16 steps, and every step up to 64 experts trade places, of any layers.  In eight chats on an RTX 3080
    // and 3060 the CPU so computed 37 to 118 of a step's 640 experts, and 97 to 251 when the counts halved every 197
    // steps and experts stayed within their layer.  The other values were a Strix Halo's.
    const int every = counts_prompts ? 1 : 4, swaps = counts_prompts ? 64 : 8;
    const float min_gain = counts_prompts ? 1.0f : 1.5f, decay = counts_prompts ? 0.841f : 0.7f;
    o.swaps_across_layers = counts_prompts;
    o.adapt_every = o.adapt_every < 0 ? every : o.adapt_every;
    o.adapt_swaps = o.adapt_swaps < 0 ? swaps : o.adapt_swaps;
    o.adapt_min_gain = o.adapt_min_gain < 0 ? min_gain : o.adapt_min_gain;
    o.adapt_decay = o.adapt_decay < 0 ? decay : o.adapt_decay;
}

/// Tells whether the CPU should compute the experts in RAM in a step (Model::set_cpu_experts): not beside GPUs that
/// share the RAM, which read them as fast as their own.
bool does_cpu_take_ram(const std::vector<int>& devices) {
    const bool shares = std::any_of(devices.begin(), devices.end(), [](int device) {
        std::string name;
        uint64_t total = 0, free = 0;
        bool is_integrated = false;
        core::read_gpu_memory(device, name, total, free, is_integrated);
        return is_integrated;
    });
    return settings().is_on("cpu-ram-experts", !shares);
}

int fail(const std::string& why, int status = 1) {
    std::fprintf(stderr, "error: %s: %s\n", kProgram.c_str(), why.c_str());
    return status;
}

/// Takes the GPUs that lend experts out of `stages`, all but the last, which then runs every layer: --layer-split
/// auto's first choice, as the GPUs then work at the same time (docs/ENGINE_NOTES_RTX_3000.md).  None when the user
/// chose the cuts or --remote-experts off, or when these GPUs or experts do not allow it; the GPUs then split the
/// layers.
std::vector<int> take_lenders(serve::SplitStages& stages, const std::vector<kernels::NativeExpertLayout>& layouts,
                              const PagedSettings& s) {
    if (stages.devices.size() < 2 || !stages.cuts.empty() || s.remote_experts == "off" ||
        !core::get_hop_refusal(stages.devices).empty() || !LentExperts::takes(layouts))
        return {};
    const std::vector<int> lenders(stages.devices.begin(), stages.devices.end() - 1);
    stages.devices = {stages.devices.back()};
    return lenders;
}

}  // namespace

int run_paged_engine(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // each protocol line reaches the server as it is printed
    platform::fine_timer();
    PagedSettings settings;
    if (const int status = serve::take_paged_options(argc, argv, kProgram, settings); status >= 0)
        return status;
    ProgramOptions o;
    if (const int status = read_options(argc, argv, o); status >= 0)
        return status;
    const bool has_drafter = !o.drafter.empty();
    settings.drafter = settings.drafter && has_drafter;
    settings.drafter_auto = settings.drafter_auto && has_drafter;
    if (settings.step.concurrent < 0)
        settings.step.concurrent = serve::get_default_concurrent(o.batch, settings.step.rows);
    serve::set_planned_draft_defaults(settings, has_drafter);
    if (const std::string why = serve::get_step_settings_problem(settings.step, kWindowTokens); !why.empty())
        return fail(why, 2);
    std::string err;
    serve::SplitStages stages{{0}, {}};
    const bool names_split = !o.split.layer_split.empty();
    if (names_split && !(err = serve::read_split_stages(o.split, {}, stages)).empty())
        return fail(err, 2);
    // (only auto lends experts; whether these cards can is known too late for this, once the runtime has started)
    serve::set_paged_runtime_env(settings, names_split && stages.cuts.empty());
    if (names_split && !(err = serve::fill_split_devices(stages, core::device_count())).empty())
        return fail(err, 2);
    core::apply_gpu_defaults();

    serve::get_protocol().start_status("Reading the model's weights");
    std::deque<Model> models(1);
    if (!models[0].open(o.model, o.drafter, err))
        return fail(err);
    const Weights& weights = models[0].weights();
    std::vector<kernels::NativeExpertLayout> layouts;
    for (const LayerWeights& w : weights.layers())
        layouts.push_back(w.moe.expert);
    const std::vector<int> all_devices = stages.devices, lenders = take_lenders(stages, layouts, settings);
    choose_prompt_tokens(all_devices, stages.devices.size() == 1 && LentExperts::takes(layouts), o);
    if (!lenders.empty()) {
        settings.remote_experts = "on";   // (they do nothing else)
        if (settings.copy_back == "auto")   // (nobody waits for these copies, but for an expert only the SSD has)
            settings.copy_back = "on";
    } else if (names_split) {
        if (settings.remote_experts == "auto")
            settings.remote_experts = "off";   // (PagedNemoChonk::attach_hop refuses "on")
        while (models.size() < stages.devices.size())
            if (!models.emplace_back().open(o.model, o.drafter, err))
                return fail(err);
        std::vector<int32_t> ranked_layers;
        for (const ExpertKey& key : get_ranking(weights, o.gpu_experts))
            ranked_layers.push_back(key.layer);
        const uint64_t keep = settings.get_vram_reserve_bytes() + get_buffer_bytes(o.prompt_tokens);
        err = serve::fill_split_cuts(stages, settings, keep, get_split_sizes(weights, choose_page_bytes(weights)),
                                     std::move(ranked_layers), kProgram);
        if (!err.empty())
            return fail(err, 2);
    }

    std::deque<LentExperts> lent(lenders.size());
    core::ExpertFiles files;
    core::RamExperts ram;
    CpuExperts cpu;
    PagedCards cards;
    const bool cpu_takes_ram = !settings.gpu_experts_only && does_cpu_take_ram(stages.devices);
    if (settings.popularity_decay > 0)   // (--expert-half-life: count_prompt_uses follows it too)
        o.adapt_decay = (float) std::pow(settings.popularity_decay, 4);
    choose_adaption(cpu_takes_ram && LentExperts::takes(layouts), o);
    PagedNemoChonk paged(models, stages.cuts, lent, cpu, ram, cpu_takes_ram, cards, o, settings.drafter);
    const auto get_layers = [&](size_t k) { return serve::get_card_layers(stages.cuts, k, paged.facts.n_layers); };
    for (size_t k = 0; k < models.size(); ++k) {
        const auto [lb, le] = get_layers(k);
        if (!paged.can_run_layers(lb, le))
            return fail("layers " + std::to_string(lb) + " to " + std::to_string(le - 1) +
                        " have no recurrent layer, which each card of a layer split needs", 2);
        if (!models[k].load(lb, le, o.prompt_tokens, o.context, stages.devices[k], err, o.prompt_ceiling))
            return fail(err);
    }
    std::vector<LentExperts*> lent_experts;
    for (size_t s = 0; s < lenders.size(); ++s) {
        const core::OnDevice on(stages.devices.back());
        if (!lent[s].init(models.back().geometry(), layouts, lenders[s], o.prompt_ceiling, kWindowTokens, err))
            return fail(err);
        lent_experts.push_back(&lent[s]);
    }
    models.back().set_lenders(lent_experts);
    if (!files.open(weights.get_file_paths(), weights.get_expert_files(), err))
        return fail(err);
    if (!paged.make_host_buffers())
        return fail("the RAM has no room for the buffers that prompts need");

    const std::vector<uint64_t> expert_bytes = paged.get_all_expert_bytes();
    kernels::init_routing_counts((int) paged.facts.n_layers, (int) paged.facts.n_expert, 1);
    std::vector<const uint8_t*> pages;   // each card's first page, where its copy back to RAM is timed
    const auto add_card = [&](int device, std::pair<int64_t, int64_t> layers, const Model* model) {
        PagedCard& card = serve::add_paged_card(cards, device, layers.first, layers.second, kProgram,
                                                *std::max_element(expert_bytes.begin(), expert_bytes.end()));
        if (!open_card_pool(paged, model, settings, o.context, card, err))
            return false;
        pages.push_back(card.experts.pool().page_address(0));
        return true;
    };
    for (int lender : lenders)
        if (!add_card(lender, {0, 0}, nullptr))
            return fail(err);
    for (size_t k = 0; k < models.size(); ++k)
        if (!add_card(stages.devices[k], get_layers(k), &models[k]))
            return fail(err);
    if (!serve::open_ram_pool(kProgram, settings, files, kRamHeadroom, kStagedExperts, paged.get_whole_layout(), cards,
                              paged.facts.expert_bytes, paged.facts.n_expert, get_ranking(weights, -1), pages, 0, ram,
                              err) ||
        !cpu.start(weights, ram, std::max({o.prompt_tokens, o.prompt_ceiling, kWindowTokens}), stages.devices, err))
        return fail(err);
    for (size_t k = 0; k < models.size(); ++k) {
        models[k].set_cpu_experts(&cpu, k, cpu_takes_ram);
        models[k].set_use_decay(o.get_use_decay());
    }
    return serve::serve_paged_model(paged, cards, ram, settings);
}

}  // namespace strata::nemochonk
