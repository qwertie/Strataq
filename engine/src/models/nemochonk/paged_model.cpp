// src/models/nemochonk/paged_model.cpp - see include/strata/models/nemochonk/paged_model.hpp.
#include "strata/models/nemochonk/paged_model.hpp"

#include "strata/base/gpu/device.hpp"
#include "strata/base/gpu/on_device.hpp"
#include "strata/base/gpu/runtime.hpp"
#include "strata/base/platform/os.hpp"
#include "strata/base/settings.hpp"
#include "strata/common/kernels/routing_stats.hpp"
#include "strata/common/sample/row_runs.hpp"
#include "strata/common/sample/sampler_params.hpp"
#include "strata/common/serve/paged_engine.hpp"
#include "strata/common/serve/penalty_history.hpp"
#include "strata/common/settings_list.hpp"
#include "strata/common/state/conversation_block_tables.hpp"
#include "strata/common/state/restore_points.hpp"
#include "strata/core/gpu_defaults.hpp"
#include "strata/models/common/adapt_decay.hpp"
#include "strata/models/nemochonk/model.hpp"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>

namespace strata::nemochonk {
namespace {

using core::ExpertKey;
using core::StateLayout;
using serve::PagedCard;
using serve::PagedCards;
using serve::PagedParts;
using serve::PagedSettings;

const std::string kProgram = "strata-nemochonk";
constexpr uint64_t kRamHeadroom = 8ull << 30;   ///< the RAM that the RAM's pool leaves free at its largest
constexpr int kStagedExperts = 16;              ///< the RAM pool's buffers for experts read from the SSD
constexpr int kMaxRestorePoints = 16;

struct ProgramOptions {
    std::string model;
    std::string drafter;           ///< --mtp: the drafter's GGUF file; empty: none
    int64_t context = 32768;       ///< --max-context
    int prompt_tokens = 0;         ///< --prefill-chunk: the tokens of a prompt that the GPU reads at a time; 0: auto
    std::vector<int64_t> end_tokens{2};   ///< --eos-ids
    int batch = 0;                 ///< --batch
    int64_t gpu_experts = -1;      ///< --expert-cache: the most experts in the GPU's pool; -1: as many as fit
    int adapt_every = 4, adapt_swaps = 8;             ///< --adapt-every, --adapt-swaps
    float adapt_min_gain = 1.5f, adapt_decay = 0.7f;  ///< --adapt-min-gain, --adapt-decay
};

/// Where a conversation's state is in a pool: one fixed region of every GDP layer's recurrent state and convolution
/// history and of the drafter's last hidden state, then the rows of each MQA layer and of the drafter's.
struct ConversationRegions {
    static constexpr size_t kRecurrent = 0;
    std::vector<uint64_t> gdp;   ///< per layer: where its state starts in the fixed region; the history follows it
    std::vector<size_t> kv;      ///< per layer, the drafter's last: the region of its K/V rows; its index keys' follows
    uint64_t last_hidden = 0;    ///< where the drafter's hidden state starts in the fixed region
    uint64_t recurrent_bytes = 0;
    StateLayout layout;
};
uint64_t get_state_bytes(const Geometry& g) { return (uint64_t) g.gdp_state_floats() * sizeof(float); }
uint64_t get_history_bytes(const Geometry& g) {
    return (uint64_t) (g.gdp_conv_channels() * (g.gdp_taps - 1)) * sizeof(float);
}
ConversationRegions describe_conversation(const Geometry& g, bool has_drafter) {
    ConversationRegions r;
    for (const Layer& l : g.layers) {
        r.gdp.push_back(r.recurrent_bytes);
        if (l.mixer == Mixer::Gdp)
            r.recurrent_bytes += get_state_bytes(g) + get_history_bytes(g);
    }
    r.last_hidden = r.recurrent_bytes;
    if (has_drafter)
        r.recurrent_bytes += (uint64_t) g.n_embd * sizeof(float);
    r.layout.add(core::RegionKind::fixed, r.recurrent_bytes, 1, 1, "Recurrent state");
    const auto add_rows = [&](bool has_rows, const char* kv, const char* index) {
        r.kv.push_back(r.layout.regions.size());
        if (!has_rows)
            return;
        r.layout.add(core::RegionKind::per_token, MqaCache::kKvBytes, 1, 1, kv);
        r.layout.add(core::RegionKind::per_token, MqaCache::kIndexBytes, 1, 1, index);
    };
    for (const Layer& l : g.layers)
        add_rows(l.mixer == Mixer::Mqa, "Keys and values", "Index keys");
    add_rows(has_drafter, "Drafter's keys and values", "Drafter's index keys");
    return r;
}

/// The recurrent state after a conversation's first `pos` tokens, in RAM.  The rest of its state is a row a token.
struct RestorePoint {
    int64_t pos = 0;
    bool shared = false;
    uint64_t used = 0;
    std::vector<uint8_t> state;
};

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

/// A conversation's state: its regions in the GPU's pool and its restore points.
struct Part final : serve::PagedPart {
    const Model& model;
    const ConversationRegions& regions;
    const int device;
    const int64_t context;
    core::ConversationBlockTables tables;
    ConversationState state;             ///< where the kernels find it
    int64_t pos = 0;                     ///< the tokens its recurrent state holds
    std::vector<RestorePoint> points;
    uint64_t clock = 0;                  ///< of the points' uses
    kernels::SamplerParams sampling;     ///< of its request
    TokenCensus census;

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
        core::gpu_memset_async(tables.get_fixed_address(ConversationRegions::kRecurrent), 0,
                               (size_t) regions.recurrent_bytes, model.stream());
        model.wait();
        points.clear();
        pos = 0;
    }
    void set_layers(int64_t, int64_t) override {}
    uint64_t bytes() const override { return tables.bytes(); }
    core::ConversationId id() const override { return tables.id(); }
    int64_t get_pool_tokens(int64_t tokens) const override { return tokens; }

    /// Keeps the state at `pos` as a restore point, giving up an older one when there are `most`.
    bool keep_point(bool is_shared, int most, std::string& err) {
        RestorePoint* const p = core::make_restore_point_room(points, clock, pos, is_shared, most, core::mark_victim);
        if (!p)
            return true;   // (kept already, or not worth another's place)
        p->state.resize((size_t) regions.recurrent_bytes);
        if (model.wait() && core::gpu_copy(p->state.data(), get_recurrent(), p->state.size()))
            return true;
        points.pop_back();
        err = "the recurrent state could not be copied from the GPU";
        return false;
    }
    /// Goes back to the restore point at `tokens`, dropping those after it.
    bool go_back(int64_t tokens, std::string& err) {
        if (tokens == pos)
            return true;
        const RestorePoint* const p = core::touch_restore_point(points, clock, tokens);
        if (!p || !model.wait() || !core::gpu_copy(get_recurrent(), p->state.data(), p->state.size())) {
            err = "no restore point at token " + std::to_string(tokens);
            return false;
        }
        pos = tokens;
        std::erase_if(points, [&](const RestorePoint& x) { return x.pos > tokens; });
        return true;
    }

private:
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
        state.gdp.resize(g.layers.size());
        state.mqa.resize(g.layers.size());
        for (size_t l = 0; l < g.layers.size(); ++l)
            if (g.layers[l].mixer == Mixer::Gdp) {
                uint8_t* const at = get_recurrent() + regions.gdp[l];
                state.gdp[l] = {(float*) at, (float*) (at + get_state_bytes(g))};
            } else {
                state.mqa[l] = get_cache(l);
            }
        if (model.weights().drafter()) {
            state.drafter = get_cache(g.layers.size());
            state.last_hidden = (float*) (get_recurrent() + regions.last_hidden);
        }
        return true;
    }
};
Part& get_part(const PagedParts& parts) { return static_cast<Part&>(*parts[0]); }

/// The model for the paged engine, on one GPU.  The GPU computes the experts of its pool and reads those of the RAM's
/// pool in place; the CPU computes the ones that neither holds (CpuExperts).
class PagedNemoChonk final : public serve::PagedModel {
public:
    PagedNemoChonk(Model& model, CpuExperts& cpu, PagedCards& cards, const ProgramOptions& o, bool drafting)
        : m_(model), cpu_(cpu), cards_(cards), o_(o),
          regions_(describe_conversation(model.geometry(), model.weights().drafter() != nullptr)), drafting_(drafting) {
        const Geometry& g = m_.geometry();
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
        facts.restore_points = core::get_restore_point_cap(regions_.recurrent_bytes, kMaxRestorePoints);
        for (const LayerWeights& w : m_.weights().layers())
            facts.expert_bytes.push_back(w.moe.expert.bytes);
        facts.gpu_experts = o.gpu_experts;
        facts.adapt_every = o.adapt_every;
        facts.adapt_swaps = o.adapt_swaps;
        facts.adapt_min_gain = o.adapt_min_gain;
        facts.adapt_decay = o.adapt_decay;
        facts.row_bytes = (uint64_t) g.n_embd * sizeof(float);
        facts.drafter_start = "--mtp FILE.gguf";
        facts.drafter_label = "MTP";
        if (const DrafterWeights* const d = m_.weights().drafter()) {
            facts.has_drafter = true;
            facts.drafter_expert_bytes = d->layer.moe.expert.bytes * (uint64_t) g.n_expert;
        }
        const size_t experts = (size_t) ((g.n_layers() + facts.has_drafter) * g.n_expert);
        residency_.assign(experts, core::kNotResident);
        if (o.adapt_every > 0 && o.adapt_swaps > 0)
            usage_.assign(experts, 0.0f);
    }

    const StateLayout& get_layout() const { return regions_.layout; }
    /// Gets the bytes of an expert of each layer, the drafter's (when there is one) last.
    std::vector<uint64_t> get_all_expert_bytes() const {
        std::vector<uint64_t> bytes = facts.expert_bytes;
        if (facts.has_drafter)
            bytes.push_back(m_.weights().drafter()->layer.moe.expert.bytes);
        return bytes;
    }
    /// Gets every expert of the model's layers, those of the same number in each layer together, so that a pool holds
    /// the same share of every layer.  (No profile of their use exists yet; the adaptive tier learns it.)
    std::vector<ExpertKey> get_ranking() const {
        std::vector<ExpertKey> ranking;
        for (int64_t e = 0; e < facts.n_expert; ++e)
            for (int64_t l = 0; l < facts.n_layers; ++l)
                if (facts.expert_bytes[(size_t) l] > 0)
                    ranking.push_back({(int32_t) l, (int32_t) e});
        return ranking;
    }

    // ---- per card

    PagedParts make_parts(PagedCard& card, size_t, size_t count, std::string&) override {
        PagedParts parts;
        for (size_t i = 0; i < count; ++i) {
            parts.push_back(std::make_unique<Part>(m_, regions_, card.dev, facts.context));
            sessions_.push_back(static_cast<Part*>(parts.back().get()));
        }
        return parts;
    }
    bool get_card_layout(const PagedCard&, int64_t, int64_t, StateLayout& layout, std::string&) const override {
        layout = regions_.layout;
        return true;
    }
    std::vector<ExpertKey> get_card_ranking(int64_t, int64_t, int64_t& max_experts) const override {
        std::vector<ExpertKey> ranking;   // the drafter's first: it goes without those that the GPU lacks
        for (int64_t e = 0; drafting_ && e < facts.n_expert; ++e)
            ranking.push_back({(int32_t) facts.n_layers, (int32_t) e});
        std::vector<ExpertKey> trunk = get_ranking();
        if (o_.gpu_experts >= 0 && trunk.size() > (size_t) o_.gpu_experts)
            trunk.resize((size_t) o_.gpu_experts);
        ranking.insert(ranking.end(), trunk.begin(), trunk.end());
        max_experts = (int64_t) ranking.size();
        return ranking;
    }
    std::vector<int32_t>& get_residency() override { return residency_; }
    bool publish_residency(const PagedCard& card, const std::vector<const uint8_t*>& host, std::string& err) override {
        std::vector<const uint8_t*> at(residency_.size(), nullptr);
        for (size_t i = 0; i < at.size(); ++i)
            if (residency_[i] != core::kNotResident)
                at[i] = card.experts.pool().page_address((core::PageId) residency_[i]);
            else if (i < host.size())
                at[i] = host[i];
        const core::OnDevice on(card.dev);
        return m_.set_expert_addresses(at, err);
    }
    bool reads_ram_experts() const override { return true; }
    std::vector<float>& get_usage() override { return usage_; }
    int64_t get_cpu_experts() const override { return cpu_.get_computed(); }
    bool set_card_layers(const PagedCard&, std::string& err) override { return refuse_split(err); }
    core::LayerSizes get_layer_sizes(uint64_t page) const override {
        core::LayerSizes sizes;
        const Geometry& g = m_.geometry();
        for (size_t l = 0; l < g.layers.size(); ++l) {
            const bool is_gdp = g.layers[l].mixer == Mixer::Gdp;
            sizes.dense.push_back(m_.weights().get_gpu_bytes() / g.layers.size());
            sizes.expert.push_back((facts.expert_bytes[l] + page - 1) / page * page);
            sizes.fixed_state.push_back(is_gdp ? get_state_bytes(g) + get_history_bytes(g) : 0);
            sizes.token_bytes.push_back(is_gdp ? 0 : MqaCache::kKvBytes + MqaCache::kIndexBytes);
        }
        return sizes;
    }
    bool can_run_layers(int64_t lb, int64_t le) const override { return lb == 0 && le == facts.n_layers; }
    core::RegionSpan get_gpu_span(const PagedCard&) const override { return {}; }
    core::RegionSpan get_ram_span(int64_t, int64_t) const override { return {}; }
    bool attach_hop(PagedCard&, std::string& err) override { return refuse_split(err); }
    void set_hop_holders(const int32_t*) override {}
    void report_hops() const override {}

    // ---- per conversation

    bool prepare_images(const serve::Command& request, const std::vector<int64_t>&,
                        std::vector<core::ConversationImageKey>&, std::string& err) override {
        if (!request.find("pictures"))
            return true;
        err = "this engine cannot read pictures yet";
        return false;
    }
    void attach_images(const PagedParts&) override {}
    void start_request(int session, const serve::RequestStart& r) override {
        sessions_[(size_t) session]->sampling = sample::get_sampler_params(r.sampling);
    }
    bool save_state(const PagedParts& parts, std::vector<uint8_t>& state, std::string& err) const override;
    bool restore_state(const std::vector<uint8_t>& state, const PagedParts& parts, const std::vector<int32_t>& live,
                       int64_t kept, std::string& err) const override;
    bool get_session_identity(core::SessionFileIdentity& id, std::string& err) const override {
        std::vector<core::SessionModelFile> files;
        for (const std::string& path : m_.weights().get_file_paths())
            files.push_back({"weights " + std::to_string(files.size()), path});
        core::SessionIdentityBuilder config(0x4e454d4f43484f4eull);
        config.i64("context", facts.context);
        config.i64("drafter", facts.has_drafter);
        id.config = config.digest();
        return core::session_model_fingerprint(files, id.model, err);
    }
    bool keep_restore_point(const PagedParts& parts, const std::vector<int64_t>&, int64_t tokens, bool shared,
                            std::string& err) override {
        Part& p = get_part(parts);
        if (p.pos == tokens)
            return p.keep_point(shared, facts.restore_points, err);
        err = "the recurrent state is at token " + std::to_string(p.pos) + ", not " + std::to_string(tokens);
        return false;
    }
    std::vector<int64_t> get_rewind_points(const PagedParts& parts) const override {
        std::vector<int64_t> at;
        for (const RestorePoint& p : get_part(parts).points)
            at.push_back(p.pos);
        return at;
    }
    uint64_t get_host_state_bytes(const PagedParts& parts) const override {
        uint64_t bytes = 0;
        for (const RestorePoint& p : get_part(parts).points)
            bytes += p.state.capacity();
        return bytes;
    }
    bool rewind(const PagedParts& parts, int64_t tokens, std::string& err) override {
        return get_part(parts).go_back(tokens, err);
    }
    void forget_drafts(int) override {}   // (its state is in the pages)

    // ---- the prompt and the step

    int64_t get_prompt_chunk(int64_t, bool) const override { return o_.prompt_tokens; }
    bool read_prompt(const PagedParts& parts, const std::vector<int64_t>& ids, int64_t from, int64_t n, bool,
                     const PromptControl& control, int64_t& took, std::string& err) override;
    void set_step_histories(const std::vector<const std::vector<int32_t>*>& histories) override {
        histories_ = histories;
    }
    bool run_rows(const std::vector<spec::StepRow>& rows, std::vector<int32_t>& picks, std::string& err) override;
    bool keep_rows(const std::vector<spec::StepRow>& rows, const std::vector<int>& kept, bool,
                   std::string& err) override;
    int propose(serve::PagedPart& last, int session, int32_t token, int64_t pos, int n, int32_t* out,
                std::string& err, spec::DraftContext* draft) override;
    bool switch_drafter(bool on, std::string& err) override;
    void set_draft_rule(kernels::DraftRule) override {}   // (a guess stays when the sampler picks the same token)
    int get_experts_per_token() const override { return (int) m_.geometry().n_expert_used; }
    void describe(Json& info) const override {
        info.add("engine", STRATA_VERSION).add("kv", facts.kv_quantization)
            .add("converted_to_8_bit", m_.weights().has_converted());
    }

private:
    static bool refuse_split(std::string& err) {
        err = "this engine runs on one GPU";
        return false;
    }
    /// Draws the token after each of `rows`, which the last run had as `windows`.
    bool pick_tokens(const std::vector<spec::StepRow>& rows, const std::vector<Window>& windows,
                     std::vector<int32_t>& picks, std::string& err);
    bool make_pick_room(size_t history);
    void count_uses(size_t n_rows);

    Model& m_;
    CpuExperts& cpu_;
    PagedCards& cards_;
    const ProgramOptions o_;
    const ConversationRegions regions_;
    bool drafting_;   ///< whether the pool should hold the drafter's experts
    std::vector<Part*> sessions_;
    std::vector<int32_t> residency_;
    std::vector<float> usage_;
    std::vector<const std::vector<int32_t>*> histories_;   ///< per row of the next step
    std::vector<int32_t> routes_;                          ///< copy_window_routes' of the last step
    struct Buffers {
        int32_t *picks = nullptr, *history = nullptr;
        ~Buffers() {
            core::gpu_free(picks);
            core::gpu_free(history);
        }
    } gpu_;
    size_t history_room_ = 0;
};

bool PagedNemoChonk::read_prompt(const PagedParts& parts, const std::vector<int64_t>& ids, int64_t from, int64_t n,
                                 bool, const PromptControl& control, int64_t& took, std::string& err) {
    Part& p = get_part(parts);
    took = 0;
    if (!p.go_back(from, err))
        return false;
    while (took < n) {
        if (control.should_stop && control.should_stop()) {
            err = "cancelled";   // (between chunks: the state is where on_chunk last said)
            return false;
        }
        const int64_t at = from + took, now = std::min<int64_t>(n - took, o_.prompt_tokens);
        const std::vector<int32_t> tokens(ids.begin() + at, ids.begin() + at + now);
        m_.run({{&p.state, at, 0, (int) now, true}}, tokens.data());
        if (facts.has_drafter) {   // (also while it is off, so that it can guess once it is on)
            m_.note_tokens(p.state, tokens.data(), (int) now, at);
            p.census.count(tokens);
        }
        if (!m_.wait()) {
            err = "the GPU failed while it read the prompt";
            return false;
        }
        p.pos = at + now;
        took += now;
        if (control.on_progress)
            control.on_progress(p.pos);
        if (!control.on_chunk(at, now, err))
            return false;
        if (took < n && control.should_yield && control.should_yield())
            return true;
    }
    // the conversation's next prompt leaves this one at its end or, when its last token is read again, before it
    return p.pos + 1 < (int64_t) ids.size() || p.keep_point(false, facts.restore_points, err);
}

bool PagedNemoChonk::run_rows(const std::vector<spec::StepRow>& rows, std::vector<int32_t>& picks, std::string& err) {
    picks.assign(rows.size(), -1);
    if ((int) rows.size() > kWindowTokens) {
        err = "a step of " + std::to_string(rows.size()) + " rows, of at most " + std::to_string(kWindowTokens);
        return false;
    }
    std::vector<Window> windows;
    std::vector<int32_t> tokens;
    for (const spec::StepRow& row : rows)
        tokens.push_back(row.token);
    const bool ok = spec::for_each_window(rows, [&](size_t first, size_t end) {
        Part& p = *sessions_[(size_t) rows[first].session];
        // a row without guesses is kept in any case, so its state moves on at once
        windows.push_back({&p.state, rows[first].pos, (int) first, (int) (end - first), end == first + 1});
        return p.go_back(rows[first].pos, err);
    });
    if (!ok || windows.empty())
        return ok;
    m_.run(windows, tokens.data());
    for (const Window& w : windows)
        sessions_[(size_t) rows[(size_t) w.row].session]->pos += w.keep;
    const bool has_picks = pick_tokens(rows, windows, picks, err);
    count_uses(rows.size());
    return has_picks;
}

bool PagedNemoChonk::pick_tokens(const std::vector<spec::StepRow>& rows, const std::vector<Window>& windows,
                                 std::vector<int32_t>& picks, std::string& err) {
    const size_t vocab = (size_t) m_.geometry().n_vocab;
    const auto get_sampling = [&](const Window& w) -> const kernels::SamplerParams& {
        return sessions_[(size_t) rows[(size_t) w.row].session]->sampling;
    };
    const auto get_history_length = [&](const Window& w) {   // of the tokens before each row that are penalized
        const size_t row = (size_t) w.row;
        return row < histories_.size() && histories_[row] ? (size_t) get_sampling(w).penalty_last_n : 0;
    };
    size_t longest = 0;
    for (const Window& w : windows)
        longest = std::max(longest, get_history_length(w));
    if (!make_pick_room(longest)) {
        err = "the GPU has no room to draw tokens";
        return false;
    }
    const float* const logits = m_.compute_logits(0, (int) rows.size());
    for (const Window& w : windows) {
        const size_t row = (size_t) w.row, n = (size_t) w.n, length = get_history_length(w);
        int32_t* const on_gpu = length > 0 ? gpu_.history + row * longest : nullptr;
        if (length > 0) {
            std::vector<int32_t> tokens, history(n * length);
            for (size_t r = row; r < row + n; ++r)
                tokens.push_back(rows[r].token);
            kernels::penalty_rows(histories_[row]->data(), (int64_t) histories_[row]->size(), tokens.data(), w.n,
                                  (int) length, history.data());
            if (!core::gpu_copy(on_gpu, history.data(), history.size() * sizeof(int32_t))) {
                err = "the GPU did not take the tokens to penalize";
                return false;
            }
        }
        kernels::SamplerParams sampling = get_sampling(w);
        sampling.counter = sample::get_row_counter(rows[row].pos);
        kernels::sample_tokens(logits + row * vocab, w.n, (int) vocab, on_gpu, (int) length, sampling,
                               gpu_.picks + row, m_.stream());
    }
    if (!m_.wait() || !core::gpu_copy(picks.data(), gpu_.picks, rows.size() * sizeof(int32_t))) {
        err = "the GPU failed in a decode step";
        return false;
    }
    for (size_t r = 0; r < rows.size(); ++r)
        note_logprobs(rows[r].session, rows[r].pos, picks[r], (int64_t) vocab, [&](float* out) {
            return core::gpu_copy(out, logits + r * vocab, vocab * sizeof(float));
        });
    return true;
}

/// Makes the buffers to draw a step's tokens, with `history` penalized tokens for each.
bool PagedNemoChonk::make_pick_room(size_t history) {
    if (!gpu_.picks)
        gpu_.picks = (int32_t*) core::gpu_alloc((size_t) kWindowTokens * sizeof(int32_t));
    if (history * (size_t) kWindowTokens > history_room_) {
        m_.wait();
        core::gpu_free(gpu_.history);
        history_room_ = history * (size_t) kWindowTokens;
        gpu_.history = (int32_t*) core::gpu_alloc(history_room_ * sizeof(int32_t));
    }
    return gpu_.picks && (history == 0 || gpu_.history);
}

bool PagedNemoChonk::keep_rows(const std::vector<spec::StepRow>& rows, const std::vector<int>& kept, bool,
                               std::string& err) {
    size_t window = 0;
    spec::for_each_window(rows, [&](size_t first, size_t end) {
        const int n = kept[window++];
        if (n == 0)
            return;
        Part& p = *sessions_[(size_t) rows[first].session];
        if (facts.has_drafter) {
            std::vector<int32_t> tokens;
            for (size_t r = first; r < first + (size_t) n; ++r)
                tokens.push_back(rows[r].token);
            m_.note_tokens(p.state, tokens.data(), n, rows[first].pos, (int) first);
            p.census.count(tokens);
        }
        if (end == first + 1)   // (run_rows kept it)
            return;
        m_.keep_tokens(p.state, n, (int) first);
        p.pos += n;
    });
    // The engine may pause the conversation or move its pages next, with copies that do not wait for the model's stream
    if (m_.wait())
        return true;
    err = "the GPU failed after a decode step";
    return false;
}

int PagedNemoChonk::propose(serve::PagedPart& last, int, int32_t token, int64_t pos, int n, int32_t* out,
                            std::string& err, spec::DraftContext* draft) {
    if (n <= 0)
        return 0;
    std::vector<int32_t> experts;
    const Part& p = static_cast<Part&>(last);
    const int got = m_.draft(p.state, token, pos, std::min(n, kWindowTokens - 1), p.census.get_vocabulary(), out,
                             [&](int i, float probability) {
                                 if (draft && draft->probs)
                                     draft->probs[i] = probability;
                                 return !draft || draft->keep_draft(i, probability);
                             }, experts);
    if (got < 0) {
        err = "the GPU failed while the drafter guessed";
        return -1;
    }
    if (!usage_.empty())   // (so that the adaptive tier brings in those it uses)
        for (int32_t e : experts)
            usage_[(size_t) (facts.n_layers * facts.n_expert + e)] += 1.0f;
    return got;
}

bool PagedNemoChonk::switch_drafter(bool on, std::string&) {
    drafting_ = on;
    if (!on && !usage_.empty())   // (or the adaptive tier brings its experts back)
        std::fill(usage_.begin() + (ptrdiff_t) (facts.n_layers * facts.n_expert), usage_.end(), 0.0f);
    PagedCard& card = cards_.front();
    int64_t most = 0;
    const std::vector<ExpertKey> ranking = get_card_ranking(card.lb, card.le, most);
    card.experts.set_ranking(ranking, std::min(most, card.experts.count_fitting(ranking)));
    return true;
}

/// Counts the experts that the step's first `n_rows` rows used, for the adaptive tier.
void PagedNemoChonk::count_uses(size_t n_rows) {
    if (usage_.empty() || !m_.copy_window_routes(routes_))
        return;
    const size_t K = (size_t) m_.geometry().n_expert_used, layers = (size_t) facts.n_layers;
    for (size_t l = 0; l < layers; ++l)
        for (size_t i = 0; i < n_rows * K; ++i) {
            const int32_t expert = routes_[l * (size_t) kWindowTokens * K + i];
            if (expert >= 0)
                usage_[l * (size_t) facts.n_expert + (size_t) expert] += 1.0f;
        }
}

// The state beside the pages: the position and the restore points, each its position, whether it is shared, its last
// use and its bytes.
bool PagedNemoChonk::save_state(const PagedParts& parts, std::vector<uint8_t>& state, std::string&) const {
    const Part& p = get_part(parts);
    state.clear();
    const auto add = [&](int64_t v) { state.insert(state.end(), (const uint8_t*) &v, (const uint8_t*) (&v + 1)); };
    add(p.pos);
    add((int64_t) p.points.size());
    for (const RestorePoint& x : p.points) {
        add(x.pos);
        add(x.shared);
        add((int64_t) x.used);
        state.insert(state.end(), x.state.begin(), x.state.end());
    }
    return true;
}

bool PagedNemoChonk::restore_state(const std::vector<uint8_t>& state, const PagedParts& parts,
                                   const std::vector<int32_t>& live, int64_t, std::string& err) const {
    Part& p = get_part(parts);
    size_t at = 0;
    const auto take = [&](int64_t& v) {
        if (state.size() - at < sizeof v)
            return false;
        std::memcpy(&v, state.data() + at, sizeof v);
        at += sizeof v;
        return true;
    };
    int64_t pos = 0, count = 0;
    const size_t bytes = (size_t) regions_.recurrent_bytes;
    std::vector<RestorePoint> points;
    bool ok = take(pos) && take(count) && pos == (int64_t) live.size() && count >= 0 && count <= kMaxRestorePoints;
    for (int64_t i = 0; ok && i < count; ++i) {
        int64_t point = 0, shared = 0, used = 0;
        ok = take(point) && take(shared) && take(used) && state.size() - at >= bytes;
        if (!ok)
            break;
        points.push_back({point, shared != 0, (uint64_t) used, {state.begin() + (ptrdiff_t) at,
                                                                state.begin() + (ptrdiff_t) (at + bytes)}});
        at += bytes;
    }
    if (!ok || at != state.size()) {
        err = "the paused conversation's restore points are damaged";
        return false;
    }
    p.pos = pos;
    p.points = std::move(points);
    p.census = {};
    p.census.count(live);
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
            o.prompt_tokens = v == "auto" ? 0 : std::clamp(std::atoi(v.c_str()), kWindowTokens, 4096);
        else if (a == "--batch")
            o.batch = std::max(0, std::atoi(v.c_str()));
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

/// Gets how many tokens of a prompt to read at a time.  Each takes half a megabyte of working buffers.
int choose_prompt_tokens() {
    constexpr uint64_t kLargeGpu = 15ull << 30;
    return core::device_info(0).total_bytes >= kLargeGpu ? 2048 : 512;
}

/// Opens the GPU's page pool for the conversations and the experts of `model`'s ranking.
bool open_card_pool(const PagedNemoChonk& model, const Model& m, const PagedSettings& s, int64_t context,
                    PagedCard& card, std::string& err) {
    const uint64_t keep = s.get_vram_reserve_bytes();
    int64_t most = 0;
    const std::vector<ExpertKey> ranking = model.get_card_ranking(0, model.facts.n_layers, most);
    const std::vector<uint64_t> expert_bytes = model.get_all_expert_bytes();
    std::vector<uint64_t> experts = model.facts.expert_bytes;   // (those of the model's layers choose the page)
    std::erase(experts, 0);
    serve::CardPoolPlan plan = serve::plan_card_pool(card, s, model.get_layout(), context,
                                                     core::choose_expert_page_bytes(experts), expert_bytes, ranking,
                                                     most, keep, m.weights().get_gpu_bytes());
    plan.config.label_expert = serve::get_expert_labels(model.facts.n_layers);
    const core::OnDevice on(card.dev);
    if (!card.experts.open(serve::get_gpu_chunk_memory(card.dev, plan.config.chunk_bytes), plan.bytes,
                           model.get_layout(), plan.config, expert_bytes, model.facts.n_expert, most, ranking,
                           {false, keep}, err)) {
        err = serve::get_gpu_pool_error(card, plan, err);
        return false;
    }
    card.experts.set_ranking(ranking, most);
    serve::say_gpu_pool(kProgram, card, plan);
    return true;
}

int fail(const std::string& why, int status = 1) {
    std::fprintf(stderr, "error: %s: %s\n", kProgram.c_str(), why.c_str());
    return status;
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
    if (settings.step.lookahead < 0)
        settings.step.lookahead = has_drafter || settings.suffix_draft > 0 || settings.lookup_chain > 0 ? 3 : 0;
    if (const std::string why = serve::get_step_settings_problem(settings.step, kWindowTokens); !why.empty())
        return fail(why, 2);
    serve::set_paged_runtime_env(settings, false);
    core::apply_gpu_defaults();
    if (o.prompt_tokens == 0)
        o.prompt_tokens = choose_prompt_tokens();

    std::string err;
    serve::get_protocol().start_status("Reading the model's weights");
    Model model;
    if (!model.load(o.model, o.drafter, o.prompt_tokens, o.context, err))
        return fail(err);
    core::ExpertFiles files;
    core::RamExperts ram;
    CpuExperts cpu;
    if (!files.open(model.weights().get_file_paths(), model.weights().get_expert_files(), err))
        return fail(err);

    PagedCards cards;
    PagedNemoChonk paged(model, cpu, cards, o, settings.drafter);
    const std::vector<uint64_t> expert_bytes = paged.get_all_expert_bytes();
    kernels::init_routing_counts((int) paged.facts.n_layers, (int) paged.facts.n_expert, 1);
    PagedCard& card = serve::add_paged_card(cards, 0, 0, paged.facts.n_layers, kProgram,
                                            *std::max_element(expert_bytes.begin(), expert_bytes.end()));
    if (!open_card_pool(paged, model, settings, o.context, card, err) ||
        !serve::open_ram_pool(kProgram, settings, files, kRamHeadroom, kStagedExperts, paged.get_layout(), cards,
                              paged.facts.expert_bytes, paged.facts.n_expert, paged.get_ranking(),
                              {card.experts.pool().page_address(0)}, 0, ram, err) ||
        !cpu.start(model.weights(), ram, std::max(o.prompt_tokens, kWindowTokens), card.dev, err))
        return fail(err);
    model.set_cpu_experts(&cpu);
    return serve::serve_paged_model(paged, cards, ram, settings);
}

}  // namespace strata::nemochonk
