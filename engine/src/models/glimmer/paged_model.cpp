// src/models/glimmer/paged_model.cpp - see include/strata/models/glimmer/paged_model.hpp.
#include "strata/models/glimmer/paged_model.hpp"

#include "strata/base/gpu/on_device.hpp"
#include "strata/base/gpu/runtime.hpp"
#include "strata/base/platform/os.hpp"
#include "strata/base/settings.hpp"
#include "strata/common/serve/paged_engine.hpp"
#include "strata/common/settings_list.hpp"
#include "strata/common/state/conversation_block_tables.hpp"
#include "strata/core/gpu_defaults.hpp"
#include "strata/models/common/one_gpu_model.hpp"
#include "strata/models/glimmer/kernels/layer.hpp"
#include "strata/models/glimmer/model.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>

namespace strata::glimmer {
namespace {

using core::StateLayout;
using serve::PagedCard;
using serve::PagedCards;
using serve::PagedParts;
using serve::PagedSettings;

const std::string kProgram = "strata-glimmer";
constexpr uint64_t kPageBytes = 256 << 10;      ///< of the pools: 256 tokens of a layer
constexpr uint64_t kRamHeadroom = 8ull << 30;   ///< the RAM that the RAM's pool leaves free at its largest
constexpr int64_t kRewindStep = 64;             ///< tokens between the positions a conversation offers to go back to

struct ProgramOptions {
    std::string model;
    int64_t context = 32768;       ///< --max-context
    int prompt_tokens = 512;       ///< --prefill-chunk: the tokens of a prompt that the GPU reads at a time
    std::vector<int64_t> end_tokens{200001, 200008};   ///< --eos-ids; default: the end of the text and of a turn
    int batch = 0;                 ///< --batch
};

/// Gets what a conversation keeps: a row a token in each layer.  (A windowed layer needs only the last ones, but keeps
/// all, so that a conversation can go back to any token.)
StateLayout describe_conversation(const Geometry& g) {
    StateLayout layout;
    for (int64_t l = 0; l < g.n_layers(); ++l)
        layout.add(core::RegionKind::per_token, kCellBytes, 1, 1, "Keys and values");
    return layout;
}

/// A conversation's cells in the GPU's pool.
struct Part final : serve::PagedPart {
    const StateLayout& layout;
    const int device;
    const int64_t context;
    core::ConversationBlockTables tables;
    std::vector<models::KvRows> kv;   ///< per layer: where the kernels find them
    int64_t pos = 0;                  ///< the tokens whose cells it holds

    Part(const StateLayout& l, int dev, int64_t max_tokens) : layout(l), device(dev), context(max_tokens) {}

    bool is_ready() const override { return tables.is_ready(); }
    bool init(core::PagePool& pool, core::ConversationId id, std::string& err) override {
        std::vector<core::ConversationBlockTables::TableSize> sizes(layout.regions.size());
        for (size_t r = 0; r < sizes.size(); ++r)
            sizes[r].entries = context / get_rows_per_block(pool, r) + 2;
        if (!tables.attach(pool, id, device, sizes, 0, err))
            return false;
        pool.set_conversation_label(id, "Conversation " + std::to_string(id));
        return find_cells(tables.grow(0, err));
    }
    bool reserve(int64_t tokens, std::string& err) override { return find_cells(tables.grow(tokens, err)); }
    bool can_reserve_without_growth(int64_t tokens) const override { return tables.has_blocks_for(tokens); }
    void truncate(int64_t tokens) override {
        pos = std::min(pos, tokens);
        tables.truncate(tokens);
    }
    void release() override {
        pos = 0;
        tables.release();
    }
    bool refresh(std::string& err) override { return find_cells(tables.refresh(err)); }
    void clear_state() override { pos = 0; }
    void set_layers(int64_t, int64_t) override {}
    uint64_t bytes() const override { return tables.bytes(); }
    core::ConversationId id() const override { return tables.id(); }
    int64_t get_pool_tokens(int64_t tokens) const override { return tokens; }

private:
    int64_t get_rows_per_block(const core::PagePool& pool, size_t region) const {
        return (int64_t) (pool.block_bytes(region) / layout.regions[region].unit_bytes);
    }
    /// Notes where the cells are after `ok`, a change of the blocks.
    bool find_cells(bool ok) {
        if (!ok)
            return false;
        kv.resize(layout.regions.size());
        for (size_t l = 0; l < kv.size(); ++l) {
            kv[l].blocks = (uint8_t* const*) tables.table(l);
            kv[l].host_blocks = tables.blocks(l).data();
            kv[l].per_block = (uint32_t) get_rows_per_block(tables.pool(), l);
            kv[l].bytes = kCellBytes;
        }
        return true;
    }
};
Part& get_part(const PagedParts& parts) { return static_cast<Part&>(*parts[0]); }

/// The model for the paged engine, on one GPU that holds all of its weights.  It has no experts, so the pools hold
/// conversations only.
class PagedGlimmer final : public models::OneGpuModel {
public:
    PagedGlimmer(Model& model, const ProgramOptions& o)
        : OneGpuModel(model.geometry().n_vocab, kStepTokens), m_(model), o_(o),
          layout_(describe_conversation(model.geometry())) {
        const Geometry& g = m_.geometry();
        facts.name = kProgram;
        facts.n_layers = g.n_layers();
        facts.context = o.context;
        facts.max_rows = kStepTokens;
        facts.end_tokens = o.end_tokens;
        facts.kv_quantization = "fp16";
        facts.draft_rule = {kernels::DraftRule::Exact};
        facts.expert_bytes.assign((size_t) g.n_layers(), 0);
        facts.row_bytes = (uint64_t) g.n_embd * sizeof(float);
    }

    const StateLayout& get_layout() const { return layout_; }

    // ---- per card

    PagedParts make_parts(PagedCard& card, size_t, size_t count, std::string&) override {
        PagedParts parts;
        for (size_t i = 0; i < count; ++i) {
            parts.push_back(std::make_unique<Part>(layout_, card.dev, facts.context));
            sessions_.push_back(static_cast<Part*>(parts.back().get()));
        }
        return parts;
    }
    bool get_card_layout(const PagedCard&, int64_t, int64_t, StateLayout& layout, std::string&) const override {
        layout = layout_;
        return true;
    }
    std::vector<core::ExpertKey> get_card_ranking(int64_t, int64_t, int64_t& max_experts) const override {
        max_experts = 0;
        return {};
    }
    std::vector<int32_t>& get_residency() override { return residency_; }
    bool publish_residency(const PagedCard&, const std::vector<const uint8_t*>&, std::string&) override { return true; }
    std::vector<float>& get_usage() override { return usage_; }
    int64_t get_cpu_experts() const override { return 0; }
    core::LayerSizes get_layer_sizes(uint64_t) const override {
        core::LayerSizes sizes;
        const size_t layers = (size_t) facts.n_layers;
        sizes.dense.assign(layers, m_.weights().get_gpu_bytes() / layers);
        sizes.expert.assign(layers, 0);
        sizes.fixed_state.assign(layers, 0);
        sizes.token_bytes.assign(layers, kCellBytes);
        return sizes;
    }

    // ---- per conversation

    bool save_state(const PagedParts&, std::vector<uint8_t>& state, std::string&) const override {
        state.clear();   // (all of it is in the pages)
        return true;
    }
    bool restore_state(const std::vector<uint8_t>&, const PagedParts& parts, const std::vector<int32_t>&, int64_t kept,
                       std::string&) const override {
        get_part(parts).pos = kept;
        return true;
    }
    bool get_session_identity(core::SessionFileIdentity& id, std::string& err) const override {
        std::vector<core::SessionModelFile> files;
        for (const std::string& path : m_.weights().get_file_paths())
            files.push_back({"weights " + std::to_string(files.size()), path});
        core::SessionIdentityBuilder config(0x474c494d4d455231ull);   // "GLIMMER1"
        config.i64("context", facts.context);
        id.config = config.digest();
        return core::session_model_fingerprint(files, id.model, err);
    }
    bool keep_restore_point(const PagedParts&, const std::vector<int64_t>&, int64_t, bool, std::string&) override {
        return true;   // (it can go back to any token)
    }
    std::vector<int64_t> get_rewind_points(const PagedParts& parts) const override {
        std::vector<int64_t> at;
        for (int64_t pos = kRewindStep; pos < get_part(parts).pos; pos += kRewindStep)
            at.push_back(pos);
        return at;
    }
    bool rewind(const PagedParts& parts, int64_t tokens, std::string&) override {
        get_part(parts).pos = tokens;
        return true;
    }
    void forget_drafts(int) override {}

    // ---- the prompt and the step

    int64_t get_prompt_chunk(int64_t, bool) const override { return o_.prompt_tokens; }
    bool read_prompt(const PagedParts& parts, const std::vector<int64_t>& ids, int64_t from, int64_t n, bool,
                     const PromptControl& control, int64_t& took, std::string& err) override;
    bool run_rows(const std::vector<spec::StepRow>& rows, std::vector<int32_t>& picks, std::string& err) override;
    bool keep_rows(const std::vector<spec::StepRow>& rows, const std::vector<int>& kept, bool, std::string&) override {
        size_t window = 0;
        spec::for_each_window(rows, [&](size_t first, size_t) {   // (a later run writes over the rows not kept)
            sessions_[(size_t) rows[first].session]->pos = rows[first].pos + kept[window++];
        });
        return true;
    }
    int propose(serve::PagedPart&, int, int32_t, int64_t, int, int32_t*, std::string&, spec::DraftContext*) override {
        return 0;
    }
    bool switch_drafter(bool, std::string& err) override {
        err = "this engine has no drafter yet";
        return false;
    }
    void describe(Json& info) const override { info.add("engine", STRATA_VERSION).add("kv", facts.kv_quantization); }

private:
    Model& m_;
    const ProgramOptions o_;
    const StateLayout layout_;
    std::vector<Part*> sessions_;
    std::vector<int32_t> residency_;   ///< empty, as usage_: no experts
    std::vector<float> usage_;
};

bool PagedGlimmer::read_prompt(const PagedParts& parts, const std::vector<int64_t>& ids, int64_t from, int64_t n, bool,
                               const PromptControl& control, int64_t& took, std::string& err) {
    Part& p = get_part(parts);
    took = 0;
    while (took < n) {
        if (control.should_stop && control.should_stop()) {
            err = "cancelled";   // (between chunks: the state is where on_chunk last said)
            return false;
        }
        const int64_t at = from + took, now = std::min<int64_t>(n - took, o_.prompt_tokens);
        const std::vector<int32_t> tokens(ids.begin() + at, ids.begin() + at + now);
        m_.run({{&p.kv, at, (int) now}}, tokens.data());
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
    return true;
}

/// Runs the rows of all conversations through the model together: a pass reads every weight, so another conversation
/// in it costs little.
bool PagedGlimmer::run_rows(const std::vector<spec::StepRow>& rows, std::vector<int32_t>& picks, std::string& err) {
    picks.assign(rows.size(), -1);
    if (rows.empty())
        return true;
    if ((int) rows.size() > kStepTokens) {
        err = "a step of " + std::to_string(rows.size()) + " rows, of at most " + std::to_string(kStepTokens);
        return false;
    }
    std::vector<Window> windows;
    std::vector<int32_t> tokens;
    spec::for_each_window(rows, [&](size_t first, size_t end) {
        windows.push_back({&sessions_[(size_t) rows[first].session]->kv, rows[first].pos, (int) (end - first)});
        for (size_t r = first; r < end; ++r)
            tokens.push_back(rows[r].token);
    });
    m_.run(windows, tokens.data());
    return pick_tokens(rows, m_.compute_logits(0, (int) rows.size()), picks, m_.stream(), err);
}

/// Reads the program's own options from `argv`, which holds no others.  -1: go on, else the exit status.
int read_options(int argc, char** argv, ProgramOptions& o) {
    const auto refuse = [](const std::string& why) {
        std::fprintf(stderr, "error: %s: %s\n", kProgram.c_str(), why.c_str());
        return 2;
    };
    for (int i = 1; i < argc; ++i) {
        const std::string a = get_primary_option(argv[i]);
        if (a == "--serve")
            continue;
        if (i + 1 >= argc)
            return refuse("unknown option " + a + ", or one without its value");
        const std::string v = argv[++i];
        std::string err;
        if (a == "--model")
            o.model = v;
        else if (a == "--max-context")
            o.context = std::atoll(v.c_str());
        else if (a == "--prefill-chunk")
            o.prompt_tokens = std::clamp(std::atoi(v.c_str()), kStepTokens, 4096);
        else if (a == "--batch")
            o.batch = std::max(0, std::atoi(v.c_str()));
        else if (a != "--eos-ids")
            return refuse("unknown option " + a);
        else if (!serve::parse_i64_list(v.c_str(), o.end_tokens, err))
            return refuse("--eos-ids: " + err);
    }
    return !o.model.empty() && o.context > 0 ? -1 : refuse("--model FILE.gguf is needed, and a --max-context above 0");
}

/// Opens the GPU's page pool for the conversations of `model`.
bool open_card_pool(const PagedGlimmer& model, const Model& m, const PagedSettings& s, PagedCard& card,
                    std::string& err) {
    const uint64_t keep = s.get_vram_reserve_bytes();
    const std::vector<uint64_t>& no_experts = model.facts.expert_bytes;
    serve::CardPoolPlan plan = serve::plan_card_pool(card, s, model.get_layout(), model.facts.context, kPageBytes,
                                                     no_experts, {}, 0, keep, m.weights().get_gpu_bytes());
    const core::OnDevice on(card.dev);
    if (!card.experts.open(serve::get_gpu_chunk_memory(card.dev, plan.config.chunk_bytes), plan.bytes,
                           model.get_layout(), plan.config, no_experts, 0, 0, {}, {false, keep}, err)) {
        err = serve::get_gpu_pool_error(card, plan, err);
        return false;
    }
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
    settings.drafter = settings.drafter_auto = false;
    if (settings.step.concurrent < 0)
        settings.step.concurrent = serve::get_default_concurrent(o.batch, settings.step.rows);
    if (settings.step.lookahead < 0)
        settings.step.lookahead = settings.suffix_draft > 0 || settings.lookup_chain > 0 ? 3 : 0;
    if (const std::string why = serve::get_step_settings_problem(settings.step, kStepTokens); !why.empty())
        return fail(why, 2);
    serve::set_paged_runtime_env(settings, false);
    core::apply_gpu_defaults();

    std::string err;
    serve::get_protocol().start_status("Reading the model's weights");
    Model model;
    if (!model.load(o.model, o.prompt_tokens, err))
        return fail(err);
    PagedGlimmer paged(model, o);
    // the RAM's pool holds paused conversations only: by default as much as one of --max-context tokens
    if (settings.ram_mib < 0)
        settings.ram_mib = (int64_t) (std::min(serve::get_ram_room(kRamHeadroom),
                                               serve::get_conversation_bytes(paged.get_layout(), o.context, kPageBytes))
                                      >> 20);
    PagedCards cards;
    core::ExpertFiles files;
    core::RamExperts ram;
    PagedCard& card = serve::add_paged_card(cards, 0, 0, paged.facts.n_layers, kProgram, kPageBytes);
    if (!open_card_pool(paged, model, settings, card, err) ||
        !files.open(model.weights().get_file_paths(), {}, err) ||
        !serve::open_ram_pool(kProgram, settings, files, kRamHeadroom, 1, paged.get_layout(), cards,
                              paged.facts.expert_bytes, 0, {}, {card.experts.pool().page_address(0)}, 0, ram, err))
        return fail(err);
    return serve::serve_paged_model(paged, cards, ram, settings);
}

}  // namespace strata::glimmer
