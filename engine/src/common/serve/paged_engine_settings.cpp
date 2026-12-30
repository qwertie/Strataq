// src/common/serve/paged_engine_settings.cpp - memory reporting, live settings, resizing, layer cuts, and drafter control.
#include "paged_engine_internal.hpp"

#include <climits>

namespace strata::serve::detail {

strata::serve::MemoryReport PagedEngine::describe_memory() const {
    const strata::core::PagePoolReport rr = ram_.pages().pool().report();
    strata::serve::MemoryReport report;
    report.experts_loaded = !filling_since_;
    report.experts_pending = filling_since_ ? ram_.pages().get_missing_count() : 0;
    report.pause_directory = std::filesystem::absolute(pause_prefix_).parent_path().string();
    for (const size_t at : listed_order_) {
        const PagedCard& card = cards_[at];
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
                         {"rows_capacity", facts_.max_rows},
                         {"lookahead", settings_.step.lookahead},
                         {"lookup-rows", settings_.step.lookup_rows},
                         {"tokens-min", settings_.tokens_min},
                         {"tokens-max", settings_.tokens_max},
                         {"ssd-pause-mib", settings_.ssd_pause_mib},
                         {"vram-reserve-mib", settings_.vram_reserve_mib},
                         {"ram-mib", settings_.ram_mib >= 0 ? settings_.ram_mib : get_ram_mib()},
                         {"ram_mib_actual", get_ram_mib()},
                         {"token_bytes", (int64_t) ((grown - fixed) / probe)},
                         {"conversation_bytes", (int64_t) fixed}});
    report.settings.emplace_back("gpu-mib", get_gpu_mib(true));
    report.settings.emplace_back("gpu_mib_actual", get_gpu_mib(false));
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
    report.conversations = list_conversations();
    return report;
}

std::string PagedEngine::get_gpu_mib(bool asked) const {
    std::string mib;
    for (const size_t at : listed_order_) {
        const PagedCard& card = cards_[at];
        const int64_t given = asked ? settings_.get_gpu_mib(card.index) : -1;
        mib += (mib.empty() ? "" : ",") + std::to_string(given >= 0 ? given : get_card_mib(card));
    }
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
    if (change.text("gpu-mib") != nullptr)
        s.gpu_mib = strata::core::get_in_card_order(s.gpu_mib, listed_order_);
    if (change.text("ram-mib") != nullptr)
        ram_bytes = round_to_chunks(ram_.pages().pool(), std::max((uint64_t) s.ram_mib << 20, ram_.ring_bytes()) -
                                                         ram_.ring_bytes()) + ram_.ring_bytes();
    if (change.text("gpu-mib") != nullptr)
        for (const PagedCard& card : cards_)
            // (a card given its size now, or the size asked for before, keeps its pool: a change of one card's lists
            // the others' as the report gives them; only a change that allows shared memory asks again)
            if (const int64_t mib = s.get_gpu_mib(card.index);
                mib != get_card_mib(card) && (mib != settings_.get_gpu_mib(card.index) || shared_ok))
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
    if (ram_bytes && *ram_bytes < get_smallest_ram())
        return "the resizable RAM pool needs at least " + gib(get_smallest_ram()) + ", not " + gib(*ram_bytes);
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
    // (a pool size is a setting: one larger than the memory has room for now gets that room, and stays asked for)
    if (const uint64_t largest = get_largest_ram(); ram_bytes && *ram_bytes > largest) {
        note("the RAM: ", "it has room for a pool of " + gib(largest) + ", not " + gib(*ram_bytes));
        ram_bytes = largest;
    }
    if (change.text("gpu-mib") != nullptr)
        settings_.gpu_mib = s.gpu_mib;
    if (change.text("ram-mib") != nullptr)
        settings_.ram_mib = s.ram_mib;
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
    // the reader holds every setting's value now: the change as given (expert-skip-hack keeps its -R, a pool's size
    // what was asked for), but the two values the engine may not take as given
    for (const std::string& variable : change.variable_names()) {
        const std::string name = strata::get_setting_name(variable);
        const std::string value = name == "lookup-chain" ? std::to_string(settings_.lookup_chain)   // (0 to 7)
                                  : name == "drafter"    ? (settings_.drafter_auto ? "auto"   // (switch_drafter)
                                                            : settings_.drafter ? "on" : "off")
                                                         : change.text(name.c_str());
        strata::settings().set(name.c_str(), value.c_str());
    }
    if (!shortfall.empty())
        say("warning: the settings changed less than asked: %s\n", shortfall.c_str());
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

strata::core::ExpertPlacement PagedEngine::spread_experts(const std::vector<strata::core::ExpertKey>& ranking,
                                                          bool lend) {
    using namespace strata::core;
    ExpertPlacement placed;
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
        placed = place_experts(pools, ranking, facts_.n_layers, facts_.n_expert, bytes,
                               [&](int, int holder) { return is_hop_wanted(cards_[(size_t) holder]); });
    }
    if (!holder_.empty())   // in place: the model's hop holders point into it
        for (int64_t l = 0; l < facts_.n_layers; ++l)
            holder_[(size_t) l] = placed.remote.empty() ? -1 : placed.remote[(size_t) l];
    return placed;
}

void PagedEngine::place_card_experts(bool lend) {
    using namespace strata::core;
    const int64_t n_layers = facts_.n_layers, n_expert = facts_.n_expert;
    const std::vector<ExpertKey>& first = facts_.split_ranking;
    const ExpertPlacement placed = spread_experts(first, lend);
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
        const strata::core::ExpertPlacement placed = spread_experts(*experts, true);
        for (PagedCard& card : cards_) {
            std::vector<ExpertKey> ranking;
            std::copy_if(experts->begin(), experts->end(), std::back_inserter(ranking), [&](const ExpertKey& k) {
                const int32_t at = placed.card.empty() ? -1
                                                       : placed.card[(size_t) (k.layer * facts_.n_expert + k.expert)];
                return at < 0 ? k.layer >= card.lb && k.layer < card.le : at == (int32_t) card.index;
            });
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
        ram_.pages().stop_wanting_if([&](ExpertKey k) { return is_ram_copy_spare(k); });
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

std::vector<int64_t> PagedEngine::get_saved_cut() const {
    std::vector<int64_t> cut;
    for (const PagedCard& card : cards_)
        if (card.lb > 0 && card.lb < card.le)
            cut.push_back(card.lb);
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
    step_.settings.lookup_rows = std::min(settings_.step.lookup_rows, facts_.max_rows);
    if (!facts_.plans_drafts)
        step_.settings.lookup_rows = std::min({step_.settings.lookup_rows, settings_.step.rows,
                                               settings_.step.lookahead + 1});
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


}  // namespace strata::serve::detail
