// src/common/serve/paged_engine.cpp - the paged engine: lifecycle, request loop, prompt/decode stepping, and telemetry.
#include "paged_engine_internal.hpp"

namespace strata::serve {


int serve_paged_model(PagedModel& model, PagedCards& cards, strata::core::RamExperts& ram,
                      const PagedSettings& settings) {
    detail::PagedEngine engine(model, cards, ram, settings);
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
    return std::min(hm.available > headroom ? hm.available - headroom : 0, detail::get_commit_room());
}


namespace detail {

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
        hooks.before_reuse = [this, &c = card](strata::core::ExpertKey) { (void) land_moves(c, true); };
        // an expert of another card's layers goes to the card's `lent`, not to the residency table its layer's card
        // reads; an evicted one leaves whichever holds it.  A drafter's expert (a layer from n_layers on) is its card's.
        hooks.moved = [this, &c = card](strata::core::ExpertKey key, int32_t slot) {
            const size_t i = (size_t) key.layer * (size_t) facts_.n_expert + (size_t) key.expert;
            const bool own = c.lent.empty() || key.layer >= facts_.n_layers ||
                             (slot >= 0 ? key.layer >= c.lb && key.layer < c.le : c.lent[i] < 0);
            (own ? model_.get_residency()[i] : c.lent[i]) = slot;
            residency_changed_ = true;   // (a model may keep a copy of `lent` too)
        };
        hooks.leaving = [this, &c = card](strata::core::ExpertKey key, const uint8_t* bytes) {
            if (ram_.use_if_held(key) || !is_copied_back(c))
                return;
            if (leaving_) {
                leaving_->push_back({key, bytes, c.dev, move_streams_[c.index]});
                return;
            }
            const Clock::time_point t0 = Clock::now();
            if (ram_.keep_copy(key, bytes, model_.get_usage())) {   // (keep_copy copies no drafter layer's expert)
                ++copied_back_;
                strata::core::count_gpu_traffic(c.dev, 0, facts_.expert_bytes[(size_t) key.layer]);
            }
            copy_back_ms_ += get_ms_since(t0);
        };
        hooks.is_elsewhere = [this, &c = card](strata::core::ExpertKey key) {
            return !holder_.empty() && std::any_of(cards_.begin(), cards_.end(), [&](const PagedCard& other) {
                return &other != &c && other.experts.pool().find_expert(key) != strata::core::no_page;
            });
        };
        card.experts.set_hooks(std::move(hooks));
    }
    std::vector<int> devices;
    for (const PagedCard& card : cards_)
        devices.push_back(card.dev);
    listed_order_ = strata::core::get_listed_order(
        devices, std::any_of(cards_.begin(), cards_.end(), [](const PagedCard& c) { return c.lb == c.le; }));
    move_streams_.assign(cards_.size(), nullptr);
    routed_held_.assign(cards_.size(), 0);
    ram_.set_before_reuse([this] { wait_ram_readers(); });
    ram_.set_gpu_check([this](strata::core::ExpertKey k) { return is_ram_copy_spare(k); });
    model_.while_guessing = [this] {
        const double before = pages_ms_;
        adapt_while_guessing();
        draft_ms_ -= pages_ms_ - before;   // (propose's time includes it)
    };
}

PagedEngine::~PagedEngine() {
    adapt_thread_.wait();   // (it uses all that follows)
    (void) wait_model_state();
    for (const PagedCard& card : cards_)
        if (void* const stream = move_streams_[card.index]) {
            const strata::core::OnDevice on(card.dev);
            (void) strata::core::gpu_stream_synchronize(stream);
            strata::core::gpu_stream_destroy(stream);
        }
    ram_.set_before_reuse(nullptr);
    ram_.set_gpu_check(nullptr);
    model_.while_guessing = nullptr;
    model_.set_expert_room(nullptr);
    protocol_.set_hooks({});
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
    // (a card may run no layers and only lend experts)
    if (std::count_if(cards_.begin(), cards_.end(), [](const PagedCard& c) { return c.le > c.lb; }) > 1) {
        // The server's stage-plan parser requires this spelling, including CUDA on HIP.
        std::string plan;
        for (const PagedCard& card : cards_)
            if (card.le > card.lb)
                plan += (plan.empty() ? "" : ", ") + std::to_string(card.lb) + "-" + std::to_string(card.le - 1) +
                        " (CUDA" + std::to_string(card.dev) + ")";
        std::fprintf(stderr, "strata serve: layer split: layers %s, one hand-off per window\n", plan.c_str());
    }
    if (!steer_drafter(-1))
        return 1;
    Json info = Json::object();
    model_.describe(info);
    info.add("spec", step_.settings.lookahead > 0 ?
                         std::min(step_.settings.rows, step_.settings.lookahead + 1) : 0)
        .add("slots", get_most_concurrent())
        .add("concurrent", settings_.step.concurrent)
        .add("vram_conversations", settings_.vram_conversations)
        .add("save_on_shutdown", settings_.save_on_shutdown)
        .add("tokens_max", settings_.tokens_max)
        .add("context_capacity", facts_.context);
    if (settings_.batch_groups != 1) {
        info.add("batch_groups", step_.settings.groups);
        if (step_.settings.groups == 1)
            say("--batch-groups %lld: one group (needs stage launch/poll support and a divisor of live concurrency)\n",
                (long long) settings_.batch_groups);
    }
    protocol_.set_doing("");
    publish_report();
    protocol_.set_hooks({[this](Json& status) { add_totals(status); },
                         [this](const Command& query) { return answer_from_published(query); }});
    protocol_.write_line("ready", Json::object().add("maxContext", settings_.conversation_context).add("info", info));
    protocol_.start_input();
    start_fill_experts_ = std::max<uint64_t>(count_fill_experts(), 1);
    say_fill_status();
    for (Command command;;) {
        const bool is_busy = !pending_.empty() || is_decoding() || filling_since_.has_value();
        if (!(is_busy ? protocol_.try_next(command) : protocol_.next(command))) {
            if (protocol_.is_ending() && pending_.empty() && !is_decoding())   // (the requests' steps end them)
                break;
            if (!run_step())
                return 1;
        } else if (!wait_model_state() || !run_command(command))
            return 1;
    }
    protocol_.set_doing(settings_.save_on_shutdown ? "Saving the conversations" : "");
    add_routed_since_seen();
    if (settings_.save_on_shutdown)
        save_conversations_for_restart();
    return 0;
}


bool PagedEngine::run_step() {
    return fatal_error_.empty() && admit_pending_request() &&
           (is_decoding() ? decode_step() : !filling_since_ || fill_experts(true));
}

bool PagedEngine::run_command(Command& command) {
    if (command.name == "generate")
        return serve_request(command);
    if (command.is_query()) {
        publish_report();
        protocol_.answer_queries();
    } else if (command.name == "set") {
        std::string shortfall;
        const std::string why = command.args.empty() ? "set names no setting"
                                                     : change_settings(command.args, shortfall);
        if (!why.empty()) {
            protocol_.refuse(command.id, why);
            return true;
        }
        publish_report(shortfall);
        protocol_.write_event(command.id, *answer_from_published({"memory"}));
        publish_report();   // (the shortfall belongs to this answer only)
    } else if (command.name == "record_experts" || command.name == "place_experts") {
        run_expert_command(command);
    } else
        protocol_.refuse(command.id, facts_.name + " has no command " + command.name);
    return true;
}

bool PagedEngine::serve_request(Command& command, bool admit) {
    strata::serve::Sampling smp = facts_.sampling;
    std::vector<int64_t> ids;
    std::string err;
    const std::string id = command.id;
    const std::string* const tokens = command.find("tokens");
    const std::string* const most = command.find("max_new");
    const int64_t max_new = most ? std::atoll(most->c_str()) : 0;
    if (max_new < 1 || !tokens || !parse_i64_list(tokens->c_str(), ids, err)) {
        protocol_.refuse(id, "generate takes max_new=<1 or more> and tokens=<id,id,...>" +
                                 (err.empty() ? "" : ": " + err));
        return true;
    }
    int64_t priority = 0;
    strata::serve::LogprobRequest logprobs;
    strata::serve::RestorePointRequest restore;
    std::vector<int64_t> forced;
    for (const auto& [key, value] : command.args)
        if (key == "priority")
            priority = std::atoll(value.c_str());
        else if (key == "force") {
            if (!parse_i64_list(value.c_str(), forced, err)) {
                protocol_.refuse(id, "malformed force= list: " + err);
                return true;
            }
        } else if (!strata::serve::read_logprob_key(key, value, logprobs) &&
                 !strata::serve::read_restore_point_key(key, value, restore))
            (void) strata::serve::read_sampling_key(key, value, smp);   // the other engines' keys are not this one's
    const int64_t n = (int64_t) ids.size();
    if (protocol_.should_stop(id)) {
        finish_request(id, {.prompt = n, .finish = "cancel"});
        return true;
    }
    if (n >= settings_.conversation_context) {
        protocol_.refuse(id, "the prompt (" + std::to_string(n) + " tokens) does not fit the per-conversation limit (" +
                                 std::to_string(settings_.conversation_context) + ")");
        return true;
    }
    if (n >= settings_.tokens_max) {
        protocol_.refuse(id, "the prompt (" + std::to_string(n) + " tokens) does not fit the shared GPU token " +
                                 "budget (" + std::to_string(settings_.tokens_max) + ")");
        return true;
    }
    const auto queue = [&] {
        pending_.push_back({std::move(command), priority, n});
        return true;
    };
    if (!admit || !can_admit_conversation(n, priority))
        return queue();
    size_t target = 0;
    while (target < at_.size() && get_held(target).decoding)
        ++target;
    if (target == at_.size() && at_.size() >= (size_t) get_most_concurrent()) {
        Held* victim = find_decoding_victim(nullptr, priority);
        if (!victim)
            return queue();
        target = (size_t) victim->position;
        end_preempted(target);
    }
    if (target == at_.size() && !create_conversation(err)) {
        print_error_or_exit(err);
        return false;
    }
    const auto refuse = [&] {   // (the engine stays up)
        exit_if_gpu_fatal(err);
        protocol_.refuse(id, err);
        return true;
    };
    protocol_.set_reading(id, 0, n, 0);
    ImageKeys images;
    if (!model_.prepare_images(command, ids, images, err))
        return refuse();
    const Clock::time_point t0 = Clock::now();
    const auto policy = find_draft_policy(ids, images);
    const int64_t resume = take_conversation(target, ids, images, priority, forced.empty());
    Held& h = get_held(target);
    h.request_id = id;
    const int session = h.session;
    h.used = ++requests_;
    h.dec = strata::spec::Decoding{};
    h.dec.priority = priority;
    h.dec.draft_limits = draft_limits_;
    for (const auto& [key, value] : command.args) {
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
    if (!h.has_pages() && !init_pages(h, err, priority))
        return refuse();
    if (resume == 0)
        (void) go_back(h, 0);
    h.policy = policy;
    protocol_.set_reading(id, resume, n, resume);
    h.images = std::move(images);
    model_.attach_images(h.parts);
    model_.start_request(session, {smp, command.args, restore.get_shared()});
    h.dec.forced.assign(forced.begin(), forced.end());
    model_.logprobs[(size_t) session].start(std::move(logprobs), n - 1, h.dec.forced);
    const char* finish = "length";
    int64_t read_to = resume;   // the prompt tokens the session holds
    if (!make_room(h, n - 1, err, priority))
        return refuse();
    const PromptLoan loan{*this};
    if (n - 1 > resume && !lend_prompt_buffers(n - 1 - resume, err))
        return refuse();
    if (n - 1 > resume) {
        bool fatal = false;
        int64_t tail = -1;
        const std::vector<strata::core::MarkAt> cuts =
            plan_restore_points(restore, ids, resume, !h.images.empty(), model_.keeps_checkpoints(h.parts), tail);
        const bool ok = read_prompt(h, ids, resume, n - 1, cuts, tail, t0, read_to, fatal, err);
        if (fatal)
            return false;
        if (!ok && err != kCancelled && err != kSettingsWait) {
            print_error_or_exit(err);
            return false;
        }
        if (!ok)
            finish = err == kSettingsWait ? "preempted" : "cancel";
    }
    h.live.assign(ids.begin(), ids.begin() + read_to);
    if (h.gpu_tokens.get_used() > (uint64_t) read_to)
        for (const auto& part : h.parts)
            part->truncate(read_to);
    h.gpu_tokens.shrink_to((uint64_t) read_to);
    const double prompt_ms = get_ms_since(t0);
    const Clock::time_point d0 = Clock::now();
    h.t0 = d0;
    if (read_to == n - 1 && std::string_view(finish) == "length") {
        h.dec.session = session;
        h.dec.next = (int32_t) ids[(size_t) (n - 1)];
        h.dec.pos = n - 1;
        h.dec.max_new = std::min<int64_t>(max_new, settings_.conversation_context - n);
        const bool greedy = smp.temperature <= 0.0f;
        // (a lookup guesses that the text repeats itself: a rule that favours guesses would make answers do so)
        const bool looks_up = greedy || (facts_.plans_drafts &&
            strata::kernels::keeps_distribution(settings_.draft_rule.value_or(facts_.draft_rule)));
        const int suffix_draft = looks_up ? (int) settings_.suffix_draft : 0;
        // (a chain follows guesses that a sampled request's drafter drew, which each model judges by their own lists)
        const int lookup_chain = greedy ? (int) settings_.lookup_chain : 0;
        // Auto may load the model drafter during this request; its proposal callback checks whether it is loaded.
        h.dec.draft_enabled = h.dec.draft_enabled && settings_.step.lookahead > 0 && (is_model_drafting() ||
            (settings_.drafter_auto && facts_.has_drafter) ||
            suffix_draft > 0 || lookup_chain > 0);
        if (h.dec.draft_enabled) {
            h.dec.planner = std::make_unique<strata::spec::WindowPlanner>(strata::spec::WindowPlanner::Options{
                suffix_draft, lookup_chain, (int) settings_.lookup_chain_min, facts_.context,
                strata::settings().is_on("spec-cost", facts_.plans_drafts), &facts_.numbers});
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
    if (h.decoding)
        protocol_.set_generating(id);
    else
        finish_request(h, finish);
    return true;
}

bool PagedEngine::admit_pending_request() {
    if (pending_.empty())
        return true;
    auto request = std::find_if(pending_.begin(), pending_.end(), [&](const PendingRequest& pending) {
        return protocol_.should_stop(pending.command.id);
    });
    if (request == pending_.end())
        request = std::max_element(pending_.begin(), pending_.end(), [](const auto& a, const auto& b) {
            return a.priority < b.priority;
        });
    const bool invalid = request->prompt_tokens >= settings_.conversation_context ||
                         request->prompt_tokens >= settings_.tokens_max;
    if (!protocol_.should_stop(request->command.id) && !invalid &&
        !can_admit_conversation(request->prompt_tokens, request->priority))
        return true;
    if (!wait_model_state())
        return false;
    Command command = std::move(request->command);
    pending_.erase(request);
    return serve_request(command, true);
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
    h.decoding = false;
    finish_request(h.request_id, {h.dec.produced, h.prompt_tokens, h.resumed, h.prompt_ms, get_ms_since(h.t0), finish,
                                  h.dec.guessed, h.dec.guessed_right});
    model_.end_request();
}

void PagedEngine::finish_request(const std::string& id, const RequestDone& done) {
    protocol_.finish(id, Json::object().add("produced", done.produced).add("promptTokens", done.prompt)
        .add("promptMs", done.prompt_ms).add("decodeMs", done.decode_ms).add("finish", done.finish)
        .add("reused", done.resumed).add("draftsAccepted", done.guessed_right).add("draftsOffered", done.guessed));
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
        if (asked.tail > 0 && (!past || facts_.points_while_reading > 0 || tail_cost_.keep_tail(facts_.name.c_str())))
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
    int64_t run_start = from, run_tokens = 0;   // the model's current read
    int64_t counted_to = from;                  // the position the totals and the status line have (an estimate)
    Clock::time_point counted_at = Clock::now();
    PagedModel::PromptControl control;
    control.on_progress = [&](int64_t pos) {
        const Clock::time_point now = Clock::now();
        totals_.prompt_us += std::chrono::duration_cast<std::chrono::microseconds>(now - counted_at).count();
        totals_.prompt_tokens += std::max<int64_t>(pos - counted_to, 0);
        counted_at = now;
        counted_to = std::max(counted_to, pos);
        protocol_.set_reading(h.request_id, counted_to, (int64_t) ids.size(), from);
        strata::core::progress_beat();
    };
    control.on_chunk = [&](int64_t pos0, int64_t T, std::string& e) -> bool {
        read_to = pos0 + T;
        h.live.insert(h.live.end(), ids.begin() + h.live.size(), ids.begin() + read_to);
        h.last_tokens_at = (uint64_t) std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
        control.on_progress(read_to);
        publish_report_if_old();
        if (protocol_.should_stop(h.request_id))
            e = kCancelled;
        else if (protocol_.is_waiting("set"))
            e = kSettingsWait;
        else
            return true;
        return false;
    };
    bool gives_way = false;   // the model's read was given up for a settings change
    control.should_stop = [&] {
        // (past its half, a read is finished first: that takes less time than reading it again)
        gives_way = gives_way || (facts_.keeps_read_start && counted_to - run_start < run_tokens / 2 &&
                                  protocol_.is_waiting("set"));
        return gives_way || protocol_.should_stop(h.request_id);
    };
    publish_report_if_old();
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
    const std::function<bool()> should_yield = [&] {
        return protocol_.is_waiting("set") || (get_ms_since(turn) >= (double) settings_.prompt_turn_ms &&
                                               is_decoding() && can_decode_while_reading());
    };
    double read_ms[2] = {0, 0};   // the model's reads before `tail` and from it
    bool measure_tail = has_read_prompt_ && tail > from && tail < to && facts_.points_while_reading == 0;
    for (int64_t q = from, n = 0, took = 0; ok && q < to; q += took) {
        n = std::min(piece - (q - grid) % piece, to - q);
        control.points.clear();
        size_t cut = next_cut;
        const auto is_inside = [&](int64_t end) { return cut < cuts.size() && cuts[cut].pos < end; };
        for (; is_inside(q + n) && (int) control.points.size() < facts_.points_while_reading; ++cut)
            control.points.push_back(cuts[cut]);
        if (is_inside(q + n))
            n = cuts[cut].pos - q;
        control.should_yield = settings_.decode_share_percent > 0 && is_decoding()
                                   ? should_yield : [&] { return protocol_.is_waiting("set"); };
        run_start = q;
        run_tokens = n;
        ok = model_.wait_state(err) && (!publishes_each_step() || publish_residency(err));
        if (ok && filling_since_ && q + n < to) {
            // Expert refills can change the prompt's cache between the two measured runs.
            measure_tail = false;
            const char* stop = nullptr;
            fatal = !finish_fill([&] {
                stop = protocol_.should_stop(h.request_id) ? kCancelled
                       : protocol_.is_waiting("set")       ? kSettingsWait : nullptr;
                return stop != nullptr;
            });
            if (stop)
                err = stop;
            ok = !fatal && !stop;
        }
        const Clock::time_point r0 = Clock::now();
        ok = ok && model_.read_prompt(h.parts, ids, q, n, is_model_drafting(), control, took, err);
        if (!ok && took < 0)
            read_to = go_back(h, read_to);
        if (!ok && gives_way && err == kCancelled && !protocol_.should_stop(h.request_id))
            err = kSettingsWait;
        if (ok && took < n && protocol_.is_waiting("set")) {
            err = kSettingsWait;
            ok = false;
        }
        measure_tail = measure_tail && took == n;   // (a yield splits the measured runs)
        if (ok && measure_tail)
            ok = model_.wait_state(err);
        read_ms[q >= tail] += get_ms_since(r0);
        while (ok && next_cut < cuts.size() && cuts[next_cut].pos < q + took)   // (the model kept these)
            ++next_cut;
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
        turn = counted_at = Clock::now();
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
            say("error: the GPU conversation budget has no room for a decode step\n");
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
    adapt_thread_.wait();   // (a step may end without running any rows)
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
            ++holder->experts.traffic().hits, ++routed_held_[holder->index];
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
        strata::spec::Decoding& d = h->dec;
        written += (int64_t) d.emitted.size();
        if (d.planner)
            h->policy = d.planner->policy;
        h->live.insert(h->live.end(), d.fed.begin(), d.fed.end());
        h->gpu_tokens.shrink_to(h->live.size());
        if (!d.fed.empty() || !d.emitted.empty())
            h->last_tokens_at = (uint64_t) std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
        if (!d.emitted.empty())
            send_tokens(*h);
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
            std::string held;
            for (const PagedCard& card : cards_)
                held += (held.empty() ? "" : ", ") + card.id + " held " + std::to_string(routed_held_[card.index]);
            say("%lld decode steps of %lld rows in all routed to %lld experts (each counted once a step); %s\n",
                (long long) routed_steps_, (long long) routed_rows_, (long long) routed_experts_, held.c_str());
            routed_steps_ = routed_rows_ = routed_experts_ = 0;
            routed_held_.assign(cards_.size(), 0);
        }
        if (swapped_ > 0 || copy_back_ms_ > 0) {
            say("%lld experts moved into the GPU's pool (%.0f ms in all); %lld it evicted copied back to RAM (%.1f "
                "ms, all evictions)\n", (long long) swapped_, adapt_ms_, (long long) copied_back_, copy_back_ms_);
            swapped_ = copied_back_ = 0;
            adapt_ms_ = copy_back_ms_ = 0;
        }
        if (lent_checks_ > 0)
            say("experts in two GPUs' pools at once: %lld at most, %.2f on average over %lld publications so far\n",
                (long long) most_held_twice_, (double) held_twice_ / (double) lent_checks_, (long long) lent_checks_);
        model_.report_hops();
        if (std::strcmp(d.finish, "nonfinite") == 0) {   // #879: its state may carry the poison: start over next time
            say("error: non-finite logits (#879) at position %lld: the conversation's next request reads its prompt from "
                "token 0\n", (long long) d.pos);
            h->forget();
        }
        finish_request(*h, d.finish);
    }
    strata::core::progress_beat();
    if (!steer_drafter(written))
        return false;
    adapt_due_ = can_adapt_later();
    const bool ok = time_step_if(settings_.step_profile, pages_ms_,
        [&] {
            return (adapt_due_ || adapt_experts(false)) && (!filling_since_ || fill_experts(false)) && admit_claims();
        });
    if (settings_.step_profile)
        say("step-profile rows=%d draft=%.3f verify=%.3f commit=%.3f pages=%.3f total=%.3f ms\n",
            step_rows_, draft_ms_, verify_ms_, commit_ms_, pages_ms_, get_ms_since(started));
    return ok;
}


void PagedEngine::poll_cancellations() {
    for (const auto& h : held_)
        if (h->decoding)
            h->dec.stop |= protocol_.should_stop(h->request_id);
}

bool PagedEngine::is_decoding() const {
    return std::any_of(held_.begin(), held_.end(), [](const std::unique_ptr<Held>& h) { return h->decoding; });
}

std::vector<HeldConversation> PagedEngine::list_conversations() const {
    std::vector<HeldConversation> list;
    for (size_t i = 0; i < at_.size(); ++i) {
        const Held& h = get_held(i);
        if (h.live.empty() && !h.decoding && &h != reading_)
            continue;
        list.push_back({.id = h.get_id(),
                        .state = &h == reading_ ? "reading" : h.decoding ? "decoding"
                                 : h.live.empty() ? "empty" : "holding",
                        .count = h.live.size(), .capacity = (uint64_t) settings_.conversation_context,
                        .bytes = h.get_bytes(), .last_tokens_at = h.last_tokens_at});
    }
    for (const Paused& p : paused_)
        list.push_back({.id = p.get_id(), .place = p.file.empty() ? "ram" : "disk", .state = "parked",
                        .count = p.head.live.size(), .capacity = p.head.live.size(), .bytes = p.bytes,
                        .last_tokens_at = p.head.last_tokens_at});
    return list;
}

std::vector<std::pair<std::string, const std::vector<int32_t>*>> PagedEngine::get_held_tokens() const {
    std::vector<std::pair<std::string, const std::vector<int32_t>*>> held;
    for (size_t i = 0; i < at_.size(); ++i)
        held.emplace_back(get_held(i).get_id(), &get_held(i).live);
    for (const Paused& p : paused_)
        held.emplace_back(p.get_id(), &p.head.live);
    return held;
}

void PagedEngine::send_tokens(Held& h) {
    const strata::spec::Decoding& d = h.dec;
    Json event = Json::object().add("tokens", Json::make_array(d.emitted));
    if (RowLogprobs& noted = model_.logprobs[(size_t) h.session]; noted.are_wanted()) {
        Json rows = Json::array(), hashes = Json::array();
        const int64_t first = d.pos - (int64_t) d.emitted.size();   // (the first token follows the row there)
        for (size_t i = 0; i < d.emitted.size(); ++i) {
            const TokenLogprobs one = noted.take(first + (int64_t) i);
            rows.add(one.row);
            hashes.add(one.hash);
        }
        event.add("logprobs", rows);
        if (!d.forced.empty())
            event.add("hashes", hashes);
    }
    protocol_.write_event(h.request_id, event);
}

void PagedEngine::publish_report(const std::string& shortfall) {
    MemoryReport report = describe_memory();
    report.shortfall = shortfall;
    std::map<std::string, std::vector<int32_t>> tokens;
    for (const auto& [id, held] : get_held_tokens())
        tokens[id] = *held;
    const std::string text = format_memory_report(std::move(report)).text();
    const std::lock_guard lock(published_mutex_);
    published_ = {text, std::move(tokens), Clock::now()};
}

void PagedEngine::publish_report_if_old() {
    if (get_ms_since(published_.at) >= 500)   // (only this thread writes it)
        publish_report();
}

std::optional<Json> PagedEngine::answer_from_published(const Command& query) const {
    const std::lock_guard lock(published_mutex_);
    Json answer = Json::object().add("ageMs", (int64_t) get_ms_since(published_.at));
    if (query.name == "memory")
        return answer.add("done", Json::raw(published_.report));
    Json contexts = Json::object();
    const std::string* const ids = query.find("conversations");
    std::istringstream list(ids ? *ids : "");
    for (std::string id; std::getline(list, id, ',');)
        if (const auto found = published_.tokens.find(id); found != published_.tokens.end())
            contexts.add(id, Json::make_array(found->second));
        else
            contexts.add(id, nullptr);
    return answer.add("done", contexts);
}

void PagedEngine::add_totals(Json& status) const {
    Json gpus = Json::array();
    for (size_t k = 0; k < cards_.size(); ++k) {
        if (std::any_of(cards_.begin(), cards_.begin() + k,
                        [&](const PagedCard& c) { return c.dev == cards_[k].dev; }))
            continue;
        const strata::core::GpuTraffic t = strata::core::get_gpu_traffic(cards_[k].dev);
        gpus.add(Json::object().add("id", cards_[k].id).add("to_gpu", t.to_gpu).add("from_gpu", t.from_gpu)
            .add("experts", t.experts));
    }
    const LiveTotals& t = totals_;
    const strata::kernels::RoutingCounts r = strata::kernels::get_routing_counts();
    status.add("gpus", gpus)
        .add("decode", Json::object().add("steps", t.steps.load()).add("rows", t.rows.load())
            .add("conversations", t.conversations.load()).add("routings", r.routings).add("experts", r.experts)
            .add("cpu_experts", t.cpu_experts.load()).add("guesses", t.guesses.load()).add("kept", t.kept.load())
            .add("guess_room", t.guess_room.load()))
        .add("prefill", Json::object().add("tokens", t.prompt_tokens.load())
            .add("ms", (double) t.prompt_us.load() / 1000.0));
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
        if (!finish_adapting(err))
            return false;
        count_step_rows(rows);
        std::vector<const std::vector<int32_t>*> histories;
        histories.reserve(rows.size());
        for (const auto& row : rows)
            histories.push_back(&held_[(size_t) row.session]->live);
        model_.set_step_histories(histories);
        return time_step_if(settings_.step_profile, verify_ms_, [&] { return model_.run_rows(rows, picks, err); });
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
                return model_.launch_group(stage, group, err);
            };
            stages.poll = [this](int stage, int group, strata::spec::StepGroup& g, std::string& err) {
                return model_.poll_group(stage, group, g.picks, err);
            };
            stages.finish = [this](int group, strata::spec::StepGroup& g, std::string& err) {
                return model_.finish_group(group, g.picks, err);
            };
            for (const auto& g : groups)
                count_step_rows(g.rows);
            // No admission, page trade, restore or settings command runs until this wave has drained.
            int peak = 0;
            stages.peak_in_flight = &peak;
            const bool ok = time_step_if(settings_.step_profile, verify_ms_,
                [&] { return strata::spec::run_stage_groups(std::move(stages), groups, err); });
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
    uint64_t latest = 0;
    for (const Candidate& c : candidates)   // unless one below has read this text: what steps cost is the same
        if (c.policy && c.used >= latest) {
            policy = c.policy;
            latest = c.used;
        }
    if (policy)
        policy->change_text();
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


bool PagedEngine::wait_model_state() {
    std::string err;
    if (model_.wait_state(err) && fatal_error_.empty())
        return true;
    if (!fatal_error_.empty())
        err = fatal_error_;
    print_error_or_exit(err);
    return false;
}

}  // namespace detail
}  // namespace strata::serve
