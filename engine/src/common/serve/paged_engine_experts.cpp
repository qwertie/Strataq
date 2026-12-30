// src/common/serve/paged_engine_experts.cpp - adaptive expert placement, background fill, and residency updates.
#include "paged_engine_internal.hpp"

namespace strata::serve::detail {

void PagedEngine::run_expert_command(const Command& command) {
    using strata::core::ExpertKey;
    if (command.name == "record_experts") {
        const bool on = command.args.size() == 1 && command.args[0].first == "on";
        strata::kernels::record_routed_experts(on);
        if (on) {
            record_cpu_from_ = model_.get_cpu_experts();
            protocol_.finish(command.id, Json::object());
            return;
        }
        Json held = Json::array(), missing = Json::array();   // the routed experts the GPUs hold, and the others
        for (int32_t l = 0; l < (int32_t) facts_.n_layers; ++l)
            for (int32_t e = 0; e < (int32_t) facts_.n_expert; ++e)
                if (strata::kernels::was_routed(l, e))
                    (is_on_gpus({l, e}) ? held : missing).add(std::to_string(l) + ":" + std::to_string(e));
        protocol_.finish(command.id, Json::object().add("gpu", held).add("cpu", missing)
            .add("cpuComputed", model_.get_cpu_experts() - record_cpu_from_));
        return;
    }
    std::optional<std::vector<ExpertKey>> on_gpus, in_ram;   // each sorted
    for (const auto& [name, list] : command.args)
        if ((name != "gpu" && name != "ram") || !read_expert_list(list, (name == "gpu" ? on_gpus : in_ram).emplace())) {
            protocol_.refuse(command.id, "place_experts takes [gpu=<list>] [ram=<list>] of layer:expert|layer:* with "
                                         "layers below " + std::to_string(facts_.n_layers) + " and experts below " +
                                         std::to_string(facts_.n_expert));
            return;
        }
    if (std::string err; !pin_experts(on_gpus ? &*on_gpus : nullptr, in_ram ? &*in_ram : nullptr, err)) {
        exit_if_gpu_fatal(err);
        protocol_.refuse(command.id, "placing experts: " + err);
        return;
    }
    const auto count = [](const std::optional<std::vector<ExpertKey>>& list, auto&& holds) {
        return list ? (size_t) std::count_if(list->begin(), list->end(), holds) : 0;
    };
    protocol_.finish(command.id, Json::object()
        .add("gpu", count(on_gpus, [&](ExpertKey k) { return is_on_gpus(k); }))
        .add("gpuListed", on_gpus ? on_gpus->size() : 0)
        .add("ram", count(in_ram, [&](ExpertKey k) { return ram_.holds(k.layer, k.expert); }))
        .add("ramListed", in_ram ? in_ram->size() : 0));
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


bool PagedEngine::adapt_experts(bool beside_guesses) {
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
    // (a card's next moves would wait for its last ones: another step then has the round)
    if (usage.empty() || pinned_ ||
        std::all_of(cards_.begin(), cards_.end(), [](const PagedCard& c) { return c.experts.is_landing(); }))
        return true;
    std::vector<int32_t>& residency = model_.get_residency();
    const int64_t n_expert = facts_.n_expert;
    // a card whose layers' experts are all on a GPU (its own or a lender's) has nothing to bring in, however free
    // its pool; choose_expert_swaps passes over the lent ones too
    const auto lacks_experts = [&](const PagedCard& card) {
        for (int64_t i = card.lb * n_expert; i < card.le * n_expert; ++i)
            if (residency[(size_t) i] < 0 && facts_.expert_bytes[(size_t) (i / n_expert)] > 0 &&
                !is_lent(i / n_expert, i % n_expert))
                return true;
        return false;
    };
    const bool roomy = std::any_of(cards_.begin(), cards_.end(), [&](const PagedCard& card) {
        const strata::core::PagePool& pool = card.experts.pool();
        const uint64_t free = pool.report().free.pages, kept = pool.pages_for(settings_.tokens_min);
        return (free - std::min(free, kept)) * pool.page_bytes() > kEveryStepFreeBytes && lacks_experts(card);
    });
    const int every = beside_guesses && facts_.adapt_every_beside > 0 ? facts_.adapt_every_beside : facts_.adapt_every;
    if (steps_ - adapted_at_ < (roomy ? 1 : every))
        return true;
    const Clock::time_point t0 = Clock::now();
    seen_.resize(usage.size(), 0.0f);
    if (steps_ - noted_at_ >= kNoteUsesEvery) {
        noted_at_ = steps_;
        for (size_t i = 0; i < usage.size(); ++i)
            if (PagedCard* const holder = usage[i] > seen_[i] ? find_holder(i, residency) : nullptr)
                holder->experts.note_use({(int32_t) (i / (size_t) n_expert), (int32_t) (i % (size_t) n_expert)},
                                         residency[i] >= 0 ? residency[i] : holder->lent[i]);
    }
    const std::vector<strata::core::ExpertSwap> swaps = choose_swaps(residency, facts_.adapt_swaps,
        [&](int64_t l, int32_t e) {
            return get_card_of(l).experts.is_landing() || is_lent(l, e) ||
                   ((facts_.swaps_across_layers || !holder_.empty()) && is_claimed(l, e));
        }, true);
    Claims claims(cards_.size());
    int moved = claim_experts(swaps, facts_.adapt_swaps, nullptr, claims);
    const int lent = moved < 0 ? -1 : facts_.adapts_lent_experts ? claim_lent_experts(claims) : 0;
    if (lent < 0)
        return false;
    if (facts_.swaps_across_layers && leaving_)
        copy_back_ahead(claims);
    if (!land_claims(claims))
        return false;
    moved += lent;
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

bool PagedEngine::can_adapt_later() const {
    const std::vector<int32_t>& residency = model_.get_residency();
    const auto drafters = residency.begin() + (ptrdiff_t) (facts_.n_layers * facts_.n_expert);
    // (a round swaps no drafter's experts across layers, and within its layer only when the GPU lacks one)
    return facts_.adapts_while_guessing && is_model_drafting() && (!filling_since_ || refilling_) &&
           (facts_.swaps_across_layers ||
            std::none_of(drafters, residency.end(), [](int32_t slot) { return slot < 0; }));
}

void PagedEngine::adapt_while_guessing() {
    // (making room for the guesses may have evicted a drafter's expert since the last step)
    if (!adapt_due_ || !can_adapt_later())
        return;
    adapt_due_ = false;
    if (facts_.adapts_beside_guessing)
        adapt_thread_.run([this] { adapt_late(true); });
    else
        time_step_if(settings_.step_profile, pages_ms_, [&] { adapt_late(false); return true; });
}

bool PagedEngine::finish_adapting(std::string& err) {
    time_step_if(settings_.step_profile, pages_ms_, [&] {
        if (std::exchange(adapt_due_, false))
            adapt_late(false);
        adapt_thread_.wait();
        return true;
    });
    if (adapt_failed_)
        err = "moving experts between RAM and the GPUs failed";
    return !adapt_failed_;
}

void PagedEngine::adapt_late(bool beside_guesses) {
    if (!adapt_experts(beside_guesses))
        adapt_failed_ = true;
    const std::vector<float>& usage = model_.get_usage();   // (faded now)
    routed_before_.assign(usage.begin(), usage.end());
}

std::vector<strata::core::ExpertSwap> PagedEngine::choose_swaps(
        const std::vector<int32_t>& slots, int most, const std::function<bool(int64_t, int32_t)>& held_elsewhere,
        bool unpaired) const {
    const std::vector<float>& usage = model_.get_usage();
    const int64_t n_expert = facts_.n_expert;
    if (facts_.swaps_across_layers)
        return strata::core::choose_swaps_across_layers(usage, slots, facts_.n_layers, n_expert, facts_.adapt_min_gain,
                                                        (size_t) std::max(most, 0), held_elsewhere, unpaired);
    return strata::core::choose_expert_swaps(usage, slots, (int64_t) (std::min(usage.size(), slots.size()) /
                                                                      (size_t) n_expert),
                                             n_expert, facts_.adapt_min_gain, held_elsewhere, unpaired);
}

bool PagedEngine::is_claimed(int64_t layer, int32_t expert) const {
    return std::any_of(cards_.begin(), cards_.end(), [&](const PagedCard& card) {
        return card.experts.pool().find_expert({(int32_t) layer, expert}) != strata::core::no_page;
    });
}

int PagedEngine::claim_lent_experts(Claims& claims) {
    int moved = 0;
    for (PagedCard& card : cards_) {
        if (card.lent.empty() || card.experts.is_landing())
            continue;
        const auto is_not_its_to_lend = [&](int64_t l, int32_t e) {
            return holder_[(size_t) l] != (int32_t) card.index || is_claimed(l, e);
        };
        const int most = std::min(facts_.adapt_swaps, card.refill_batch);
        const std::vector<strata::core::ExpertSwap> swaps = choose_swaps(card.lent, most, is_not_its_to_lend, false);
        const int got = claim_experts(swaps, most, &card, claims);
        if (got < 0)
            return -1;
        moved += got;
    }
    return moved;
}

void PagedEngine::add_routed_since_seen() {
    const std::vector<float>& usage = model_.get_usage();
    std::vector<float>& routed = model_.routed_since_start;
    for (size_t i = 0; i < routed.size() && i < usage.size() && i < seen_.size(); ++i)
        routed[i] += std::max(0.0f, usage[i] - seen_[i]);
}

int PagedEngine::claim_experts(const std::vector<strata::core::ExpertSwap>& swaps, int most, PagedCard* lender,
                               Claims& claims) {
    std::string err;
    int moved = 0;
    const auto get_card = [&](const strata::core::ExpertSwap& s) -> PagedCard& {
        return lender != nullptr ? *lender : get_card_of(s.layer);
    };
    if (!settings_.adapt_overlap) {
        for (size_t i = 0; i < swaps.size() && moved < most; ++i) {
            const strata::core::ExpertSwap& s = swaps[i];
            PagedCard& card = get_card(s);
            // the holding card's device current: the eviction's copy-back (hooks_.leaving) reads its pages
            const strata::core::OnDevice on(card.dev);
            const int got = card.experts.replace({s.out_layer, s.out}, {s.layer, s.in}, err);
            if (got < 0) {
                print_error_or_exit("moving an expert into the GPU's pool: " + err);
                return -1;
            }
            moved += got;
        }
        return moved;
    }
    if (!leaving_) {
        // RAM reuse can inspect every stream from a worker thread once the first copy has been queued.
        for (const PagedCard& card : cards_) {
            const strata::core::OnDevice on(card.dev);
            void*& stream = move_streams_[card.index];
            if (stream == nullptr && (stream = strata::core::gpu_stream_create()) == nullptr) {
                print_error_or_exit("no stream for " + card.id + "'s moves");
                return -1;
            }
        }
        leaving_.emplace();
    }
    for (size_t i = 0; i < swaps.size() && moved < most; ++i) {
        const strata::core::ExpertSwap& s = swaps[i];
        PagedCard& card = get_card(s);
        moved += card.experts.claim({s.out_layer, s.out}, {s.layer, s.in}, claims[card.index]) ? 1 : 0;
    }
    return moved;
}

void PagedEngine::copy_back_ahead(const Claims& claims) {
    const std::vector<float>& usage = model_.get_usage();
    const std::vector<int32_t>& residency = model_.get_residency();
    for (const PagedCard& card : cards_) {
        // (without claims the card would not count as landing, so nothing would wait for the copies: land_moves)
        if (claims[card.index].empty() || !is_copied_back(card))
            continue;
        std::vector<std::pair<float, size_t>> held;   // by use
        const auto get_slot = [&](size_t i) {
            const int64_t layer = (int64_t) i / facts_.n_expert;
            return layer >= card.lb && layer < card.le ? residency[i] : card.lent.empty() ? -1 : card.lent[i];
        };
        for (size_t i = 0; i < (size_t) (facts_.n_layers * facts_.n_expert); ++i)
            if (get_slot(i) >= 0)
                held.emplace_back(usage[i], i);
        const size_t n = std::min(held.size(), (size_t) facts_.adapt_swaps);
        std::partial_sort(held.begin(), held.begin() + (ptrdiff_t) n, held.end());
        for (size_t at = 0; at < n; ++at) {
            const size_t i = held[at].second;
            const strata::core::ExpertKey key{(int32_t) (i / (size_t) facts_.n_expert),
                                              (int32_t) (i % (size_t) facts_.n_expert)};
            if (!ram_.holds(key.layer, key.expert))
                leaving_->push_back({key, card.experts.get_slot_address(get_slot(i)), card.dev,
                                     move_streams_[card.index], true});
        }
    }
}

bool PagedEngine::land_claims(const Claims& claims) {
    const std::string what = "moving an expert into the GPU's pool: ";
    std::string err;
    if (std::all_of(claims.begin(), claims.end(), [](const auto& c) { return c.empty(); })) {
        leaving_.reset();
        return true;
    }
    const Clock::time_point t0 = Clock::now();
    if (!leaving_->empty()) {   // the copies back run first on each card's move stream, before H2D overwrites
        std::vector<bool> copied;
        // Advance before queuing so a worker reading d2h_pending_ after keep_copies unlocks always syncs this copy.
        ram_move_gen_.fetch_add(1, std::memory_order_acq_rel);
        copied_back_ += ram_.keep_copies(*leaving_, model_.get_usage(), &copied);
        // (again, as keep_copies may have waited for the earlier copies up to that generation)
        ram_move_gen_.fetch_add(1, std::memory_order_acq_rel);
        for (size_t i = 0; i < copied.size(); ++i)
            if (const strata::core::RamExperts::Leaving& l = (*leaving_)[i]; copied[i])
                strata::core::count_gpu_traffic(l.device, 0, facts_.expert_bytes[(size_t) l.key.layer]);
    }
    leaving_.reset();
    copy_back_ms_ += get_ms_since(t0);
    if (!publish_residency(err)) {   // (the experts that left, before anything overwrites them)
        wait_ram_readers();
        ram_.clear_pending_moves();
        print_error_or_exit(err);
        return false;
    }
    for (PagedCard& card : cards_) {
        if (claims[card.index].empty())
            continue;
        const strata::core::OnDevice on(card.dev);
        if (card.experts.land(claims[card.index], err, true) < 0) {
            wait_ram_readers();
            ram_.clear_pending_moves();
            print_error_or_exit(what + err);
            return false;
        }
    }
    for (PagedCard& card : cards_) {   // (once all are landing: the last one to land frees RAM's pages for all)
        // Lands the copies that ended already.  Under WDDM, its stream query also submits the copies, which otherwise
        // wait in the driver's buffer until a driver call.
        if (!land_moves(card, false))
            return false;
    }
    return true;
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

bool PagedEngine::fill_experts(bool waits) {
    uint64_t wait_ms = 0;
    if (fill_round(wait_ms) < 0)
        return false;
    if (waits && wait_ms > 0)
        protocol_.wait_for_command(std::chrono::milliseconds(wait_ms));
    return true;
}

bool PagedEngine::finish_fill(const std::function<bool()>& should_stop) {
    int loaded = 1;
    for (uint64_t wait_ms = 0; filling_since_ && loaded > 0 && !should_stop();)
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
        // (an expert that another card lends or is to lend stays there; one in the pool came in after its claim;
        // place_experts' pools take none)
        if (residency[(size_t) (key.layer * facts_.n_expert + key.expert)] >= 0 || is_claimed(key.layer, key.expert) ||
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
        if (!ram_placed_)
            ram_.pages().stop_wanting_if([&](strata::core::ExpertKey k) { return is_ram_copy_spare(k); });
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
                       : "experts loaded after `ready` in %.0f ms\n", get_ms_since(*filling_since_));
        filling_since_.reset();
        refilling_ = false;
    }
    start_fill_loaded_ += (uint64_t) std::max(loaded, 0);
    say_fill_status();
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
    }, stream != nullptr);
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

void PagedEngine::say_fill_status() {
    if (start_fill_experts_ == 0)
        return;
    if (!filling_since_) {
        protocol_.set_doing("");
        start_fill_experts_ = 0;
        return;
    }
    const uint64_t percent = std::min<uint64_t>(start_fill_loaded_ * 100 / start_fill_experts_, 99);
    protocol_.set_doing("Loading the experts in the background: " + std::to_string(percent) + "%");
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
    if (checks_lent_experts_ && !holder_.empty())
        check_lent_experts();
    return true;
}

void PagedEngine::check_lent_experts() {
    int64_t twice = 0;
    for (int32_t l = 0; l < (int32_t) facts_.n_layers; ++l)
        for (int32_t e = 0; e < (int32_t) facts_.n_expert; ++e)
            twice += std::count_if(cards_.begin(), cards_.end(), [&](const PagedCard& card) {
                return card.experts.pool().find_expert({l, e}) != strata::core::no_page;
            }) > 1;
    ++lent_checks_;
    held_twice_ += twice;
    most_held_twice_ = std::max(most_held_twice_, twice);
}


}  // namespace strata::serve::detail
