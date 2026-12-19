// src/common/serve/paged_engine_experts.cpp - adaptive expert placement, background fill, and residency updates.
#include "paged_engine_internal.hpp"

namespace strata::serve::detail {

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
        input_.wait_for_line(std::chrono::milliseconds(wait_ms));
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


}  // namespace strata::serve::detail
