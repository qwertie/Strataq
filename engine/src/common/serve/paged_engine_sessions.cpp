// src/common/serve/paged_engine_sessions.cpp - session save/restore, pause/resume tiers, and GPU capacity eviction.
#include "paged_engine_internal.hpp"

namespace strata::serve::detail {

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

bool PagedEngine::lend_prompt_buffers(int64_t tokens, std::string& err) {
    const int64_t ceiling = settings_.prompt_chunk;
    if (ceiling <= 0)
        return true;
    if (!model_.wait_state(err))   // (a lend copies pages that the model's writes in flight may still change)
        return false;
    const int64_t step = kPromptChunkStep, smallest = std::min(ceiling, step);
    for (int64_t chunk = std::min(ceiling, (tokens + step - 1) / step * step); chunk > 0;
         chunk = (chunk - 1) / step * step) {
        std::vector<PromptBuffers> need;
        uint64_t host = 0;
        bool any = false, fits = true;
        for (const PagedCard& card : cards_) {
            const PromptBuffers& b = need.emplace_back(model_.get_prompt_buffers(card, chunk, tokens));
            host += b.host;
            any = any || b.device > 0 || b.host > 0;
            fits = fits && (b.device == 0 || card.experts.can_lend(b.device));
        }
        if (!any)
            return true;
        if (fits && (host == 0 || ram_.pages().can_lend(host)) && try_lend_prompt(chunk, need, host, err))
            return true;
        if (!err.empty())
            return false;
    }
    const PromptBuffers least = model_.get_prompt_buffers(cards_.front(), smallest, tokens);
    const auto gib = [](uint64_t bytes) { return (double) bytes / 1073741824.0; };
    char text[320];
    std::snprintf(text, sizeof text, "the pools cannot lend the prompt's buffers now, not even for chunks of %lld "
                  "tokens (%.2f GiB of %s's pool of %.2f GiB, %.2f GiB of the RAM's of %.2f GiB)",
                  (long long) smallest, gib(least.device), cards_.front().id.c_str(),
                  gib(cards_.front().experts.pool().report().total.bytes), gib(least.host),
                  gib(ram_.pages().pool().report().total.bytes));
    err = text;
    return false;
}

bool PagedEngine::try_lend_prompt(int64_t chunk, const std::vector<PromptBuffers>& need, uint64_t host,
                                  std::string& err) {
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
    return ram_placed_ ? 0 : ram.pages_for(settings_.tokens_max) * ram.page_bytes();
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


}  // namespace strata::serve::detail
