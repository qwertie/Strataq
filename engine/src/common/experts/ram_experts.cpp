// src/common/experts/ram_experts.cpp - the RAM's page pool and the SSD's experts (ram_experts.hpp).
#include "strata/common/experts/ram_experts.hpp"

#include "strata/base/gpu/on_device.hpp"
#include "strata/base/gpu/runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iterator>
#include <map>

namespace strata::core {
namespace {

/// The most bytes of experts one read from the SSD takes on the prompt path's threads (copy_blobs).  The file source
/// keeps a buffer as large as the largest read on each thread that reads: its 32 stager threads kept 16-28 MiB each for
/// their batches of 8 experts, 0.8 GiB at a 1 GiB RAM setting.  32 threads keep the drive as busy with smaller reads.
constexpr uint64_t kStagerReadBytes = 8u << 20;

/// Gets the seconds from `t0` to now.
double get_seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

/// Counts in `traffic` one SSD read, of `bytes` of experts, that started at `t0`.
void count_ssd_read(ExpertTraffic& traffic, std::chrono::steady_clock::time_point t0, uint64_t bytes) {
    traffic.ssd_wait_us += (uint64_t) (get_seconds_since(t0) * 1e6);
    ++traffic.ssd_reads;
    traffic.ssd_bytes += bytes;
}

}  // namespace

RamExperts::~RamExperts() {
    free(ring_);
    free(gpu_staging_);
}

bool RamExperts::open(ExpertSource& files, uint64_t bytes, int ring, const StateLayout& layout, PagePoolConfig config,
                      const std::vector<uint64_t>& blob_bytes, int64_t n_expert, const std::vector<ExpertKey>& ranking,
                      std::string& err) {
    files_ = &files;
    blob_bytes_ = blob_bytes;
    n_expert_ = n_expert;
    first_page_.assign(blob_bytes.size() * (size_t) n_expert, kNotResident);
    d2h_pending_.assign(first_page_.size(), 0);
    d2h_pending_list_.clear();
    h2d_pending_ = d2h_pending_;
    h2d_pending_list_.clear();
    gpu_staging_busy_ = false;
    // (a model without experts keeps one page for the ring, and only conversations in the pool)
    slot_bytes_ = (std::max<uint64_t>(*std::max_element(blob_bytes.begin(), blob_bytes.end()), 1) + 4095) / 4096 * 4096;
    ring_slots_ = (size_t) std::max(ring, 1);
    ring_owner_.assign(ring_slots_, -1);
    const uint64_t pool = bytes > ring_bytes() ? (bytes - ring_bytes()) / config.page_bytes * config.page_bytes : 0;
    config.chunk_bytes = std::max(std::min(config.chunk_bytes, pool) / config.page_bytes, (uint64_t) 1) *
                         config.page_bytes;
    ring_ = alloc(ring_bytes());
    ChunkMemory memory;
    memory.alloc = [this](uint64_t n) { return alloc(n); };
    memory.free = [this](uint8_t* p) { free(p); };
    memory.copy = [](uint8_t* to, const uint8_t* from, uint64_t n) {
        std::memcpy(to, from, (size_t) n);
        return true;
    };
    asked_bytes_ = bytes;
    if (ring_ == nullptr || pool == 0 ||
        !pages_.open(std::move(memory), config.chunk_bytes, layout, config, blob_bytes, n_expert,
                     (int64_t) first_page_.size(), ranking, {}, err)) {
        err = "the RAM's page pool: no room for even " + std::to_string((ring_bytes() + config.chunk_bytes) >> 20) +
              " MiB" + (err.empty() ? "" : " (" + err + ")");
        return false;
    }
    ExpertPages::Hooks hooks;
    hooks.load = [this](const ExpertKey* keys, const int32_t* firsts, size_t n, std::string& e) {
        if (!copy_from_.empty()) {   // (keep_copies' experts)
            bool ok = true, waits = false;
            for (size_t i = 0; i < n && ok; ++i) {
                const Leaving& from = copy_from_[i];
                const OnDevice on(from.device);
                const size_t idx = index_of(keys[i].layer, keys[i].expert);
                ok = gpu_copy_2d_async(get_page(firsts[i]), 0, from.bytes, 0,
                                       (size_t) blob_bytes_[(size_t) keys[i].layer], 1, from.stream);
                waits = waits || from.stream == nullptr;
                if (ok && from.stream != nullptr && !d2h_pending_[idx]) {
                    d2h_pending_[idx] = 1;
                    d2h_pending_list_.push_back(idx);
                }
            }
            if ((!waits || gpu_stream_synchronize(nullptr)) && ok)
                return true;
            for (const Leaving& from : copy_from_) {   // (the pages that the queued copies write go free)
                const OnDevice on(from.device);
                (void) gpu_stream_synchronize(from.stream);
            }
            e = "copying " + std::to_string(n) + " experts in failed";
            return false;
        }
        Reads reads;
        for (size_t i = 0; i < n; ++i)
            reads.add(keys[i].layer, keys[i].expert, get_page(firsts[i]));
        if (read_from_ssd(reads))
            return true;
        e = "the RAM's page pool: an SSD read of " + std::to_string(n) + " experts failed";
        return false;
    };
    hooks.moved = [this](ExpertKey key, int32_t first) { set_first_page(index_of(key.layer, key.expert), first); };
    hooks.before_reuse = [this](ExpertKey gone) {
        if (gone.layer >= 0 && !is_being_copied(index_of(gone.layer, gone.expert)))
            return;
        if (before_reuse_)
            before_reuse_();
        clear_pending_moves_locked();
    };
    pages_.set_hooks(std::move(hooks));
    ranking_ = ranking;
    pages_.set_ranking(ranking, (int64_t) first_page_.size());   // (opened without a cache, it wants none until then)
    return true;
}

void RamExperts::place(const std::vector<ExpertKey>* experts) {
    const std::unique_lock lock(mu_);
    if (experts == nullptr)
        pages_.set_ranking(ranking_, (int64_t) first_page_.size());
    else
        pages_.set_ranking(*experts, (int64_t) experts->size());
}

int RamExperts::refill(int max, uint64_t& wait_ms, std::string& err) {
    const std::unique_lock lock(mu_);
    return pages_.refill(max, wait_ms, err);
}

bool RamExperts::use_blobs(const ExpertKey* keys, const uint64_t* bytes, size_t n,
                           const std::function<bool(const uint8_t* const*)>& use, bool queues) {
    const std::unique_lock lock(mu_);
    uint64_t need = 0;
    for (size_t i = 0; i < n; ++i) {
        if ((size_t) keys[i].layer >= blob_bytes_.size() || !holds(keys[i].layer, keys[i].expert)) {
            need += bytes[i];
        } else {
            wait_d2h_if_pending(index_of(keys[i].layer, keys[i].expert));
        }
    }
    if (need > 0 && gpu_staging_busy_) {
        if (before_reuse_)
            before_reuse_();
        clear_pending_moves_locked();
    }
    if (need > gpu_staging_bytes_) {
        free(gpu_staging_);
        gpu_staging_ = alloc(need);
        gpu_staging_bytes_ = gpu_staging_ != nullptr ? need : 0;
        if (gpu_staging_ == nullptr)
            return false;
    }
    Reads reads;
    std::vector<const uint8_t*> from(n);
    uint8_t* next = gpu_staging_;
    for (size_t i = 0; i < n; ++i)
        if (const ExpertKey& k = keys[i]; (size_t) k.layer < blob_bytes_.size() && holds(k.layer, k.expert)) {
            from[i] = get_page((int32_t) pages_.pool().demote_expert(k));
            if (const size_t idx = index_of(k.layer, k.expert); queues && !h2d_pending_[idx]) {
                h2d_pending_[idx] = 1;
                h2d_pending_list_.push_back(idx);
            }
        } else {
            reads.add(k.layer, k.expert, next);
            from[i] = next;
            next += bytes[i];
        }
    pages_.traffic().hits += n - reads.dst.size();
    pages_.traffic().misses += reads.dst.size();
    // The drafter's layers have no entry in blob_bytes_, which read_from_ssd needs.
    if (!reads.dst.empty()) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!files_->copy_blobs(reads.layers.data(), reads.experts.data(), reads.dst.data(), reads.dst.size()))
            return false;
        count_ssd_read(pages_.traffic(), t0, need);
    }
    const bool ok = use(from.data());
    if (ok && need > 0)
        gpu_staging_busy_ = true;
    return ok;
}

bool RamExperts::keep_copy(ExpertKey key, const uint8_t* bytes, const std::vector<float>& usage) {
    return keep_copies({{key, bytes}}, usage) > 0;
}

int RamExperts::keep_copies(const std::vector<Leaving>& leaving, const std::vector<float>& usage,
                            std::vector<bool>* copied) {
    const std::unique_lock lock(mu_);
    const auto usage_at = [&](size_t i) { return i < usage.size() ? usage[i] : 0.0f; };
    const auto count = [&](ExpertKey k) { return usage_at(index_of(k.layer, k.expert)); };
    const auto get_key = [this](size_t i) {
        return ExpertKey{(int32_t) (i / (size_t) n_expert_), (int32_t) (i % (size_t) n_expert_)};
    };
    const auto is_spare = [&](size_t i) { return is_on_gpu_ && !is_being_copied(i) && is_on_gpu_(get_key(i)); };
    std::vector<ExpertPages::Claim> claims;
    std::vector<size_t> from, waiting;   // `leaving`'s index of each claim; of each expert without free pages
    for (size_t i = 0; i < leaving.size(); ++i) {
        const ExpertKey k = leaving[i].key;
        if ((size_t) k.layer >= blob_bytes_.size() || holds(k.layer, k.expert))
            continue;
        if (pages_.claim({-1, -1}, k, claims))   // free pages, which need no search
            from.push_back(i);
        else
            waiting.push_back(i);
    }
    if (!waiting.empty()) {
        // per size of a waiting expert, how many wait, and the pool's experts of that size: as many as wait of those
        // it can best do without first (in index order on a tie).  Copies of experts on a GPU come before all others,
        // the most used ones first: those leave the GPU last, and the others then need no copy back.
        std::map<uint64_t, size_t> wait_count;
        for (const size_t i : waiting)
            ++wait_count[blob_bytes_[(size_t) leaving[i].key.layer]];
        std::map<uint64_t, std::vector<std::pair<float, size_t>>> least;
        for (size_t i = 0; i < first_page_.size(); ++i)
            if (first_page_[i] != kNotResident)
                if (const uint64_t bytes = blob_bytes_[i / (size_t) n_expert_]; wait_count.count(bytes))
                    least[bytes].emplace_back(is_spare(i) ? -1 - usage_at(i) : usage_at(i), i);
        for (auto& [bytes, experts] : least) {
            const ptrdiff_t n = (ptrdiff_t) std::min(wait_count[bytes], experts.size());
            std::partial_sort(experts.begin(), experts.begin() + n, experts.end());
        }
        // the most used leaving expert first, each into the next least used one's pages while it is used more
        std::stable_sort(waiting.begin(), waiting.end(), [&](size_t a, size_t b) {
            return leaving[a].is_ahead != leaving[b].is_ahead ? leaving[b].is_ahead
                                                              : count(leaving[a].key) > count(leaving[b].key);
        });
        std::map<uint64_t, size_t> next;
        for (const size_t i : waiting) {
            const ExpertKey k = leaving[i].key;
            const uint64_t bytes = blob_bytes_[(size_t) k.layer];
            const std::vector<std::pair<float, size_t>>& experts = least[bytes];
            if (size_t& at = next[bytes]; at < experts.size() &&
                                          experts[at].first < (leaving[i].is_ahead ? 0 : count(k)) &&
                                          pages_.claim(get_key(experts[at].second), k, claims)) {
                ++at;
                from.push_back(i);
            }
        }
    }
    for (const size_t i : from)
        copy_from_.push_back(leaving[i]);
    std::string err;
    const int got = pages_.land(claims, err);
    copy_from_.clear();
    if (copied != nullptr) {
        copied->assign(leaving.size(), false);
        for (size_t j = 0; j < from.size() && got > 0; ++j)
            (*copied)[from[j]] = true;
    }
    return std::max(got, 0);
}

void RamExperts::clear_pending_moves() {
    const std::unique_lock lock(mu_);
    clear_pending_moves_locked();
}

bool RamExperts::use_if_held(ExpertKey key) {
    if ((size_t) key.layer >= blob_bytes_.size())
        return false;
    const std::unique_lock lock(mu_);
    if (!holds(key.layer, key.expert))
        return false;
    (void) pages_.pool().use_expert(key);
    return true;
}

double RamExperts::time_ssd_reads(int round) {
    if (n_expert_ == 0)
        return 0.0;
    std::fill(ring_owner_.begin(), ring_owner_.end(), -1);
    Reads reads;
    uint64_t bytes = 0;
    for (size_t i = 0; i < ring_slots_; ++i) {
        const size_t layer = i % blob_bytes_.size();
        // a prime stride spreads the reads over the files
        const size_t expert = (i * 7919 + (size_t) round * ring_slots_) % (size_t) n_expert_;
        reads.add((int64_t) layer, (int64_t) expert, ring_ + i * slot_bytes_);
        bytes += blob_bytes_[layer];
    }
    const auto t0 = std::chrono::steady_clock::now();
    // (not read_from_ssd: a speed test is no traffic)
    return files_->copy_blobs(reads.layers.data(), reads.experts.data(), reads.dst.data(), ring_slots_)
               ? (double) bytes / 1e9 / std::max(get_seconds_since(t0), 1e-9)
               : 0.0;
}

double RamExperts::time_copy_in(const uint8_t* bytes, uint64_t n) {
    n = std::min(n, ring_bytes());
    std::fill(ring_owner_.begin(), ring_owner_.end(), -1);
    const auto t0 = std::chrono::steady_clock::now();
    if (!gpu_copy(ring_, bytes, (size_t) n))
        return 0.0;
    return (double) n / 1e9 / std::max(get_seconds_since(t0), 1e-9);
}

const uint8_t* RamExperts::blob(int64_t layer, int64_t expert) {
    const std::unique_lock lock(mu_);
    if (holds(layer, expert)) {
        const size_t idx = index_of(layer, expert);
        wait_d2h_if_pending(idx);
        ++pages_.traffic().hits;
        return get_page((int32_t) pages_.pool().use_expert({(int32_t) layer, (int32_t) expert},
                                                           first_page_[idx]));
    }
    ++pages_.traffic().misses;
    if (const uint8_t* staged = find_staged(layer, expert))
        return staged;
    Reads one;
    one.add(layer, expert, take_place(layer, expert));
    return read_in(one) ? one.dst[0] : nullptr;
}

const uint8_t* RamExperts::device_alias(int64_t layer, int64_t expert) const {
    const std::shared_lock lock(mu_);
    const size_t idx = index_of(layer, expert);
    const int32_t first = first_page_[idx];
    if (!page_locked_ || first == kNotResident || (!d2h_pending_list_.empty() && d2h_pending_[idx]))
        return nullptr;
    const uint8_t* page = get_page(first);
    const auto chunk = std::prev(views_.upper_bound(page));
    return chunk->second + (page - chunk->first);
}

bool RamExperts::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    const int32_t l = (int32_t) layer, e = (int32_t) expert;
    return copy_blobs(&l, &e, &dst, 1);
}

bool RamExperts::copy_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n) {
    Reads reads;
    const auto copy_or_queue = [&] {
        for (size_t i = 0; i < n; ++i) {
            if (const int32_t first = first_page_[index_of(layers[i], experts[i])]; first != kNotResident) {
                std::memcpy(dst[i], get_page(first), (size_t) blob_bytes_[(size_t) layers[i]]);
            } else {
                reads.add(layers[i], experts[i], dst[i]);
            }
        }
    };
    {
        std::shared_lock lock(mu_);
        bool need_wait = false;
        if (!d2h_pending_list_.empty()) {
            for (size_t i = 0; i < n; ++i) {
                const size_t idx = index_of(layers[i], experts[i]);
                if (first_page_[idx] != kNotResident && d2h_pending_[idx]) {
                    need_wait = true;
                    break;
                }
            }
        }
        if (need_wait) {
            lock.unlock();
            const std::unique_lock ulock(mu_);
            if (!d2h_pending_list_.empty()) {
                if (before_reuse_)
                    before_reuse_();
                clear_pending_moves_locked();
            }
            copy_or_queue();
        } else {
            copy_or_queue();
        }
    }
    pages_.traffic().hits += n - reads.dst.size();
    pages_.traffic().misses += reads.dst.size();
    return read_from_ssd(reads, kStagerReadBytes);
}

void RamExperts::prefetch(int64_t layer, const int64_t* experts, int64_t n) {
    const std::unique_lock lock(mu_);
    Reads reads;
    for (int64_t i = 0; i < n; ++i) {
        if (holds(layer, experts[i])) {
            wait_d2h_if_pending(index_of(layer, experts[i]));
        } else if (find_staged(layer, experts[i]) == nullptr) {
            reads.add(layer, experts[i], take_place(layer, experts[i]));
        }
    }
    (void) read_in(reads);   // blob() reads them again, and fails there
}

void RamExperts::begin_layer(int64_t, const int32_t*, int64_t) {
    layer_t0_ = pages_.get_time();
}

/// Gets `bytes` of the pool's kind of memory (page-locked, else pageable: the CPU reads it, the GPU does not); null
/// when there is not that much.
uint8_t* RamExperts::alloc(uint64_t bytes) {
    if (page_locked_) {
        void* view = nullptr;
        if (auto* p = (uint8_t*) gpu_host_alloc_mapped((size_t) bytes, &view)) {
            views_[p] = (uint8_t*) view;
            return p;
        }
        if (!views_.empty())
            return nullptr;
        page_locked_ = false;
    }
    auto* p = new (std::nothrow) uint8_t[(size_t) bytes];
    get_memory_manager().add(p, bytes, "ram", {"other", "Expert staging", "SSD read buffers"});
    return p;
}

/// Gives back what alloc gave.
void RamExperts::free(uint8_t* p) {
    if (p == nullptr)
        return;
    if (page_locked_) {
        views_.erase(p);
        gpu_host_free(p);
    } else {
        get_memory_manager().remove(p);
        delete[] p;
    }
}

/// Reads `reads` from the SSD (nothing: true), at most `most` bytes of experts (or one expert) a read.
bool RamExperts::read_from_ssd(const Reads& reads, uint64_t most) {
    for (size_t i = 0, end = 0; i < reads.layers.size(); i = end) {
        uint64_t bytes = 0;
        for (; end < reads.layers.size(); ++end) {
            const uint64_t next = blob_bytes_[(size_t) reads.layers[end]];
            if (end > i && bytes + next > most)
                break;
            bytes += next;
        }
        const auto t0 = std::chrono::steady_clock::now();
        if (!files_->copy_blobs(&reads.layers[i], &reads.experts[i], &reads.dst[i], end - i))
            return false;
        count_ssd_read(pages_.traffic(), t0, bytes);
    }
    return true;
}

/// Reads `reads`, whose places take_place gave, from the SSD; when that fails, the places hold no expert.
bool RamExperts::read_in(const Reads& reads) {
    if (read_from_ssd(reads))
        return true;
    for (size_t i = 0; i < reads.dst.size(); ++i)
        if (const ExpertKey key{reads.layers[i], reads.experts[i]}; holds(key.layer, key.expert)) {
            pages_.pool().remove_expert(key);
            --pages_.traffic().loads;
            set_first_page(index_of(key.layer, key.expert), kNotResident);
        } else {
            ring_owner_[(size_t) (reads.dst[i] - ring_) / slot_bytes_] = -1;
        }
    return false;
}

/// Gets where an expert read from the SSD goes: pages of the pool when it has room for it (the least recently used
/// expert of its size giving way, unless the current layer used it) and keep_places is off, else the next buffer of
/// the staging ring.
uint8_t* RamExperts::take_place(int64_t layer, int64_t expert) {
    const int32_t first = keep_places_ ? kNotResident : pages_.admit(layer, expert, layer_t0_);
    if (first == kNotResident)
        return take_slot(layer, expert);
    ++pages_.traffic().loads;
    set_first_page(index_of(layer, expert), first);
    return get_page(first);
}

int RamExperts::admit_staged() {
    const std::unique_lock lock(mu_);
    const uint64_t now = pages_.get_time();
    int admitted = 0;
    for (size_t slot = 0; slot < ring_slots_; ++slot) {
        const int64_t i = ring_owner_[slot];
        if (i < 0 || first_page_[(size_t) i] != kNotResident)
            continue;

        const int64_t layer = i / n_expert_;
        const int32_t first = pages_.admit(layer, i % n_expert_, now);
        if (first == kNotResident)
            continue;

        std::memcpy(get_page(first), ring_ + slot * slot_bytes_, (size_t) blob_bytes_[(size_t) layer]);
        ++pages_.traffic().loads;
        set_first_page((size_t) i, first);
        ++admitted;
    }
    return admitted;
}

void RamExperts::set_first_page(size_t index, int32_t first) {
    first_page_[index] = first;
    places_version_.fetch_add(1, std::memory_order_release);
}

/// Gets the next buffer of the staging ring for an expert the pool does not hold; it keeps the expert's bytes until
/// the ring comes round to it again, which is after more experts than one step's layer reads.
uint8_t* RamExperts::take_slot(int64_t layer, int64_t expert) {
    const size_t slot = next_slot_;
    next_slot_ = (next_slot_ + 1) % ring_slots_;
    ring_owner_[slot] = (int64_t) index_of(layer, expert);
    return ring_ + slot * slot_bytes_;
}

/// Gets the staging buffer that holds an expert, or null.
const uint8_t* RamExperts::find_staged(int64_t layer, int64_t expert) const {
    const auto at = std::find(ring_owner_.begin(), ring_owner_.end(), (int64_t) index_of(layer, expert));
    return at == ring_owner_.end() ? nullptr : ring_ + (size_t) (at - ring_owner_.begin()) * slot_bytes_;
}

void RamExperts::wait_d2h_if_pending(size_t index) {
    if (d2h_pending_list_.empty() || !d2h_pending_[index])
        return;
    if (before_reuse_)
        before_reuse_();
    clear_pending_moves_locked();
}

void RamExperts::clear_pending_moves_locked() {
    gpu_staging_busy_ = false;
    for (const size_t idx : h2d_pending_list_)
        h2d_pending_[idx] = 0;
    h2d_pending_list_.clear();
    if (d2h_pending_list_.empty())
        return;
    for (const size_t idx : d2h_pending_list_)
        d2h_pending_[idx] = 0;
    d2h_pending_list_.clear();
    places_version_.fetch_add(1, std::memory_order_release);
}

}  // namespace strata::core
