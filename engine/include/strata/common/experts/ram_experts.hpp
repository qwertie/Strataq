// include/strata/common/experts/ram_experts.hpp - the RAM's page pool (docs/MEMORY_MANAGER_PLAN.md, step M5): the
// experts a GPU's pool does not hold, copies of some it does while room allows, and paused conversations, in one pool
// of page-locked memory that the GPU can read in place.  The experts in neither pool are read from the SSD without
// the OS file cache (the file source's unbuffered reads), so that the cache does not take the RAM back.
#pragma once

#include "strata/common/experts/expert_pages.hpp"
#include "strata/core/expert_source.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <shared_mutex>
#include <string>
#include <vector>

namespace strata::core {

/// The experts the CPU computes and a GPU's pool loads, as an ExpertSource: from the RAM's page pool when it holds
/// them, else read from the SSD.  An expert a step reads from the SSD (blob, prefetch) takes the place of the least
/// recently used one of its size, unless the current layer has used that one, so the pool keeps the experts the
/// conversations use; else it is read into a ring of staging buffers.  The pool's conversations are paused ones
/// (pool_copy.hpp); they take the least recently used experts' pages, and `refill` puts those back.
///
/// Threads: the engine's thread makes every call but blob, prefetch, copy_blob and copy_blobs, which the prompt path's
/// threads make too while the engine's thread reads a prompt chunk and makes no other call (a layer split's next card
/// reads its part of a chunk on a thread of its own while the first card reads the next chunk).  The prompt path asks
/// blob only for experts the pool holds (transient() false), which takes no page and no staging buffer, so a pointer
/// it got stays valid while the prompt is read.
class RamExperts : public ExpertSource {
public:
    RamExperts() = default;
    ~RamExperts() override;
    RamExperts(const RamExperts&) = delete;
    RamExperts& operator=(const RamExperts&) = delete;

    /// Makes the pool in `bytes` of page-locked RAM, less a staging ring of `ring` buffers of the largest expert (as
    /// many as the experts a step's layer may read from the SSD), with the conversations' `layout` and `config`'s
    /// limits; `config.page_bytes` is the GPU pool's, so that a conversation's blocks are alike in both, and the pool
    /// takes its memory in chunks of `config.chunk_bytes` (at most the pool).  It takes only the ring and one chunk
    /// now, the least the engine runs with; `resize` grows it to get_asked_bytes once the engine's other memory is
    /// taken.  The pool opens empty; `refill` brings in the experts of `ranking` in order, as far as they fit.  The
    /// experts of layer l are `blob_bytes[l]` bytes, `n_expert` per layer.  `files` reads the experts from the SSD and
    /// must outlive this object.
    bool open(ExpertSource& files, uint64_t bytes, int ring, const StateLayout& layout, PagePoolConfig config,
              const std::vector<uint64_t>& blob_bytes, int64_t n_expert, const std::vector<ExpertKey>& ranking,
              std::string& err);
    /// Puts up to `max` of the experts the pool wants into free pages (ExpertPages::refill), reading them from the
    /// SSD in one batch of requests.  Gets how many, or -1 (with `err`) when the read failed; then none of them stays.
    int refill(int max, uint64_t& wait_ms, std::string& err);
    /// Gives `use` the bytes of `n` experts for GPU loading, keys[i] being bytes[i] long. Held experts use the
    /// pool's pages and become the pool's first to evict (PagePool::demote_expert), as a GPU will hold them; others
    /// use one batch of SSD reads, including layers past the pool's (DeepSeek's drafter). Keeps the pages and staging
    /// buffer stable until `use` returns; `use` must not call this pool again or keep the pointers. Counts each expert
    /// as a hit or a miss, as blob does. Returns false on allocation, read or consumer failure.
    /// `queues`: `use` only queues its copies, so the pages stay busy until clear_pending_moves().
    bool use_blobs(const ExpertKey* keys, const uint64_t* bytes, size_t n,
                   const std::function<bool(const uint8_t* const*)>& use, bool queues = false);
    /// Takes or gives back chunks so that the pool and the staging ring hold `bytes` (ExpertPages::resize).
    PoolResize resize(uint64_t bytes) { return pages_.resize(bytes > ring_bytes() ? bytes - ring_bytes() : 0); }
    /// Copies expert `key` in from `bytes` (any memory: a GPU's pages it is leaving) when the pool does not hold it:
    /// into free pages, else into those of the expert of its size used least, when that one's count in `usage` (the
    /// adaptive tier's decayed routing counts, per layer * n_expert + expert; none counts 0) is below `key`'s.  An
    /// expert a GPU also holds (set_gpu_check) counts below every other, as the GPU serves it without this copy.
    /// Tells whether it did.  An expert of a layer past the pool's (DeepSeek's drafter, whose experts only the GPU's
    /// pool holds) is never copied.
    bool keep_copy(ExpertKey key, const uint8_t* bytes, const std::vector<float>& usage);
    /// An expert leaving a GPU's pool, for keep_copies.
    struct Leaving {
        ExpertKey key;
        const uint8_t* bytes;     ///< its bytes in the GPU's memory
        int device = -1;          ///< the GPU's device index; -1: the current one
        void* stream = nullptr;   ///< the GPU's stream to queue the copy on; null: keep_copies waits for the copy
        bool is_ahead = false;    ///< it stays on the GPU for now: it gets only free pages or a spare copy's
    };
    /// Does keep_copy's work for several experts at once, the most used first and those `is_ahead` last: one search
    /// for the experts they may replace, and one wait for the copies.  A copy queued on a stream is pending until
    /// clear_pending_moves() or until a reader needs the expert.  Give it the experts that leave all GPUs in one call: another call would first wait
    /// for the queued copies before it reuses pages.  Gets how many it copied in; `copied` (when not null) which.
    int keep_copies(const std::vector<Leaving>& leaving, const std::vector<float>& usage,
                    std::vector<bool>* copied = nullptr);
    /// Records that all asynchronous GPU moves (keep_copies D2H and use_blobs H2D) have completed on the GPU, clearing
    /// pending flags and advancing get_places_version() when newly landed copies become visible to device_alias.  Does
    /// not synchronize streams; the caller must have already synchronized them.
    void clear_pending_moves();
    /// Counts a use of expert `key` when the pool holds it, which ends use_blobs' demotion of it; tells whether the
    /// pool holds it.  PagedEngine calls it when a GPU's pool evicts the expert, whose copy here is then the only one
    /// off the SSD.
    bool use_if_held(ExpertKey key);
    /// Gives the pool the engine's wait for the GPU copies that may still read its pages (ExpertPages::Hooks::
    /// before_reuse); it may run on any thread that changes the pool, a decode step's included.
    void set_before_reuse(std::function<void()> wait) { before_reuse_ = std::move(wait); }
    /// Gives the pool a check whether a GPU holds an expert so that it needs no copy here, which keep_copy uses to give
    /// up a copy of such an expert first; null: none is known.  It runs on the thread that calls keep_copy and
    /// keep_copies (PagedEngine's).
    void set_gpu_check(std::function<bool(ExpertKey)> is_on_gpu) { is_on_gpu_ = std::move(is_on_gpu); }
    /// Lends a run at the top of the pool for a prompt path's host buffers (ExpertPages::lend); a moved expert is read
    /// from its new pages.  Gets the run's address, or null (`lend.refusal` says why).
    uint8_t* lend(uint64_t bytes, PoolLend& lend) {
        const std::unique_lock lock(mu_);
        return pages_.lend(bytes, lend);
    }
    /// Gives back the run `lend` lent.
    void give_back() {
        const std::unique_lock lock(mu_);
        pages_.give_back();
    }
    /// Sets the paged engine's place_experts ram= ranking. Retains listed experts already held and removes others;
    /// `refill` brings in missing experts in list order while pages remain free. Null restores `open`'s ranking.
    void place(const std::vector<ExpertKey>* experts);
    /// Counts the changes of where the pool's experts are (one came in, left or moved), so that a caller that hands out
    /// their addresses (device_alias) can tell when to hand them out again.
    uint64_t get_places_version() const { return places_version_.load(std::memory_order_acquire); }
    /// While `on`, an expert a step reads from the SSD goes to the staging ring and takes no expert's pages, so that
    /// the pool's experts stay where they are during the step: the paged engine's gpu-experts-only mode, whose GPUs
    /// read them in place.  Pages still change between steps (refill, place, keep_copy, admit_staged, a paused
    /// conversation).
    void keep_places(bool on) { keep_places_ = on; }
    /// Brings the experts that the staging ring holds and the pool lacks (read from the SSD while keep_places kept
    /// the pool's places) into the pool, as a read without keep_places would have: each into free pages or those of
    /// the least recently used expert of its size.  Gets how many came in.  Between steps, while no GPU reads the
    /// pool's experts in place.
    int admit_staged();
    /// Tells whether the pool holds expert (`layer`, `expert`).
    bool holds(int64_t layer, int64_t expert) const { return first_page_[index_of(layer, expert)] != kNotResident; }
    /// Gets the experts in the pool, which the paused conversations share.
    ExpertPages& pages() { return pages_; }
    const ExpertPages& pages() const { return pages_; }
    /// Tells whether the pool's memory is page-locked, which the GPU reads in place (device_alias).
    bool is_page_locked() const { return page_locked_; }
    /// Gets the bytes of the pool and the staging ring that `open` was asked for, which it took only one chunk of.
    uint64_t get_asked_bytes() const { return asked_bytes_; }
    /// Gets the bytes of the staging ring (outside the pool).
    uint64_t ring_bytes() const { return ring_slots_ * slot_bytes_; }
    /// Times reading a staging ring's worth of experts (one of every layer in turn) from the SSD, in GB/s; each
    /// `round` reads other experts, so that no read finds the drive's own cache warm.
    double time_ssd_reads(int round);
    /// Times copying `n` bytes from `bytes` (a GPU's memory) into the staging ring, in GB/s.
    double time_copy_in(const uint8_t* bytes, uint64_t n);

    const uint8_t* blob(int64_t layer, int64_t expert) override;
    bool pinned(int64_t layer, int64_t expert) const override { return is_page_locked() && holds(layer, expert); }
    const uint8_t* device_alias(int64_t layer, int64_t expert) const override;
    bool pcie_layer(int64_t) const override { return is_page_locked(); }
    bool transient(int64_t layer, int64_t expert) const override { return !holds(layer, expert); }
    bool is_read_from_ssd(int64_t layer, int64_t expert) const override { return !holds(layer, expert); }
    bool copy_blob(int64_t layer, int64_t expert, uint8_t* dst) override;
    bool copy_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n) override;
    void prefetch(int64_t layer, const int64_t* experts, int64_t n) override;
    void begin_layer(int64_t layer, const int32_t* ids, int64_t k) override;

private:
    /// Experts to read from the SSD, and where each goes.
    struct Reads {
        std::vector<int32_t> layers, experts;
        std::vector<uint8_t*> dst;
        void add(int64_t layer, int64_t expert, uint8_t* to) {
            layers.push_back((int32_t) layer);
            experts.push_back((int32_t) expert);
            dst.push_back(to);
        }
    };

    size_t index_of(int64_t layer, int64_t expert) const { return (size_t) (layer * n_expert_ + expert); }
    uint8_t* get_page(int32_t first) const { return pages_.pool().page_address((PageId) first); }
    bool read_from_ssd(const Reads& reads, uint64_t most = UINT64_MAX);
    bool read_in(const Reads& reads);
    uint8_t* take_place(int64_t layer, int64_t expert);
    /// Invalidates the paged engine's published addresses when an expert changes pages.
    void set_first_page(size_t index, int32_t first);
    uint8_t* take_slot(int64_t layer, int64_t expert);
    const uint8_t* find_staged(int64_t layer, int64_t expert) const;
    void wait_d2h_if_pending(size_t index);
    void clear_pending_moves_locked();

    uint8_t* alloc(uint64_t bytes);
    void free(uint8_t* p);

    /// Where use_blobs reads experts for the GPUs' pools: as large as its largest batch so far
    uint8_t* gpu_staging_ = nullptr;
    uint64_t gpu_staging_bytes_ = 0;
    /// True after use_blobs wrote to gpu_staging_ and handed it to a consumer that may still read it asynchronously
    bool gpu_staging_busy_ = false;
    /// While keep_copies runs, the experts the `load` hook copies in instead of reading the SSD; empty otherwise.
    std::vector<Leaving> copy_from_;
    std::vector<uint8_t> d2h_pending_;     ///< per expert: 1 while an async keep_copies D2H copy writes its RAM pages
    std::vector<size_t> d2h_pending_list_; ///< indices currently marked in d2h_pending_
    std::vector<uint8_t> h2d_pending_;     ///< per expert: 1 while a copy that use_blobs' `use` queued may read it
    std::vector<size_t> h2d_pending_list_; ///< indices currently marked in h2d_pending_
    /// Tells whether a queued copy may still read or write the pages of the pool's expert `index`.
    bool is_being_copied(size_t index) const { return d2h_pending_[index] || h2d_pending_[index]; }
    std::function<void()> before_reuse_;   ///< set_before_reuse
    std::function<bool(ExpertKey)> is_on_gpu_;   ///< set_gpu_check's
    ExpertSource* files_ = nullptr;
    /// The memory is page-locked (the GPU reads it in place), else pageable: decided by the first allocation.
    bool page_locked_ = true;
    uint64_t asked_bytes_ = 0;   ///< get_asked_bytes
    std::map<const uint8_t*, uint8_t*> views_;   ///< each page-locked allocation's start -> its address on the GPU
    ExpertPages pages_;   ///< (after views_: destroying the pool gives its chunks back through them)
    std::vector<uint64_t> blob_bytes_;
    int64_t n_expert_ = 0;
    std::vector<int32_t> first_page_;      ///< per expert, its first page in the pool, or kNotResident (set_first_page)
    std::vector<ExpertKey> ranking_;       ///< the ranking `open` was given, which place(nullptr) wants again
    std::atomic<uint64_t> places_version_{0};  ///< get_places_version
    bool keep_places_ = false;             ///< keep_places
    uint8_t* ring_ = nullptr;
    uint64_t slot_bytes_ = 0;              ///< a staging buffer: the largest expert, rounded up to 4 KiB
    size_t ring_slots_ = 0, next_slot_ = 0;
    std::vector<int64_t> ring_owner_;      ///< per staging buffer, the expert it holds (index_of), or -1
    /// The pool's clock when the CPU began the current layer (begin_layer): no expert used since gives its pages to
    /// one read from the SSD, as the layer's work may still read it (the previous layers' work is done).  0 before
    /// the first layer: only lower-ranked experts give way.
    uint64_t layer_t0_ = 0;
    /// Held by the members that change the pool and the ring (blob, prefetch, refill, use_blobs, keep_copies,
    /// use_if_held and others); shared by copy_blobs, which only reads them
    mutable std::shared_mutex mu_;
};

}  // namespace strata::core
