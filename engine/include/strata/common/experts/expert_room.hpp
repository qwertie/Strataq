// include/strata/common/experts/expert_room.hpp - the room the GPUs' expert pools have now, which the expert skips
// (expert_skips.hpp) ask about before leaving an expert out: while a pool has free pages for one more expert of a
// layer, the skips keep that expert, the step computes it as without them, and the engine brings it into the pool
// after the step.  Shared by the paged engine (src/common/serve/paged_engine.cpp), which sets the room and admits
// the claimed experts between steps, and the two paged models' skip points (Qwen3.8's verify windows in
// src/core/expert_source.cpp, DeepSeek V4.1's decode in ds4_model.cu).
#pragma once

#include "strata/common/state/page_pool.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace strata::core {

/// Free room in the GPUs' expert pools, as pages that experts may still take now, which any thread may claim for an
/// expert the expert skips would leave out.  The engine's step loop sets the room between steps (set_layer,
/// set_pool_room) and takes the claims (take_claims) to bring those experts in; the model's threads claim during a
/// step (try_claim).  A claim never touches a pool: the pools are not thread-safe.
class ExpertRoom {
public:
    /// Makes a room of none for `n_layers` layers of `n_expert` experts each, whose experts go to `n_pools` pools.
    ExpertRoom(int64_t n_layers, int64_t n_expert, int n_pools)
        : n_layers_(n_layers), n_expert_(n_expert),
          layer_pages_(new std::atomic<uint32_t>[(size_t) n_layers]()),
          layer_pool_(new std::atomic<int32_t>[(size_t) n_layers]()),
          pool_pages_(new std::atomic<uint64_t>[(size_t) n_pools]()),
          marks_(new std::atomic<Mark>[(size_t) (n_layers * n_expert)]()) {}

    /// Says that an expert of `layer` goes to pool `pool` and takes `pages` of its pages; 0 pages: the layer's experts
    /// cannot be claimed (its pool has no place for one).
    void set_layer(int64_t layer, int pool, uint32_t pages) {
        layer_pool_[(size_t) layer].store(pool, std::memory_order_relaxed);
        layer_pages_[(size_t) layer].store(pages, std::memory_order_relaxed);
    }
    /// Sets the pages of pool `pool` that claims may take until the next call.
    void set_pool_room(int pool, uint64_t pages) { pool_pages_[(size_t) pool].store(pages, std::memory_order_relaxed); }
    /// Keeps `key` from being claimed again, for an expert its pool never takes in (outside its --expert-cache).
    void refuse(ExpertKey key) { marks_[index_of(key)].store(Mark::refused, std::memory_order_relaxed); }

    /// Claims room in its layer's pool for expert `expert` of `layer`, which the engine is to bring in after the step.
    /// True when it has room, or was claimed since the last take_claims: the caller then computes it instead of
    /// leaving it out.  Thread-safe; with no room it takes no lock.
    bool try_claim(int64_t layer, int32_t expert) {
        if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_)
            return false;
        const ExpertKey key{(int32_t) layer, expert};
        std::atomic<Mark>& mark = marks_[index_of(key)];
        if (const Mark m = mark.load(std::memory_order_relaxed); m != Mark::none)
            return m == Mark::claimed;
        const uint64_t pages = layer_pages_[(size_t) layer].load(std::memory_order_relaxed);
        std::atomic<uint64_t>& room = pool_pages_[(size_t) layer_pool_[(size_t) layer].load(std::memory_order_relaxed)];
        if (pages == 0 || room.load(std::memory_order_relaxed) < pages)
            return false;
        const std::lock_guard<std::mutex> lock(mutex_);
        if (mark.load(std::memory_order_relaxed) == Mark::claimed)   // (by another thread since the check above)
            return true;
        if (room.load(std::memory_order_relaxed) < pages)
            return false;
        room.store(room.load(std::memory_order_relaxed) - pages, std::memory_order_relaxed);
        mark.store(Mark::claimed, std::memory_order_relaxed);
        claims_.push_back(key);
        return true;
    }
    /// Gets the experts claimed since the last call, in claim order, and forgets them.
    std::vector<ExpertKey> take_claims() {
        const std::lock_guard<std::mutex> lock(mutex_);
        std::vector<ExpertKey> claims;
        claims.swap(claims_);
        for (const ExpertKey key : claims)
            marks_[index_of(key)].store(Mark::none, std::memory_order_relaxed);
        return claims;
    }

private:
    /// What became of an expert: claimed since the last take_claims, or refused for good
    enum class Mark : uint8_t { none, claimed, refused };

    size_t index_of(ExpertKey key) const { return (size_t) key.layer * (size_t) n_expert_ + (size_t) key.expert; }

    const int64_t n_layers_, n_expert_;
    std::unique_ptr<std::atomic<uint32_t>[]> layer_pages_;   ///< per layer, an expert's pages; 0: no room
    std::unique_ptr<std::atomic<int32_t>[]> layer_pool_;     ///< per layer, the pool its experts go to
    std::unique_ptr<std::atomic<uint64_t>[]> pool_pages_;    ///< per pool, the pages claims may still take
    std::unique_ptr<std::atomic<Mark>[]> marks_;             ///< per expert (layer * n_expert + expert)
    std::mutex mutex_;                                       ///< guards claims_ and the claims' changes to the rest
    std::vector<ExpertKey> claims_;
};

}  // namespace strata::core
