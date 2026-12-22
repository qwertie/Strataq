// strata/common/serve/memory_report.hpp - the answer to `memory` and `set` (docs/contracts/memory.md): what the engine
// holds in each memory (each GPU, the RAM, the SSD), its live settings and the conversations it holds, which the app's
// Monitor page shows.  A value the engine does not know is left out, not guessed.
#pragma once

#include "strata/base/json.hpp"
#include "strata/base/platform/memory.hpp"
#include "strata/base/platform/memory_manager.hpp"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <deque>
#include <initializer_list>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace strata::serve {

/// A conversation the engine holds, on the GPUs or paused.
struct HeldConversation {
    std::string id;                ///< conversation<n>, or parked<serial> for a paused one (a serial is never reused)
    const char* place = "vram";    ///< vram, ram or disk
    const char* state = "holding"; ///< holding, decoding, reading, empty or parked
    size_t count = 0;              ///< the tokens it holds
    uint64_t capacity = 0;         ///< the most it can hold, in tokens
    uint64_t bytes = 0;            ///< the size of its state
    /// Unix seconds when tokens were last processed; zero means unknown.
    uint64_t last_tokens_at = 0;
};

/// One memory the engine uses: a GPU, the RAM or the SSD.
struct Memory {
    std::string id;                                       ///< gpu<N>, ram or ssd
    std::string name;                                     ///< the device's name; empty: not said
    uint64_t total = 0;                                   ///< its size in bytes; 0: unknown
    uint64_t free = 0;                                    ///< what is free in it now (said only with total)
    /// System RAM an integrated GPU may borrow beyond `total`, its dedicated memory; 0: none or not known
    uint64_t shared = 0;
    bool unified = false;                                 ///< a GPU whose memory is the system RAM
    std::vector<std::pair<std::string, uint64_t>> uses;   ///< bytes held per use, in the order first added
    std::vector<core::MemoryBlock> blocks;   ///< disjoint allocation totals with pool and purpose labels
    uint64_t paused_budget = 0;                           ///< the most parked conversations may take; 0: no budget
    int paused_count = 0;                                 ///< parked conversations held here
    /// The pages of the page pool here (0: none; the old engines'), how many are allocated, and how many are free in
    /// runs too short for any expert (PagePoolReport::allocated, fragmented).
    uint64_t pool_pages = 0, allocated_pages = 0, fragmented_pages = 0;
    /// The pool and setting_weights in bytes (0: no setting to change), and the least and most accepted now.
    uint64_t setting = 0, smallest = 0, largest = 0;
    uint64_t setting_weights = 0;   ///< the bytes of `setting` that are dense weights rather than the pool
    uint64_t pool_offset = 0;   ///< bytes drawn before the adjustable pool, independent of category names
    uint64_t mapped = 0;   ///< the bytes of it the GPUs map (page-locked); 0: none or not said
    uint64_t pool_shared = 0;     ///< the bytes of the GPU's pool in shared memory instead of dedicated
    bool dedicated_full = false;  ///< the pool's last growth stopped at the end of the GPU's dedicated memory
    uint64_t kept_free = 0;          ///< the bytes the pools leave unallocated on the GPU for other programs
    /// Bytes below the measured dedicated-memory limit minus all programs' use; absent until that limit is found.
    std::optional<uint64_t> dedicated_room;
    /// An integrated GPU's dedicated memory as Windows counts it; unset for other GPUs and elsewhere than Windows.
    std::optional<platform::GpuLocalMemory> share;
    /// Bytes Windows can still commit (RAM plus page file, less all programs' commit); absent elsewhere.
    std::optional<uint64_t> commit_room;
    /// The expert pool's counters here (ExpertTraffic::get_counts); empty: none.
    std::vector<std::pair<std::string, uint64_t>> traffic;

    /// Adds `bytes` to use `use`; a zero adds nothing.
    void add(const std::string& use, uint64_t bytes) {
        if (bytes == 0) return;
        for (auto& [u, b] : uses)
            if (u == use) {
                b += bytes;
                return;
            }
        uses.emplace_back(use, bytes);
    }
    /// Gets the bytes held here for use `use`; 0 when it holds none.
    uint64_t get_use(const std::string& use) const {
        for (const auto& [u, b] : uses)
            if (u == use)
                return b;
        return 0;
    }
    /// Includes labelled blocks and derives the category totals from them.
    void add_blocks(const std::vector<core::MemoryBlock>& entries) {
        for (const core::MemoryBlock& b : entries) {
            add(b.name.category, b.bytes);
            core::add_memory_block(blocks, b.name, b.bytes, b.identity_group, b.ids);
        }
    }
};

/// What an engine says about its memories and settings (PagedEngine::describe_memory).
struct MemoryReport {
    std::deque<Memory> memories;   ///< (a deque: at() keeps the references it gave out valid)
    std::vector<std::pair<std::string, std::string>> settings;   ///< names and values, in order
    /// Whether the expert pools hold all they can take now, and the experts they should hold and do not (counting those
    /// that wait for pages conversations hold).
    bool experts_loaded = true;
    uint64_t experts_pending = 0;
    std::vector<HeldConversation> conversations;
    /// The answer to `set`: what the change got less of than asked, in words; empty: nothing.
    std::string shortfall;
    /// Folder used by this engine for automatic SSD pause files.
    std::string pause_directory;
    /// Supplies UI labels and discovery information without putting text among the settings.
    std::vector<std::pair<std::string, std::string>> details;

    /// Gets the memory named `id`, adding an empty one at the end when there is none.
    Memory& at(const std::string& id) {
        for (Memory& m : memories)
            if (m.id == id) return m;
        Memory& m = memories.emplace_back();
        m.id = id;
        return m;
    }
    /// Gets GPU `device`'s memory (at("gpu<device>")).
    Memory& gpu(int device) { return at("gpu" + std::to_string(device)); }
    /// Appends settings whose values are whole numbers.
    void add_settings(std::initializer_list<std::pair<const char*, int64_t>> numbers) {
        for (const auto& [key, value] : numbers)
            settings.emplace_back(key, std::to_string(value));
    }
};

/// Formats `report` as the app's MemoryReport (app/src/base/engine-types.ts).
Json format_memory_report(MemoryReport report);

}  // namespace strata::serve
