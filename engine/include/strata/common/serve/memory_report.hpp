// strata/common/serve/memory_report.hpp - --serve's GET_MEMORY_USE: what the engine holds in each memory (each GPU,
// the RAM, the SSD), for the server's GET /api/memory and the web page's Memory panel (docs/MEMORY_MANAGER_PLAN.md,
// step M0); and CHANGE_SETTINGS, which changes the settings it reports while the engine runs (step M6).
//
//   GET_MEMORY_USE
//     MEMORY <id> [total=<B>] [shared=<B>] [free=<B>] [unified=1] [<use>=<B> ...] [paused_count=<n>]
//            [paused_budget=<B>] [pool_pages=<n> allocated_pages=<n> fragmented_pages=<n>]
//            [setting=<B> smallest=<B> largest=<B>] [pool_shared=<B>] [dedicated_full=1] [kept_free=<B>]
//            [dedicated_room=<B>] [commit_room=<B>] [in_share=<B> share_free=<B> borrowed=<B>] [mapped=<B>]
//            [name=<text>]                                                       one line per memory, then
//     [MEMORY_BLOCK <memory-id> <bytes> <category> <pool> <label> [<identity-group> <ids>]] labelled allocations
//     [PAUSE_DIRECTORY <path>]                                                  folder for automatic SSD pauses
//     [CONVERSATION <id> <place> <state> <tokens> <capacity> <bytes> <used>]     with per_conversation: one per
//                                                                                conversation (LIST_CONVERSATIONS')
//     [EXPERT_FILL loaded=<0|1> pending=<n>]                                     paged engines: experts' fill
//     [EXPERT_TRAFFIC <memory-id> hits=<n> misses=<n> loads=<n> evictions=<n> swaps=<n>
//                     [ssd_reads=<n> ssd_bytes=<B> ssd_wait_us=<us>]]            paged engines: per expert pool
//     SETTINGS [<setting>=<value> ...] [<figure>=<n> ...]         such as concurrent=<n> gpu-mib=<MiB>[,<MiB>...]
//                                                                 context_capacity=<tokens>
//     [SHORTFALL <text>]                                                         CHANGE_SETTINGS' answer only
//     END_MEMORY
//
// MEMORY_BLOCK fields are percent-encoded UTF-8; ~ denotes an empty label. Its bytes are disjoint: a pool's
// backing allocation is replaced by its labelled blocks and unused pages. A memory with MEMORY_BLOCK lines
// derives its category totals from those lines; it does not also send <use>= values on its MEMORY line.
//
// id: `gpu<N>` (the runtime's device number), `ram` or `ssd`.  total, free: the memory's size and what is free in it
// now (the GPUs'; the server adds the machine's RAM).  shared: on an integrated GPU whose dedicated memory (the share
// of the RAM the BIOS gives it) is known (Windows), the RAM the GPU may borrow beyond it, which its runtime counts in
// its size; `total` is then the dedicated memory alone, and `free` the runtime's free bytes across both.  unified=1:
// a GPU whose memory is the system RAM (an integrated GPU such as Strix Halo's).  <use>: the bytes the engine holds
// there for one use - `weights` (the dense weights), `experts` (trunk), `drafter_experts` (draft model),
// `conversations` (the conversations it holds: sessions allocated for their whole context, or pool pages),
// `paused_unusable` (pause files the engine cannot load), `paused` (parked conversations), `drafter`, `scratch`,
// `engram` (DeepSeek's n-gram table).  paused_count: the parked conversations there; paused_budget: the most they
// may take.  pool_pages: the pages of a page pool there
// (strata-qwen4's), of which allocated_pages hold experts or conversations and fragmented_pages are free in runs
// shorter than the smallest expert, which no expert can use.  setting: the bytes the engine's pool there takes now
// and, on a GPU of the paged engines, the dense weights it holds besides (setting_weights: their bytes, which a layer
// cut move or the drafter switch trades against the pool) - its card's entry of `gpu-mib`, or `ram-mib`; smallest,
// largest: the range CHANGE_SETTINGS accepts for it now (largest: the estimate of what the GPU's dedicated memory
// holds; a growth finds the real end).  pool_shared: the bytes of an integrated GPU's pool that went to shared
// memory; dedicated_full=1: the pool's last growth stopped
// where the dedicated memory ended (CHANGE_SETTINGS' shared_memory=on lets the next one go on).  kept_free: the bytes
// the engine's pools leave unallocated on the GPU for other programs (its `vram-reserve-mib` setting).
// dedicated_room: the bytes still available below an integrated GPU's measured dedicated-memory limit, after all
// programs' current use (Windows' D3DKMT statistics). Absent until a pool's growth finds that limit; 0 means full.
// Readers using another counter for free memory clamp this to their free bytes and draw the rest as unusable.
// in_share, share_free, borrowed: on an integrated GPU with `shared` (Windows' D3DKMT statistics), what the engine
// holds in its dedicated memory, what is free there (after all programs' use) and what the engine holds in system
// RAM the GPU maps (borrowed beyond the dedicated memory, and page-locked RAM such as the RAM's `mapped`).
// commit_room (the RAM, on Windows): what Windows can still promise programs, its commit limit (the RAM plus the page
// file) less what all programs have committed; it limits the RAM's `largest` as much as free RAM does.
// mapped: the bytes of it that are page-locked for the GPUs to read (strata-qwen4's RAM pool); Windows counts them in a
// GPU's shared use too, so a reader takes them off that. name: the device's name, to the end of the line.
// SETTINGS: each setting the engine can change while it runs by its name in the settings list
// (src/common/settings_list.cpp), with its value as CHANGE_SETTINGS takes it (gpu-mib: one per card, in the order of
// their MEMORY lines), and figures that are not settings, whose names have '_' (context_capacity, weights_mib, ...),
// or are one word (slots).  EXPERT_FILL (the paged
// engines, which fill their expert pools after READY): loaded=1 when no pool can take more experts now, which an
// eviction or a grown pool turns back to 0; pending: the experts the pools should hold and do not, counting those that
// wait for pages conversations hold.  EXPERT_TRAFFIC (the paged engines): counts since the engine started for
// the expert pool in memory <memory-id> (ExpertTraffic): its hits and misses (uses of experts it held and did not;
// a GPU's are decode routings, each expert once per step; misses include CPU computation and PCIe reads),
// loads (experts copied in), evictions,
// swaps (an expert taking a colder one's pages), and, for a pool that reads the SSD, its batches of reads, their bytes
// and the microseconds spent waiting for them.  A value the engine does not know is left out, not guessed.  The
// command changes nothing.
//
//   CHANGE_SETTINGS <name>=<value> [...]      -> the GET_MEMORY_USE answer once changed, or ERR <why>, changing
//                                                nothing of the line
//
// A change the engine accepted can still get less than asked (a memory had less to give than it said); the answer
// then has a SHORTFALL line saying what, and its MEMORY lines show the sizes reached.
//
// The names are the settings list's, or an alias of one there (settings_list.hpp, get_primary_setting); what each takes
// is the engine's (the paged engines': paged_engine.hpp).
#pragma once

#include "strata/common/state/token_listing.hpp"
#include "strata/base/platform/memory.hpp"
#include "strata/base/platform/memory_manager.hpp"

#include <algorithm>

#include <cstdint>
#include <deque>
#include <initializer_list>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace strata::serve {

/// One memory the engine uses: a GPU, the RAM or the SSD (a `MEMORY` line).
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
    /// An integrated GPU's dedicated memory as Windows counts it (`in_share`, `share_free` and `borrowed` on the
    /// MEMORY line); unset for other GPUs and elsewhere than Windows.
    std::optional<platform::GpuLocalMemory> share;
    /// Bytes Windows can still commit (RAM plus page file, less all programs' commit); absent elsewhere.
    std::optional<uint64_t> commit_room;
    /// The expert pool's counters here (ExpertTraffic::get_counts), for an EXPERT_TRAFFIC line; empty: no line.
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

/// What an engine says about its memories and settings (EngineHooks::describe_memory).
struct MemoryReport {
    std::deque<Memory> memories;   ///< (a deque: at() keeps the references it gave out valid)
    std::vector<std::pair<std::string, std::string>> settings;   ///< SETTINGS' keys and values, in order
    /// Each conversation the engine holds gets a CONVERSATION line (what it takes, conversation by conversation).
    bool per_conversation = false;
    /// Whether the expert pools hold all they can take now (EXPERT_FILL's loaded); unset, no EXPERT_FILL line, for an
    /// engine that loads its experts before READY.
    std::optional<bool> experts_loaded;
    uint64_t experts_pending = 0;   ///< EXPERT_FILL's pending: experts the pools should hold and do not
    /// CHANGE_SETTINGS' answer: what the change got less of than asked, in words (a SHORTFALL line); empty: nothing.
    std::string shortfall;
    /// Folder used by this engine for automatic SSD pause files.
    std::string pause_directory;
    /// Supplies UI labels and discovery information without putting strings in numeric SETTINGS.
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
    /// Appends SETTINGS entries whose values are whole numbers.
    void add_settings(std::initializer_list<std::pair<const char*, int64_t>> numbers) {
        for (const auto& [key, value] : numbers)
            settings.emplace_back(key, std::to_string(value));
    }
};
/// Encodes a UTF-8 protocol field without limiting the category or label vocabulary.
inline std::string encode_memory_label(const std::string& text) {
    const char* hex = "0123456789ABCDEF";
    std::string out;
    for (const unsigned char c : text) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-')
            out += (char) c;
        else {
            out += '%';
            out += hex[c >> 4];
            out += hex[c & 15];
        }
    }
    return out.empty() ? "~" : out;
}

/// Writes the answer to GET_MEMORY_USE: `report` plus the parked conversations of `held` (LIST_CONVERSATIONS' entries;
/// a parked one in RAM counts on `ram`, one on disk on `ssd`).
inline std::string format_memory_report(MemoryReport report, const std::vector<core::HeldConversation>& held) {
    for (const core::HeldConversation& c : held) {
        if (std::string(c.state) != "parked") continue;
        Memory& m = report.at(std::string(c.place) == "disk" ? "ssd" : "ram");
        if (!m.pool_pages || m.blocks.empty()) {
            if (m.blocks.empty())
                m.add("paused", c.bytes);
            else
                m.add_blocks({{{"paused", "Paused conversations", c.id}, c.bytes}});
        }
        ++m.paused_count;
    }
    std::string s;
    const auto put = [&s](const std::string& key, uint64_t v) { s += " " + key + "=" + std::to_string(v); };
    for (const Memory& m : report.memories) {
        s += "MEMORY " + m.id;
        if (m.total > 0) {
            put("total", m.total);
            if (m.shared > 0)
                put("shared", m.shared);
            put("free", m.free);
        }
        if (m.unified) put("unified", 1);
        if (m.blocks.empty())
            for (const auto& [use, bytes] : m.uses)
                put(use, bytes);
        if (m.paused_count > 0 || m.paused_budget > 0) put("paused_count", (uint64_t) m.paused_count);
        if (m.paused_budget > 0) put("paused_budget", m.paused_budget);
        if (m.pool_pages > 0) {
            put("pool_pages", m.pool_pages);
            put("allocated_pages", m.allocated_pages);
            put("fragmented_pages", m.fragmented_pages);
        }
        if (m.setting > 0) {
            put("setting", m.setting);
            if (!m.blocks.empty())
                put("pool_offset", m.pool_offset);
            put("smallest", m.smallest);
            put("largest", m.largest);
            if (m.setting_weights > 0)
                put("setting_weights", m.setting_weights);
        }
        if (m.pool_shared > 0)
            put("pool_shared", m.pool_shared);
        if (m.dedicated_full)
            put("dedicated_full", 1);
        if (m.kept_free > 0)
            put("kept_free", m.kept_free);
        if (m.dedicated_room)
            put("dedicated_room", *m.dedicated_room);
        if (m.commit_room)
            put("commit_room", *m.commit_room);
        if (m.share) {
            put("in_share", m.share->mine);
            put("share_free", m.share->size - std::min(m.share->size, m.share->all));
            put("borrowed", m.share->mine_elsewhere);
        }
        if (m.mapped > 0) put("mapped", m.mapped);
        if (!m.name.empty()) s += " name=" + m.name;
        s += '\n';
        for (const core::MemoryBlock& b : m.blocks) {
            s += "MEMORY_BLOCK " + m.id + " " + std::to_string(b.bytes) + " " +
                 encode_memory_label(b.name.category) + " " + encode_memory_label(b.name.pool) + " " +
                 encode_memory_label(b.name.label);
            if (!b.identity_group.empty() && !b.ids.empty()) {
                s += " " + encode_memory_label(b.identity_group) + " ";
                for (size_t i = 0; i < b.ids.size(); ++i) {
                    if (i)
                        s += ',';
                    s += std::to_string(b.ids[i]);
                }
            }
            s += '\n';
        }
    }
    if (report.per_conversation)
        for (const core::HeldConversation& c : held)
            s += core::format_conversation_line(c) + '\n';
    if (!report.pause_directory.empty())
        s += "PAUSE_DIRECTORY " + report.pause_directory + "\n";
    for (const auto& [key, value] : report.details)
        s += "MEMORY_DETAIL " + key + " " + encode_memory_label(value) + "\n";
    if (report.experts_loaded)
        s += std::string("EXPERT_FILL loaded=") + (*report.experts_loaded ? "1" : "0") +
             " pending=" + std::to_string(report.experts_pending) + "\n";
    for (const Memory& m : report.memories) {
        if (m.traffic.empty())
            continue;
        s += "EXPERT_TRAFFIC " + m.id;
        for (const auto& [key, v] : m.traffic)
            put(key, v);
        s += '\n';
    }
    s += "SETTINGS";
    for (const auto& [key, value] : report.settings)
        s += " " + key + "=" + value;
    s += '\n';
    if (!report.shortfall.empty())
        s += "SHORTFALL " + report.shortfall + '\n';
    s += "END_MEMORY\n";
    return s;
}

/// Reads a `CHANGE_SETTINGS <name>=<value> ...` line into `values`, in order; false (and `err`) when a field has no
/// `=` or there is none.
inline bool parse_settings_line(const std::string& line, std::vector<std::pair<std::string, std::string>>& values,
                                std::string& err) {
    values.clear();
    for (size_t at = line.find(' '); at != std::string::npos;) {
        const size_t from = at + 1;
        at = line.find(' ', from);
        const std::string field = line.substr(from, at == std::string::npos ? std::string::npos : at - from);
        if (field.empty())
            continue;
        const size_t eq = field.find('=');
        if (eq == std::string::npos || eq == 0) {
            err = "CHANGE_SETTINGS takes <name>=<value> fields, not \"" + field + "\"";
            return false;
        }
        values.emplace_back(field.substr(0, eq), field.substr(eq + 1));
    }
    if (values.empty())
        err = "CHANGE_SETTINGS names no setting";
    return !values.empty();
}

}  // namespace strata::serve
