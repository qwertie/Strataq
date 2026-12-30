// include/strata/models/qwen38/prefill/share_rules.hpp - when the default CPU prefill share is worth arming (no GPU
// needed to check).
//
// The share hands the idle CPU pool experts the GPU would otherwise stream over PCIe.  With every expert resident in
// the GPU's cache nothing is streamed, so there is nothing to take; arming the default only moves the staged-chunk
// limit and costs ~5% at 1,000 tokens (#1595: V100, 3 rounds x 3 runs).  An explicit STRATA_PREFILL_CPU_SHARE is
// honoured by Prefill::arm_cpu_share whatever this says.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>

namespace strata::prefill::share_rules {

// ---- the limit (BW-MEASURE E25, owner decision 10-31) ----
// The DEFAULT share applies to staged chunks up to this many tokens.  0.1.41 armed it below 1,024 tokens (RTX 3060, P100, RTX 5070: -20..-35% at 512 and
// 1,000 tokens).  A chunk of 1-3K tokens routes to nearly every expert of every layer, so with half the experts resident one pass over the rest at the link's
// speed is its floor (RTX PRO 5000 with a 28 GB/s link and 12,437 of 24,576 experts resident: 0.97-1.04 s for any 1K-4K prompt) and the CPU share takes
// part of that pass: prompt speed +151% at 1K, +45% at 2K (TTFT 1.07 -> 0.74 s), +99% / +32% with 8 pool workers; 4K and above unchanged, and a limit
// of 8,192 loses 1-6% at 4K-8K.  First-token KL after a 1.1-2.8K prompt: mean 0.011, top-1 100%.  STRATA_PREFILL_CPU_SHARE_MAX=1024 restores the old limit.
constexpr int64_t kShareLimitOld = 1024;
constexpr int64_t kShareLimitNew = 3072;
/// `raise`: the card class may take the new limit (a class whose A/B lost at 1-3K keeps 1,024, automatically).
constexpr int64_t default_share_limit(bool raise = true) { return raise ? kShareLimitNew : kShareLimitOld; }
/// AMD-Q: a gfx12 card whose fused IQ2_S / IQ4_XS gate/up kernels are on (fused::gfx12_iq2s_default): chunks below this are staged and take the CPU share, a chunk
/// from it up streams every expert and runs the fused kernels.  R9700 (p620, IQ3_S, 54% resident), prompt speed against the share-only default (limit 3,072):
/// limit 1,536: 1.3K 1.00, 1.5K 1.00, 1.8K +7.1%, 2K +10.0%, 2.6K +16.2%, 3K +11.1% (two pairs each); limit 2,048: 1.8K +1.4%, 2K +9.7%; limit 3,072 (fused only above): no gain at 1.5K-2.6K.
constexpr int64_t kShareLimitGfx12Fused = 1536;
constexpr int64_t gfx12_share_limit(bool fused_iq2s) { return fused_iq2s ? kShareLimitGfx12Fused : kShareLimitNew; }

/// Gets the limit for a CUDA card that runs all layers of a model with `experts` experts a layer, whose link from RAM
/// moves `link_gbps` GB/s; 0: the default.  With 256 experts a layer (Qwen4-35B-A3B), a chunk of 1,024 tokens uses most
/// of them, so few copies that begin before the routing is known are for nothing, and a fast link moves them while the
/// rest of the layer runs.  RTX 3080, 24 GB/s, Q6_K: 1,671 to 2,080 tokens in 0.83-0.88 s against 0.97-1.03 with the
/// share.  (Qwen3.8's 512 experts on the same card, and cards on slow links, gained from the share.)
constexpr int64_t few_experts_share_limit(int64_t experts, double link_gbps) {
    return experts <= 256 && link_gbps >= 20.0 ? kShareLimitOld : 0;
}
static_assert(few_experts_share_limit(256, 24.0) == 1024 && few_experts_share_limit(512, 24.0) == 0 &&
              few_experts_share_limit(256, 2.8) == 0);

/// Most token rows the CPU share takes in one layer (x 2560 floats: 160 MiB pinned); the prompt path and
/// Model::is_cpu_share_default_ok's RAM estimate use it.
constexpr int64_t kShareRowsMax = 16384;

// ---- which card layouts arm the default share (upstream 38e6a0506, BW-F) ----
// A layer split of two CUDA cards gains from the share as one card does (RTX 3080 + RTX 3060 on PCIe 3.0 x4, IQ3_S,
// 133-3,077-token prompts: +14% to +80%, docs/ENGINE_NOTES_RTX_3000.md; upstream: two RTX 5060 Ti); three and more
// cards and HIP builds were not measured and stay off.
/// Gets whether a card layout arms the default share.  `later_stages`: the cards of a layer split after the first (0:
/// one card); `split_on`: STRATA_SPLIT_CPU_SHARE is not 0; `cuda`: a CUDA build.
constexpr bool default_share_layout(int later_stages, bool split_on, bool cuda = true) {
    return later_stages == 0 || (later_stages == 1 && cuda && split_on);
}

/// resident_slots: the expert cache's live slots; total_pairs: layers x routed experts per layer (<= 0: unknown, arm).
constexpr bool default_share_has_work(int64_t resident_slots, int64_t total_pairs) {
    return total_pairs <= 0 || resident_slots < total_pairs;
}


// ---- memory (0.1.41 report, RTX 5090, tight RAM: chats failed and the engine restarted until STRATA_PREFILL_CPU_SHARE=0) ----
// The default share reads experts with the CPU and keeps two pinned buffers on the host.  When the host has little
// memory left, or the experts it would read are file pages the RAM cannot keep (each is a page-in on a worker thread),
// the default is not armed.  An explicit STRATA_PREFILL_CPU_SHARE is the user's: it is armed and the engine only warns.
constexpr uint64_t kShareRamMargin = 3ull << 30;     // RAM kept free beside the share's own buffers and the file pages
constexpr uint64_t kShareCommitFloor = 4ull << 30;   // Windows commit kept free (the #1607 floor)
constexpr uint64_t kUnknown = ~uint64_t{0};

struct ShareMemory {
    uint64_t avail_ram = kUnknown;       ///< RAM this process can get (cgroup-aware); kUnknown: not known
    uint64_t avail_commit = kUnknown;    ///< Windows commit left (RAM + page file); kUnknown elsewhere
    uint64_t buffer_bytes = 0;           ///< host bytes the share itself allocates (pinned buffers, scratch)
    uint64_t inplace_bytes = 0;          ///< expert bytes the CPU would read as file pages (not in the GPU cache, not in RAM)
};

struct ShareVerdict {
    bool arm = true;
    std::string why;   ///< when !arm: what the engine says, in one line
};

inline ShareVerdict default_share_memory_verdict(const ShareMemory& m) {
    ShareVerdict v;
    const double gib = 1073741824.0;
    char buf[300];
    if (m.avail_ram != kUnknown && m.avail_ram < m.buffer_bytes + kShareRamMargin) {
        std::snprintf(buf, sizeof buf, "only %.1f GiB of RAM is free (the share needs %.2f GiB and %.1f GiB left over)",
                      (double) m.avail_ram / gib, (double) m.buffer_bytes / gib, (double) kShareRamMargin / gib);
        v.arm = false;
    } else if (m.avail_commit != kUnknown && m.avail_commit < m.buffer_bytes + kShareCommitFloor) {
        std::snprintf(buf, sizeof buf, "only %.1f GiB of the Windows commit limit is left (the share needs %.2f GiB and %.1f GiB left over)",
                      (double) m.avail_commit / gib, (double) m.buffer_bytes / gib, (double) kShareCommitFloor / gib);
        v.arm = false;
    } else if (m.inplace_bytes > 0 && m.avail_ram != kUnknown && m.inplace_bytes + kShareRamMargin > m.avail_ram) {
        std::snprintf(buf, sizeof buf, "the experts it would read are %.1f GiB of file pages and only %.1f GiB of RAM is free to keep them",
                      (double) m.inplace_bytes / gib, (double) m.avail_ram / gib);
        v.arm = false;
    }
    if (!v.arm) v.why = buf;
    return v;
}

}  // namespace strata::prefill::share_rules
