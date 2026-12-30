// The prompt path's shared parts: the model's sizes, the settings and helpers its files share, and
// Prefill::Impl, the state of one stage's prompt path.
#pragma once

#include "strata/base/gpu/stream_pacer.hpp"
#include "strata/base/gpu/managed_memory.hpp"
#include "strata/base/gpu/runtime_calls.hpp"
#include "strata/base/settings.hpp"
#include "strata/models/qwen38/kernels/fused_gr.hpp"
#include "strata/models/qwen38/prefill/prefill.hpp"
#include "strata/models/qwen38/prefill/copy_events.hpp"
#include "strata/models/qwen38/prefill/timer_marks.hpp"
#include "strata/common/kernels/prefill/mmq_ids_margin.hpp"
#include "strata/common/artifact/gguf_reader.hpp"
#include "strata/common/kernels/prefill/pf_fused_override.hpp"
#include "strata/models/qwen38/prefill/warm_policy.hpp"
#include "strata/models/qwen38/prefill/share_rules.hpp"
#include "strata/common/experts/cpu_share_rule.hpp"
#include "strata/core/arch_defaults.hpp"
#include "strata/base/gpu/gfx_arch.hpp"
#include <atomic>
#include "mmq_resident_sort.hpp"
#include "strata/common/kernels/prefill/wmma_gemm.h"
#include "strata/models/qwen38/mtp.hpp"
#include "strata/base/gpu/pinned_ring.hpp"
#include "strata/common/state/progress.hpp"
#include "strata/base/gpu/on_device.hpp"
#include "strata/base/gpu/traffic.hpp"
#include "strata/base/platform/aux_cpus.hpp"

#include "strata/core/layout.hpp"
#include "strata/common/kernels/cpu/expert.hpp"
#include "strata/models/qwen38/kernels/native_qsa.hpp"
#include "strata/common/kernels/cpu/native_expert.hpp"
#include "strata/common/kernels/cpu/pool.hpp"
#include "strata/models/qwen38/kernels/native_qsa_indexer.hpp"
#include "strata/models/qwen38/kernels/ngram.hpp"
#include "strata/models/qwen38/kernels/ple.hpp"
#include "strata/models/qwen38/kernels/native_ple_postops.hpp"
#include "strata/common/kernels/iq_kernels.hpp"
#include "strata/common/kernels/cpu/expert_layout.hpp"
#include "strata/common/kernels/cpu/hadamard.hpp"
#include "strata/models/qwen38/kernels/qsa.hpp"
#include "strata/models/qwen38/kernels/qsa_cells.hpp"
#include "strata/models/qwen38/kernels/kv_stream.hpp"
#include "strata/models/qwen38/kernels/kv_q4.hpp"
#include "strata/models/qwen38/layer.hpp"
#include "strata/models/qwen38/native_dense.hpp"
#include "strata/models/qwen38/native_head.hpp"
#include "strata/models/qwen38/residual.hpp"
#include "strata/models/qwen38/kernels/verify_kernels.hpp"
#include "strata/models/qwen38/kernels/qsa_decode_attn.hpp"
#include "strata/models/qwen38/kernels/qsa_prompt_attn.hpp"
#include "strata/models/qwen38/kernels/qsa_select.hpp"
#include "strata/models/qwen38/kernels/qsa_two_pass.hpp"
#include "strata/models/qwen38/kernels/qsa_two_pass_status.hpp"
#include "strata/common/kernels/prefill/gemm.hpp"
#include "strata/common/kernels/prefill/moe_fused.hpp"
#include "strata/common/kernels/prefill/moe_f16_tiles.hpp"
#include "strata/common/kernels/prefill/moe_fused_iq.hpp"
#include "strata/common/kernels/prefill/moe_mmq.hpp"
#include "strata/models/qwen38/prefill/routed_stream.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/base/gpu/sm120_series.hpp"
#include "strata/models/qwen38/prefill/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <map>
#include <string>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "prefill_staging.hpp"

namespace strata::prefill {
namespace detail {
// STRATA_PLE_BATCH for the prompt path: the user's variable wins; unset, it is on except for an engine built with CUDA 12.8 on a compute capability 12.0 card
// (sm120_series.hpp ple_batch_default), which says so once.
inline bool ple_batch_enabled() {
#if defined(CUDART_VERSION) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    constexpr int kRt = CUDART_VERSION;
    constexpr bool kHip = false;
#else
    constexpr int kRt = 0;
    constexpr bool kHip = true;
#endif
    static const int choice = strata::settings().tri("ple-batch");
    int dev = 0, major = 0, minor = 0;
    if (choice < 0 && !kHip) {
        if (cudaGetDevice(&dev) == cudaSuccess) {
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        }
        (void) cudaGetLastError();
    }
    const bool on = strata::ple_batch_resolve(choice, kRt, kHip, major, minor);
    static std::atomic<bool> said{false};
    if (!on && choice < 0 && !said.exchange(true))
        std::fprintf(stderr, "strata prefill: the batched PLE post-ops are off by default here: this engine was built with CUDA 12.8, whose build faults in the prompt path on a "
                             "compute capability 12.0 card (issues #220, #224). Use an engine built with CUDA 13.0 or newer; STRATA_PLE_BATCH=1 turns it on anyway.\n");
    return on;
}
// STRATA_PLE_COMPACT=1 (opt-in): the prompt chunk's PLE rows go up raw and are dequantized on the device (IQ4_NL tables
// held in memory); the same floats as the host dequant, 7x fewer bytes over PCIe
inline bool ple_compact_on() {
    static const bool on = strata::settings().is_on("ple-compact", false);
    return on;
}

using Clock = std::chrono::steady_clock;
inline constexpr float EPS = 1e-6f;
/// Holds the sizes of the compiled shape the process runs (core::get_kernel_geometry) in the short names the
/// prompt path's code is written in; Prefill::Impl keeps one (`sizes`), set by Prefill::init.
struct ModelSizes {
    int64_t N, HC, D, LR, K, NE;
    int64_t C, ZV, HV;
    // widths the buffers and kernel arguments are written in (int, as the literals they replace were)
    int kEmbd, kFF, kFF2;
    int kNHead, kNKv, kHeadDim;
    int kQW, kQFull, kKvW;
    int kIdxQHeads, kIdxK, kIdxQW;

    ModelSizes() = default;
    /// Takes the sizes of `g`, the active compiled shape: core::set_kernel_shape has run.
    explicit ModelSizes(const strata::core::ModelGeometry& g) {
        N = g.n_embd, HC = core::residual_streams(g), D = core::residual_floats(g), LR = g.hc_lr;
        K = g.n_expert_used, NE = g.n_expert;
        C = g.ssm_conv_channels, ZV = g.ssm_value_dim, HV = g.ssm_v_heads;
        kEmbd = (int) g.n_embd, kFF = (int) g.n_ff, kFF2 = 2 * kFF;
        kNHead = (int) g.n_head, kNKv = (int) g.n_head_kv, kHeadDim = (int) g.head_dim;
        kQW = kNHead * kHeadDim, kQFull = 2 * kQW, kKvW = kNKv * kHeadDim;
        kIdxQHeads = (int) g.idx_q_heads, kIdxK = (int) g.idx_key_dim, kIdxQW = kIdxQHeads * kIdxK;
    }
};
inline constexpr int STAGE = 8;           // host->device expert staging ring (chunks below stream_all_min())
// The staged walk's ring when its MMQ groups take the staged experts too: two groups, so a slot is refilled only after
// the group that read it was gathered (the walk stages at most STAGE_GRP - MMQ_GROUP - 1 entries ahead)
inline constexpr int STAGE_GRP = 32;
// Step 3: from this chunk size on, every non-resident expert of every layer streams in a fixed order through a
// ring_slots()-slot ring (nearly all 512 are routed at such a chunk), so the copy engine keeps working through the
// attention halves instead of waiting for each layer's routing.
inline constexpr int RING_MAX = 1024;          // the arrays; the ring itself is ring_slots(), at most ring_cap()
// The chunk size from which every expert streams: 1024 since 0.1.30 (was 2048).  Measured on the 5070, Q2_0 / IQ2_XS,
// fixed cache: 1,500-token prompts 621 -> 785 / 612 -> 735 tok/s, 2,000 727 -> 934 / 712 -> 892, 4,000 (its last
// chunk) 779 -> 912 / 766 -> 844, the same output.  Below ~1,000 tokens the output changed on Q2_0 (a smaller chunk
// takes other kernels), so 1024 is the floor.  STRATA_PREFILL_STREAM_MIN overrides (A/B).  With the CPU share armed
// (Prefill::arm_cpu_share) it is the share's own limit instead: the share applies to staged chunks only.
inline constexpr int64_t kStreamAllMinDefault = 1024;   // the default above (and the CPU share's default limit)
inline int64_t g_stream_min_share = 0;
inline int64_t stream_all_min() {
    static const int64_t env = strata::settings().i64_or("prefill-stream-min", -1);
    if (env >= 0) return env;
    return g_stream_min_share > 0 ? g_stream_min_share : kStreamAllMinDefault;
}
// STRATA_PREFILL_CPU_SHARE (opt-in; set_cpu_pool): a chunk below stream_all_min() hands the decode CPU pool - idle
// while a prompt is read - the non-resident experts few of its tokens route to, instead of streaming them over PCIe.
// `auto`: the share measured, each layer's CPU time per expert and the GPU's per streamed expert (CUDA events around
// its expert work, read after the next layer's routing sync - the host reaches the combine long before the GPU does)
// as running means, and the next layers hand the CPU g / (c + g) of them, where both sides end together - so a small
// CPU takes a small share (the `count` rule; the default `cost` rule prices each expert: share_by_cost) - and only
// while the layers that share are measured cheaper than the ones that do not (the
// gate at cpu_maybe).  x: a fixed x.  Unset or 0: every expert on the GPU (the default).  RTX 5090 + 9950X3D,
// 600-token prompts: UD-Q4_K_XL 1,528-1,548 -> 1,296-1,369 ms (share 0.65), Q2_0 472-491 -> 445-448, IQ2_XS 507 -> 490
// (250 tokens 402 -> 368); IQ2_XS on 2 AVX2 workers 512 -> 487 (share 0.49).
// 0.1.41: ON BY DEFAULT where it was measured (CUDA builds, one GPU, no batch slots): STRATA_PREFILL_CPU_SHARE unset
// behaves as `auto` with STRATA_PREFILL_CPU_SHARE_MAX=1024 (chunks below 1024 tokens: -20..-35% at 512 and 1000 tokens
// on an RTX 3060, a Tesla P100 and an RTX 5070, 8/8 pairs each; mean KL against the share off about 0.004).
// STRATA_PREFILL_CPU_SHARE=0 turns it off: the output is then the 0.1.40.3 bytes.  g_share_default is set by
// Prefill::arm_cpu_share(.., true) from the paths that qualify: one card or a layer split of two CUDA cards
// (share_rules::default_share_layout), any AMD card (amd_prefill_share_default), never with batch slots.
inline bool g_share_default = false;
inline double cpu_share_explicit() {   // -2: the variable is not set; -1: measured
    static const double v = [] {
        const char* e = strata::settings().text("prefill-cpu-share");
        if (e == nullptr) return -2.0;
        if (std::strcmp(e, "auto") == 0) return -1.0;
        return std::clamp(strata::settings().double_or("prefill-cpu-share", 0.0), 0.0, 1.0);
    }();
    return v;
}
inline double cpu_share_env() {   // -1: measured
    const double v = cpu_share_explicit();
    return v == -2.0 ? (g_share_default ? -1.0 : 0.0) : v;
}
inline bool cpu_share_on() { return cpu_share_env() != 0.0; }
// STRATA_PREFILL_CPU_SHARE_NT (upstream BW-3 / BW-4, opt-in): the most tokens of a chunk one expert may route and
// still be the CPU share's to take.  Unset or at most the pool's MAXT (8): only the experts a few tokens route to.  N >
// 8: also experts of up to N tokens (the fewest tokens first), run as jobs of MAXT tokens that share the blob (each
// token's row is the same bits whatever its job).  An expert's rows cost N x 10 KB over the link, so an expert of
// ~300 tokens costs more to bring back than to copy in: N is clamped to 256.
// Unset under the `cost` rule (share_by_cost): 256, so the prices alone decide.
inline int cpu_share_nt(bool by_cost) {
    static const int v = strata::settings().int_or("prefill-cpu-share-nt", 0);
    return v > 0 ? std::clamp(v, (int) strata::kernels::cpu::MAXT, 256) : by_cost ? 256 : strata::kernels::cpu::MAXT;
}
// STRATA_PREFILL_CPU_SHARE_RULE: how the measured share (`auto`, and the default) picks its experts.  `cost` (default):
// the fewest-token experts until the CPU's predicted time reaches the GPU's for the rest, from prices measured as the
// prompt is read (strata/common/experts/cpu_share_rule.hpp; the first sharing layer, before any price, takes the
// `count` rule's).  `count`: the experts of at most STRATA_PREFILL_CPU_SHARE_NT tokens, up to the share of their number
// that balances the CPU's and the GPU's mean time per expert.  Under `cost` the gate at cpu_maybe weighs the cost
// rule's layers against the count rule's, not against none: on a fast link the cost rule saves about what its CPU
// costs, so its ratio to none sits near 1 and the gate flipped sharing off for most of a prompt (RTX 3080 at 14 GiB,
// 1,031 tokens: 14 of 48 layers shared, 9% slower than the count rule).
inline bool share_by_cost() {
    static const bool cost = [] {
        const char* r = strata::settings().text("prefill-cpu-share-rule");
        return r == nullptr || std::string(r) != "count";
    }();
    return cost && cpu_share_env() < 0.0;
}
using strata::prefill::share_rules::kShareRowsMax;
/// Gets the most rows the CPU share may take in one layer of a chunk of `tokens` (`used` experts each, of `n_expert`):
/// the size of its pinned rows buffer.
inline int64_t share_rows_cap(int64_t tokens, int64_t used, int64_t n_expert) {
    return std::min<int64_t>({tokens * used, (int64_t) cpu_share_nt(share_by_cost()) * n_expert, kShareRowsMax});
}
// #136: the fused experts (STRATA_PF_FUSED=1) launch on a batch of a layer's streamed experts at once, so the ring
// should hold a whole layer's (~460 of 512 on Q2_0): with 384 slots a layer's last batch waits for slots its own
// first batch frees.  Measured on the 5070, Q2_0, the 4K / 32K code-agent prompts (one run each): fused at 384 slots
// +5% / +3% over MMQ, at 512 +19-22% / +11-12% (MMQ itself at 512: -2% / -1%).  P3: with the fused path's smaller
// buffers (moe_bufs) 1024 slots - two layers' experts - fit too; 2 pairs each, prompt tok/s at 512 / 1024 slots: 4K
// 1,512 / 1,605, 32K 2,485 / 2,660 (both chunk 8192), 128K with KV streaming 2,346 / 2,392 (the chunk falls from
// 8192 to 6144, but more experts stay resident).  A native pack likewise when the native kernels (moe_fused_iq.hpp)
// take any of its layers: IQ2_XS, 4K / 32K, their first version at 384 slots -3% / -6% against MMQ, at 512 +8% / 0%.
inline bool fused_ring() {
    if (strata::prefill::pf_fused_override().load(std::memory_order_relaxed) == 0) return false;   // the small-card prompt path decided on MMQ's layout
    if (core::peer_portable()) return false;   // multi-GPU: --peer-device keeps the MMQ path and its buffer sizes
    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
    if (!lay.native) return false;
    // EVERY layer: get_moe_layout() shrinks the MoE buffers to the fused path's needs, so a layer the native kernels do
    // not cover (Unsloth UD-IQ4_XS's Q8_0 down projections) would run MMQ in them at the full chunk and overflow them
    // (garbage, an illegal memory access or a hung prompt on gfx1151).  A pack with such a layer keeps MMQ's buffers;
    // its covered layers still take the fused kernels.
    // PER DEVICE: native_supported() asks the CURRENT device (the SM count and compute capability of moe_fused_iq.cu's
    // dev_info()), so on a layer split over unlike cards the answer differs by stage: an 84-SM 5080 takes the fused
    // kernels at 12.0, a 70-SM 5070 Ti beside it does not.  Cached as one global bool, the answer came from whichever
    // card happened to be current at the first call: on a split whose first stage was the 5080 the MoE buffers were
    // shrunk for every stage, and each 5070 Ti stage then failed every chunk >= stream_all_min() with "Prefill: the
    // fused layout's MoE buffers are too small for layer 25's expert path at a chunk of 8192 tokens" (measured
    // 2026-10-26, 2x 5080 + 2x 5070 Ti, --layer-split 12,25,37 - layer 25 opens the first 5070 Ti stage).  Atomic
    // because the batch-slot threads read this too; a lost race recomputes the same per-device answer.
    static std::atomic<int8_t> per_dev[32];   // 0 unknown, 1 every layer covered on this device, 2 not
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) { (void) cudaGetLastError(); dev = 0; }
    const int8_t known = per_dev[dev].load(std::memory_order_relaxed);
    if (known != 0) return known == 1;
    bool all = !lay.fmt.empty();
    for (const auto& f : lay.fmt)
        if (!fused::native_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff)) { all = false; break; }
    per_dev[dev].store(all ? 1 : 2, std::memory_order_relaxed);
    return all;
}
inline constexpr int DQ = 2;              // dequantized-expert ring (FP16 gate/up + down)
// The BF16-weight projections (hyper-connection, SSM alpha/beta, indexer, router, shared gate, PLE key/value) take
// BF16 activations here and FP32 ones in decode. STRATA_PREFILL_BF16X2=1 adds each activation's BF16 remainder as a
// second GEMM (Y = W.hi + W.lo, ~16 mantissa bits): a router that picks its top 10 from the same x decode would.
// 2 = all but the hyper-connection's; 1 = the hyper-connection's too (its activations are 10240 wide and its up
// projection writes as much: slower); 0 (the default: opt-in, it changes the prompt path's numbers) = off.
// `f16_io`: the stage's FP16 prompt path (Prefill::init decides it once per stage, on the stage's own device): FP16
// activations carry 11 mantissa bits, so the BF16 low part does not apply there.
inline int bf16x2_mode(bool f16_io) {
    static const int v = strata::settings().int_or("prefill-bf16x2", 0);
    return f16_io ? 0 : v;
}
inline bool bf16x2(bool f16_io) { return bf16x2_mode(f16_io) != 0; }
// STRATA_HANDOFF_PIPE=P (opt-in, 2..16; unset/0/1 = the one copy): a layer split hands a chunk's rows on in P row pieces.
// The stage records an event when its chunk's work is done and one after each piece's copy into the pinned hand-off
// buffer, waits on the host only for the first (what on_stage_chunk's checkpoint parts and the error check need), and
// starts the next stage at once: that stage's upload of piece i waits on piece i's event on the GPU, so its uploads
// overlap the remaining downloads (separate PCIe links; the 3090s here have no P2P) and the thread start is hidden
// behind them.  The same bytes land in the same rows before the next stage's first kernel: exact.  No device memory;
// the events and the existing two pinned buffers per stage only.
inline constexpr int kHandPiecesMax = 16;
inline int handoff_pipe_pieces() {
    static const int v = [] {
        const int p = strata::settings().int_or("handoff-pipe", 0);
        return p >= 2 ? std::min(p, kHandPiecesMax) : 0;
    }();
    return v;
}
struct HandWorker {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::packaged_task<bool()>> jobs;
    bool stop = false;
    std::thread th;
    explicit HandWorker(const char* name = "strata-hand") {
        th = std::thread([this, name] {
            strata::platform::name_this_thread(name);
            strata::aux_cpus::pin_current_thread();
            for (;;) {
                std::packaged_task<bool()> job;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [this] { return stop || !jobs.empty(); });
                    if (jobs.empty()) return;   // stopped, and every job taken has run (no broken promise)
                    job = std::move(jobs.front());
                    jobs.pop_front();
                }
                job();
            }
        });
    }
    std::future<bool> submit(std::packaged_task<bool()> job) {
        std::future<bool> f = job.get_future();
        {
            std::lock_guard<std::mutex> lk(mu);
            jobs.push_back(std::move(job));
        }
        cv.notify_one();
        return f;
    }
    ~HandWorker() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_one();
        if (th.joinable()) th.join();
    }
};
/// Copies pieces of device memory into (pageable) vectors while the caller goes on queueing work for the GPU: a piece
/// goes into a page-locked slot on the caller's stream, and a thread takes it from there.  For one device.
class StateCopier {
public:
    explicit StateCopier(int device) : device_(device) {}
    StateCopier(const StateCopier&) = delete;
    StateCopier& operator=(const StateCopier&) = delete;
    ~StateCopier();
    /// Runs `size` on a thread of its own; it gives the vectors of the copies that follow their size. Forgets the
    /// failure of earlier copies, which `finish` was called for.
    void prepare(std::function<bool()> size);
    /// Queues a copy of `bytes` at `from`, as they are when `stream` gets there, to `offset` in `to`. False when the
    /// GPU or an earlier copy failed.
    bool copy(std::vector<uint8_t>& to, size_t offset, const void* from, size_t bytes, cudaStream_t stream);
    /// Waits until every copy has arrived; false when one since `prepare` failed, however often it is asked. The
    /// vectors must live until then.
    bool finish();

private:
    struct Slot {
        uint8_t* memory = nullptr;
        size_t bytes = 0;
        cudaEvent_t filled = nullptr;
        std::future<bool> emptied;   ///< valid while the slot holds a copy that is on its way
    };
    bool queue_copy(std::vector<uint8_t>& to, size_t offset, const void* from, size_t bytes, cudaStream_t stream);
    bool take_sizes();

    int device_;
    bool failed_ = false;   ///< a copy since the last `prepare` failed (the caller's thread only)
    std::array<Slot, 6> slots_;
    size_t next_ = 0;
    std::vector<std::future<bool>> sizing_;
    HandWorker worker_{"strata-state"};   // (last: it ends before what its jobs use)
};
inline constexpr int64_t XN_PAD = 64;
// S (opt-in STRATA_HCD_EXACT=1, on chunks of STRATA_PF_SWITCH_MIN_T+ tokens): the HC down projection by a WMMA kernel with
// hipBLASLt's own k order (bitwise: strata_pf_hcdown_exact_bf16), xn16 written with token stride 10240 + 64 (the inject
// projection stays on hipBLASLt, reading that stride)
inline bool hcd_exact() {
    static const bool v = strata::settings().is_on("hcd-exact", false);
    return v;
}
inline bool hc_pad() { return hcd_exact(); }
// STRATA_QSA_FUSE_NR (default on, =0 runs rms_rows + rope [+ split_q] as separate kernels): the QSA layer's K, query and
// indexer-query norm + rotary in one pass each (strata::prefill::rms_rope_rows; the same bits as the chain it replaces).
// STRATA_QSA_FUSE_GATE (default on, =0 keeps the separate gate_attn pass): the attention output gate sigmoid(gate) * O in the
// epilogue of the matrix-core prompt attention (qsa_prompt_attn_batch_gated; the same bits as gate_attn).  Only where that
// kernel runs and the output is not rotated back (kv_rot / hybrid K8V4 rotate it before the gate).
inline bool qsa_fuse_gate() {
    static const bool v = strata::settings().is_on("qsa-fuse-gate", true);
    return v;
}
inline bool qsa_fuse_nr() {
    static const bool v = strata::settings().is_on("qsa-fuse-nr", true);
    return v;
}
// S23 (opt-in STRATA_PF_PAD=1 with STRATA_PF_GEMM=1): the FP16 activations of the two K 6144 projections (ssm_out's
// y_h, attn_output's attn_h) with row stride 6144 + 64, so the GEMM's rows do not camp on the memory channels (the
// 4 KB-multiple stride; Gemm::native pads the weight the same way).  Same bits.
inline bool pf_pad() {
    static const bool v = [] {
        if (!strata::settings().is_on("pf-pad", false) || !strata::settings().is_on("pf-gemm", false))
            return false;
        // The padded stride pays only for strata_pf_gemm_f16_ld, which is built for the gfx11 matrix cores.  On another
        // card nothing takes a padded X (it used to end the engine: "a padded X ... needs STRATA_PF_PAD's path", #1237):
        // do not pad, and say so once.
        if (!strata_pf_padded_gemm_available()) {
            std::fprintf(stderr, "warning: prefill gemm: STRATA_PF_PAD needs the padded gfx11 product, which this card does not run; "
                                 "not padding\n");
            return false;
        }
        return true;
    }();
    return v;
}
inline constexpr int64_t ZV_PAD = 64;

// F-1: STRATA_GR_UNFUSED=1 keeps the FP32 copy of the normalized rows (gr_norm + gr_mix), the A/B arm
inline bool gr_unfused() {
    static const bool v = strata::settings().is_on("gr-unfused", false);
    return v;
}

inline double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

// Step 2b: which layers' experts go through MMQ (both weight types covered; the Strata Q2_0 pack always - its blob
// is converted to GGUF Q2_0 blocks on the gather), whether any layer keeps the FP16 path (IQ1_M), and the largest
// gate/up and down matrices a group buffer slot holds.  STRATA_PREFILL_MMQ=0: the FP16 path everywhere (the A/B).
inline constexpr int MMQ_GROUP = 16;                  // experts per MMQ launch (the gather is per expert, as blobs arrive)
// MMQ reads up to one 256-value tile past a matrix's last row when the row length is not a multiple of it (the down
// product: 640 values).  Those bytes meet zero activations, which is harmless only if they decode to finite numbers -
// llama.cpp zero-pads after every tensor, and so does a group buffer: this many zeroed bytes follow its last expert.
inline constexpr size_t MMQ_TAIL = 4096;
// The MMQ row table (`ids_identity`, T*K rows) is read past its end by llama.cpp's stream-k fixup, which loads a whole
// J-column tile of ids before it compares the tile with the expert's rows (see mmq_ids_margin.hpp: the margin follows the
// backend's tile bound).  An expert takes at most one row per token, so max_rows <= T.  Without the slack the table is an
// exact-sized cudaMalloc that can end a 2 MiB page, and the over-read faults at the next one (Xid 31 FAULT_PDE, "prefill
// copy_i32: an illegal memory access" on a long prompt).  The one size used by carve, bytes_needed_impl and the two
// places that write the identity (run_impl, lm_run).  0: the size overflows (carve fails).
inline size_t mmq_ids_rows(const ModelSizes& z, size_t T) {
    if (T > (size_t) INT64_MAX / (size_t) z.K) return 0;
    return (size_t) mmq::mmq_ids_table_rows((uint64_t) (T * (size_t) z.K), (uint64_t) T);
}
struct MmqPlan {
    bool any = false, fallback = true;
    std::vector<char> layer;                   // per layer: MMQ
    std::vector<char> fo;                      // per layer: no MMQ here but the native fused kernels cover its formats
                                               // (gfx11: UD-Q4_K_XL's Q4_K / Q5_K and Q5_1 / Q8_0 experts, STRATA_PF_FUSED=1)
    size_t gu_max = 0, d_max = 0;
    // STRATA_MMQ_DIRECT=1: per layer, whether resident experts are read in their cache slots (pointer-table MMQ),
    // and the bytes the down product reads past its matrix there (zeroed in the slot's guard before each group)
    std::vector<char> direct;
    std::vector<uint32_t> d_over;
    // STRATA_MMQ_GROUP_SORT=1 (without STRATA_MMQ_RESIDENT_SORT_NE): per MMQ layer, whether both products' 16-expert
    // launches run whole tiles on every visible GPU (mmq::whole_tiles), so its full groups may be taken in row-count order
    std::vector<char> group_sort;
};
inline const MmqPlan& mmq_plan() {
    static const MmqPlan plan = [] {
        const ModelSizes z(strata::core::get_kernel_geometry());   // the first call comes after the model's load
        const int64_t N = z.N;
        const int kFF = z.kFF, kFF2 = z.kFF2;
        MmqPlan p;
        const auto& lay = strata::kernels::cpu::expert_layout();
        const bool on = mmq::built() && strata::settings().is_on("prefill-mmq", true);
        const int64_t layers = lay.native ? (int64_t) lay.fmt.size() : lay.n_layers;
        p.layer.assign((size_t) std::max<int64_t>(layers, 0), 0);
        p.fo.assign(p.layer.size(), 0);
        p.fallback = !on || layers <= 0;
        for (int64_t l = 0; on && l < layers; ++l) {
            const int gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42, dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
            // #420: a tile on every GPU for these shapes (gate+up: 1280 rows, down: N rows), else the FP16 path
            if (!mmq::fits(gt, kFF2) || !mmq::fits(dt, N)) {
                p.fallback = true;
                // the fused path's buffers (Xq, H) exist for it; a chunk it does not take (a small one) keeps the FP16 path
                if (on && lay.native && fused::native_supported(gt, dt, N, kFF)) {
                    p.fo[(size_t) l] = 1;
                    p.any = true;
                }
                continue;
            }
            p.layer[(size_t) l] = 1;
            p.any = true;
            p.gu_max = std::max(p.gu_max, mmq::matrix_bytes(gt, kFF2, N));
            p.d_max = std::max(p.d_max, mmq::matrix_bytes(dt, N, kFF));
        }
        // STRATA_MMQ_DIRECT=1: a native layer's resident experts are read in place when the pointer-table MMQ covers
        // both products, gate/up reads nothing past its matrix, the down over-read fits the slot guard, and the blob
        // is exactly [gate | up | down] in MMQ's matrix sizes (the bytes a gather would copy)
        p.direct.assign(p.layer.size(), 0);
        p.d_over.assign(p.layer.size(), 0);
        if (on && lay.native && mmq::direct_mode() == 1) {
            int64_t nd = 0;
            for (int64_t l = 0; l < layers; ++l) {
                if (!p.layer[(size_t) l]) continue;
                const auto& f = lay.fmt[(size_t) l];
                const int gt = f.gu_type, dt = f.d_type;
                if (!mmq::tab_fits(gt, kFF2) || !mmq::tab_fits(dt, N)) continue;
                if (mmq::overread_bytes(gt, N) != 0 || mmq::overread_bytes(dt, kFF) > mmq::kSlotGuard) continue;
                if (f.up_off != mmq::matrix_bytes(gt, kFF2, N) / 2 || f.down_off != 2 * f.up_off) continue;
                if (mmq::matrix_bytes(dt, N, kFF) != f.bytes - f.down_off) continue;
                p.direct[(size_t) l] = 1;
                p.d_over[(size_t) l] = (uint32_t) mmq::overread_bytes(dt, kFF);
                ++nd;
            }
            std::fprintf(stderr, "strata: prompt MMQ reads resident experts in place (STRATA_MMQ_DIRECT=1): %lld of %lld "
                                 "layers\n", (long long) nd, (long long) layers);
        }
        // the verdict depends only on the layer's formats and the visible GPUs: taken once here, not per chunk
        p.group_sort.assign(p.layer.size(), 0);
        if (on && detail::mmq_group_sort_requested() && !detail::mmq_resident_sort_requested()) {
            int64_t ns = 0;
            for (int64_t l = 0; l < layers; ++l) {
                if (!p.layer[(size_t) l]) continue;
                const int gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42, dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
                p.group_sort[(size_t) l] = mmq::whole_tiles(gt, kFF2, MMQ_GROUP) && mmq::whole_tiles(dt, N, MMQ_GROUP);
                ns += p.group_sort[(size_t) l];
            }
            std::fprintf(stderr, "strata: prompt MMQ sorts the full expert groups (STRATA_MMQ_GROUP_SORT=1): %lld of %lld "
                                 "layers\n", (long long) ns, (long long) layers);
        }
        return p;
    }();
    return plan;
}
// the FP16 buffers (Xs, Hh): only for the FP16 fallback path
inline bool fp16_bufs(const MmqPlan& mp) { return mp.fallback; }
// S23 (opt-in STRATA_HC_UPMIX=1): the hyper-connection read's up projection and gr_mix_r as one kernel (gr_upmix:
// gfx11, and CUDA sm_80+ on chunks of 33+ tokens - there, with CUDA 13.3 on an RTX 5090, cuBLAS's up GEMM sums K in
// the fused kernel's order and the read is the default pair's bits: gr_upmix_parity, STRATA_HC_UPMIX_CHECK);
// STRATA_HC_UPMIX_CHECK=N also runs the default pair on the first N reads and reports the difference of `mixed`
inline int64_t pf_switch_min_t() {   // S23: STRATA_PF_SWITCH_MIN_T=N - the rounding-level prompt switches only on chunks of
    // N or more tokens (shorter prompts keep the default numerics, and their outputs; the switches pay on long ones)
    static const int64_t v = (int64_t) strata::settings().i64_or("pf-switch-min-t", 0);
    return v;
}
// STRATA_PF_TILES: a long chunk's Q6_K and Q8_0 experts in FP16 tiles instead of MMQ
inline bool pf_tiles() {
    static const int asked = strata::settings().tri("pf-tiles");
    return runs_here_as_measured(asked);
}
inline fused::NativeGeom get_native_geometry(const strata::kernels::cpu::NativeFmt& f) {
    return {f.gu_type, f.d_type, f.gu_row, f.d_row, f.up_off, f.down_off, f.n_embd, f.n_ff};
}
// STRATA_PF_NARROW_RESIDUAL: the residual's rows as BF16 (prefill/kernels.hpp), rounded after every half's write.  Its
// kernels take the hyper-connection matrices in BF16, which STRATA_HC_REQ8 does not keep.
inline bool narrow_residual() {
    static const bool has_matrices = !strata::settings().is_on("hc-req8", false);
    static const int asked = strata::settings().tri("pf-narrow-residual");
    return has_matrices && core::get_kernel_geometry().has_hyper_connections() && runs_here_as_measured(asked);
}
inline bool hc_upmix() {
    static const bool v = strata::settings().is_on("hc-upmix", false);
    return v;
}
// CUDA: the fused read only on chunks of 33+ tokens - below that cuBLAS's up GEMM takes another kernel, rounding-level
// apart, so short chunks keep the default pair
inline int64_t hc_upmix_min_t() {
#if defined(__HIPCC__)
    return 0;
#else
    return 33;
#endif
}
// STRATA_PF_GROUP_SCRATCH (on where runs_here_as_measured; else opt-in): on a layout whose every
// layer takes MMQ (no fused experts or tiles, no FP16 fallback or pf_wmma), the
// gate/up output, its SwiGLU and its q8_1 copy (GU, H, Hq) hold one expert group's rows instead of the whole chunk's:
// a group's products read them and are done with them before the next group starts, so the products and the bits are
// the ones of the chunk-sized buffers.  ~84 KB a token less, which lets a bigger chunk fit in the slots the prompt
// path borrows (fewer chunks: every streamed expert crosses PCIe fewer times per token).  A group whose rows pass the
// cap runs as sub-ranges of its experts (one expert holds at most T rows: a token routes to an expert once).
inline bool pf_group_scratch() {
    static const int asked = strata::settings().tri("pf-group-scratch");
    if (asked != 1 && (asked == 0 || !runs_here_as_measured(-1))) return false;
    // decided once, with a line saying why when it stays off (recommend, never force: the switch is ignored, the prompt path is as before)
    static const bool ok = [] {
        const MmqPlan& mp = mmq_plan();
        const char* why = nullptr;
        if (!mp.any || fp16_bufs(mp)) why = "the prompt path runs the FP16 path or pf_wmma here, not MMQ";   // the FP16 path's or pf_wmma's buffers
        else for (char c : mp.layer) if (!c) { why = "a layer does not take MMQ"; break; }
        if (why == nullptr) for (char c : mp.direct) if (c) { why = "STRATA_MMQ_DIRECT is on for a layer (its guard tables are per whole group)"; break; }   // per whole group
        const auto& lay = strata::kernels::cpu::expert_layout();
        for (size_t l = 0; why == nullptr && lay.native && l < lay.fmt.size(); ++l)   // (they take some layers, MMQ the others)
            if (const auto& f = lay.fmt[l]; fused::native_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff))
                why = "a layer takes the fused int8 kernels";
        if (why != nullptr && asked == 1)
            std::fprintf(stderr, "strata prefill: STRATA_PF_GROUP_SCRATCH=1 is ignored: %s%s", why, "\n");
        return why == nullptr;
    }();
    return ok;
}
// the bounds table's int32s: the absolute bounds, one relative table per group and, with STRATA_PF_GROUP_SCRATCH, the
// relative tables of the sub-ranges of the groups that pass the cap (at most one per expert, each with an end entry)
inline size_t bounds_ints(int64_t n_expert) {
    return (size_t) (2 * (n_expert + n_expert / MMQ_GROUP + 2)) + (pf_group_scratch() ? (size_t) (3 * n_expert + 64) : 0);
}
inline strata::kernels::QsaAttnPools pools_of(const strata::kernels::KvHostPools& h, const int32_t* table) {
    strata::kernels::QsaAttnPools p;
    p.k_pool = h.k_pool; p.v_pool = h.v_pool; p.k_q = h.k_q; p.v_q = h.v_q; p.k_scale = h.k_scale; p.v_scale = h.v_scale;
    p.k_q4 = h.k_q4; p.v_q4 = h.v_q4;
    p.page_table = table;
    return p;
}

inline const core::WeightRef* need(const core::LayerView& v, const char* suffix, std::string& err) {
    const core::WeightRef* r = v.get(suffix);
    if (!r) err = v.name(suffix) + " is missing";
    return r;
}
inline bool native_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T,
                        const std::string& name, std::string& err, int64_t ldy = 0, int64_t ldx = 0) {
    if (!w->native_data) { err = "prefill: " + name + " has no native GGUF blocks (run with --model)"; return false; }
    gm.native(X, w->native_type, w->native_data, Y, T, w->ne1, w->ne0, ldy, 0.0f, ldx);
    return true;
}
inline bool bf16_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T,
                      const std::string& name, std::string& err, int64_t ldy = 0, const uint16_t* X_lo = nullptr,
                      int64_t ldx = 0, void* stream = nullptr, bool x_f16 = false) {
    if (w->kind != core::WeightKind::Bf16InF32 || !w->data) { err = "prefill: " + name + " is not a resident BF16 tensor"; return false; }
    const uint16_t* wb = (const uint16_t*) w->data;
    if (w->q8_scale != nullptr) {
        // STRATA_HC_REQ8: the GEMM takes bf16, so the int8 codes are expanded into one reused scratch on this stream
        static uint16_t* scratch = nullptr;
        static int64_t cap = 0;
        if (w->elements > cap) {
            if (scratch)
                strata::core::release_device(scratch);
            if (strata::core::allocate_device((void**) &scratch, (size_t) w->elements * 2,
                {"other", "Device allocations", "Prompt processing"}) != cudaSuccess) {
                scratch = nullptr; cap = 0; err = "prefill: the STRATA_HC_REQ8 scratch"; return false;
            }
            cap = w->elements;
        }
        strata::kernels::hc_q8_to_bf16(w->data, w->q8_scale, scratch, (long long) w->elements, stream);
        wb = scratch;
    }
    gm.bf16(X, wb, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy, 0.0f, ldx, x_f16);
    if (X_lo) gm.bf16(X_lo, wb, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy, 1.0f);
    return true;
}

// STRATA_PREFILL_TIMING=1: the prompt path's GPU time by phase.  Events are recorded on the compute stream in order;
// the time between two consecutive marks is charged to the phase of the first, so a gap where the GPU waits (for the
// host's expert grouping, or for an expert's copy) lands on the phase that was waiting.  Events are reused: the marks
// are folded at every MoE layer's host sync, after which all of them have completed.
enum PfPhase { kPfStart, kPfHc, kPfGdn, kPfQsa, kPfQsaIdx, kPfQsaSel, kPfQsaAttn, kPfRouter, kPfHostGroup, kPfGather,
               kPfWaitCopy, kPfDequant, kPfGemmGU, kPfGemmD, kPfCombine, kPfPle, kPfKvStage, kPfGdnConv, kPfGdnRec, kPfGdnOut, kPfHcWrite,
               kPfHcDown, kPfHcUp, kPfHcInj, kPfHcMix, kPfQsaIdxG, kPfQsaPrep,
               kPfCount };
inline const char* const kPfNames[kPfCount] = {"embed+steps", "hc read", "gdn", "qsa proj", "qsa indexer", "qsa select",
                                        "qsa attn", "router+shared", "host grouping", "gather", "wait copy", "dequant",
                                        "gemm gate/up", "gemm down", "combine", "ple", "kv stage", "gdn conv+gates",
                                        "gdn recurrence", "gdn out proj", "hc write", "hc read: down+silu", "hc read: up", "hc read: inject", "hc read: mix", "qsa: indexer gemms", "qsa: norm/rope/kv append/q prep"};
// The MoE buffers that MMQ, the fused kernels and the tiles share, in elements: GU, H and Dm in floats, Xq and Hq in
// bytes.
struct MoeBufs { size_t gu, h, xq, hq, dm; };
// Whose needs they have for a chunk's full size: the fused kernels and the tiles need less than MMQ.
enum class MoeLayout { Mmq, Fused, Tiles };
struct PfTimer {
    bool on = strata::settings().is_on("prefill-timing", false);
    std::vector<cudaEvent_t> ev;
    std::vector<int> ph;
    size_t used = 0;
    double ms[kPfCount] = {};
    void mark(int phase, cudaStream_t s) {
        if (!on) return;
        // a mark in the phase already running adds nothing to the totals (the gaps are charged to the earlier mark's
        // phase either way), but every event record is a submission of its own under WDDM (~80 us on a 6900 XT,
        // Windows 11): compute() marks "dequant" once per expert, which put ~16 records per MMQ group on the stream
        // and charged the launch gaps they made to "dequant".  The same totals, a fraction of the records.
        if (strata::prefill::timer_mark_repeats(ph.data(), used, phase)) return;
        if (used == ev.size()) {
            cudaEvent_t e = nullptr;
            gpu::create_event(&e);
            ev.push_back(e);
            ph.push_back(0);
        }
        ph[used] = phase;
        gpu::record_event(ev[used], s);
        ++used;
    }
    // every recorded mark has completed (the stream was synchronized): charge the gaps, keep the last mark
    void fold() {
        if (!on || used < 2) return;
        for (size_t i = 0; i + 1 < used; ++i) {
            float t = 0.0f;
            if (gpu::get_elapsed_time(&t, ev[i], ev[i + 1]) == cudaSuccess) ms[ph[i]] += t;
        }
        std::swap(ev[0], ev[used - 1]);
        std::swap(ph[0], ph[used - 1]);
        used = 1;
    }
    ~PfTimer() {
        for (cudaEvent_t e : ev) gpu::destroy_event(e);
    }
};

inline int lm_env_choice() {   // STRATA_PREFILL_LAYER_MAJOR as a Settings::tri choice; the rule for unset is strata::prefill_layer_major_default
    static const int c = strata::settings().tri("prefill-layer-major");
    return c;
}
inline bool lm_env_explicit() { return lm_env_choice() >= 0; }
// the super-chunk target when the walk is on by default and STRATA_PREFILL_LM_TOKENS is not set: the size measured (2x RTX A4000, 32K prompts)
inline constexpr int64_t kLmDefaultOnTokens = 32768;
}  // namespace detail
using namespace detail;

/// The fewest tokens of a chunk whose layers are worth pacing (StreamPacer): fewer take a fraction of a second in all.
inline constexpr int64_t kPacedTokens = 1024;

struct Prefill::Impl {
    const core::WeightTable* wt = nullptr;
    const core::ModelGeometry* g = nullptr;
    ModelSizes sizes{};   // the compiled shape's (init); `g` is the model file's, which a pruned model differs from
    core::SessionState* ss = nullptr;
    core::ExpertSource* src = nullptr;
    const core::ExpertCache* cache = nullptr;
    const int32_t* host_res = nullptr;
    int64_t T = 0, T_max = 0;
    bool borrowed = false, borrow_spill = false;
    cudaStream_t cs = nullptr, copy = nullptr;
    gpu::StreamPacer pacer;   // on cs, in chunks of at least kPacedTokens
    Gemm gemm;
    std::vector<void*> owned;
    // chunk buffers
    float *emb = nullptr, *R = nullptr, *xn = nullptr, *lo = nullptr, *gated = nullptr, *inj = nullptr;
    float* grs = nullptr;                    // F-1: the hyper-connection read's row scales (T x 4)

    uint16_t* narrow = nullptr;              // room for the residual's rows in BF16, or null (kernels.hpp, "narrow residual")
    uint16_t *xn16 = nullptr, *lo16 = nullptr;
    float* mixed = nullptr;
    uint16_t *mixed_bf = nullptr, *mixed_h = nullptr;
    bool f16_io = false;   // HIP, STRATA_HIP_PROMPT_F16=1: this stage's 16-bit GEMMs run FP16 in and out (set in init)
    bool xn_f16 = false;   // Turing, BF16 on FP16 tensor cores: xn16 written as the FP16 values the GEMM would convert
    uint16_t *xn16_lo = nullptr, *lo16_lo = nullptr, *mixed_bf_lo = nullptr;   // bf16x2(): the BF16 GEMMs' low parts
    float* bo = nullptr;
    // GDN
    float *qkv = nullptr, *z = nullptr, *ab = nullptr, *gate = nullptr, *beta = nullptr, *hbuf = nullptr, *y = nullptr;
    uint16_t* y_h = nullptr;
    // QSA
    float *Kc = nullptr, *Vc = nullptr, *Qf = nullptr, *q = nullptr, *idx_raw = nullptr, *q_idx = nullptr, *attn = nullptr;
    uint16_t* attn_h = nullptr;
    int32_t* steps_dev = nullptr;
    std::vector<int32_t> steps_host;
    PinnedUpload steps_up;
    int32_t* sel_ids = nullptr;
    float* sel_scores = nullptr;          // [sel_batch, max_blocks]
    int64_t sel_batch = 256, max_blocks = 0;
    float* attn_scratch = nullptr;
    int64_t attn_batch = 32, cap = 0;
    // MoE
    float *logits = nullptr, *w = nullptr, *GU = nullptr, *Dm = nullptr, *sgate = nullptr, *sup = nullptr,
          *shared = nullptr, *sg = nullptr;
    int32_t *ids = nullptr, *slot_dev = nullptr, *src_dev = nullptr;
    uint16_t *Xs = nullptr, *Hh = nullptr, *sh_h = nullptr;
    float* Xr = nullptr;   // APR: Hadamard-rotated copy of `mixed` for the MMQ path
    // step 2b (MMQ): the activations quantized per layer, H in FP32 and its group's quantized rows, the identity
    // row map, the group bounds, the group buffers of gathered experts
    void *Xq = nullptr, *Hq = nullptr;
    float* H = nullptr;
    int32_t *ids_identity = nullptr, *bounds_dev = nullptr;
    uint8_t *grp_gu = nullptr, *grp_d = nullptr;
    float *Xscale = nullptr, *Hscale = nullptr, *grp_tail = nullptr;   // NVFP4: activation scales, expert tails
    float* row_sd = nullptr;          // NVFP4 in MMQ: each Dm row's s_down, applied by the combine as it reads the row
    std::vector<int32_t> bounds_host;
    // STRATA_PF_GROUP_SCRATCH: per group, its first entry in sub (-1: the group fits the scratch); a sub-range is
    // experts [a, b) of `order` and the offset of its relative bounds in bounds_host / bounds_dev
    struct SubRange { int32_t a, b, rel; };
    std::vector<int32_t> sub_first;
    std::vector<SubRange> sub;
    int64_t group_cap = 0;
    std::unique_ptr<mmq::Context> mmq_ctx;
    std::vector<int32_t> ids_host, slot_host, src_host, cnt, off;
    // set_cpu_pool: a small chunk's CPU experts. The layer's MoE input (T x N, from `mixed`), the rows the pool writes
    // (Dm's tail, in Dm's row order), ones for row_sd (the CPU's rows carry s_down already), all pinned; and the
    // pool's per-token activations and jobs.
    float *cpu_x = nullptr, *cpu_rows = nullptr, *cpu_ones = nullptr;
    size_t cpu_x_n = 0, cpu_rows_n = 0, cpu_ones_n = 0;
    // cpu_x's download, on its own stream so that the routing sync does not wait for it (the CPU's thread does)
    cudaStream_t cpu_x_stream = nullptr;
    cudaEvent_t cpu_x_ready = nullptr, cpu_x_done = nullptr;
    /// Makes `p` a pinned buffer of at least `want` floats (`n`: its size), keeping one that is big enough; false,
    /// with `p` null, when the host cannot give it.
    static bool pin_floats(float*& p, size_t& n, size_t want) {
        if (p != nullptr && n >= want)
            return true;
        if (p != nullptr)
            strata::core::release_host(p);
        p = nullptr;
        n = 0;
        if (strata::core::allocate_host((void**) &p, want * sizeof(float), cudaHostAllocDefault,
                                        {"other", "Device allocations", "Prompt processing"}) != cudaSuccess) {
            (void) cudaGetLastError();
            p = nullptr;
            return false;
        }
        n = want;
        return true;
    }
    /// Makes cpu_ones hold at least `rows` ones.
    bool pin_ones(size_t rows) {
        const bool had = cpu_ones_n >= rows;
        if (!pin_floats(cpu_ones, cpu_ones_n, rows))
            return false;
        if (!had)
            std::fill(cpu_ones, cpu_ones + cpu_ones_n, 1.0f);
        return true;
    }
    bool cpu_dead = false;   // a pinned buffer of the share could not be had (host memory is short): the GPU does it all
    std::vector<uint8_t> cpu_nact;
    std::vector<kernels::cpu::ActQ> cpu_actq;   // a Q2_0 layer's activations (the pool's Q2_0 kernels read ActQ)
    std::vector<kernels::cpu::ExpertJobMulti> cpu_jobs;
    // the measured share: running means of the CPU's ms per expert and the GPU's per streamed expert, and the share
    // they balance at (cpu_share_env)
    double cpu_c_ms = 0, cpu_g_ms = 0, cpu_share_now = 0.5;
    core::cpu_share::PriceBook prices;   // the `cost` rule's (share_by_cost)
    cudaEvent_t cpu_ev[2] = {};   // the GPU's expert work of the last CPU-sharing layer, read once the stream is done
    bool cpu_pend = false;
    double pend_cpu_ms = 0, pend_start_ms = 0, pend_blob = 0;   // pend_start_ms: pend_cpu_ms's part before the experts
    int64_t pend_n_cpu = 0, pend_n_gpu = 0, pend_rows = 0, pend_tokens = 0;
    core::cpu_share::Pick pend_pick;
    // ... and whether sharing pays at all (auto): an eligible layer's wall time per non-resident expert, from before
    // its routing sync to its combine (CUDA events, two sets: a layer's start is recorded before the last one's is
    // read); two adjacent layers of the two arms give a ratio (with / without), and the median of the last
    // CPU_RATIOS decides.  Layers differ up to 8x in that cost, the same in every run, which is why adjacent layers
    // are compared rather than a running mean per arm.
    static constexpr int CPU_RATIOS = 5;
    int64_t cpu_layers = 0;   // the eligible layers so far (the arms' schedule)
    int64_t cpu_first_l = -1;   // the model's first eligible layer: 2x the others' cost in both arms, never read
    cudaEvent_t cpu_wall[4] = {};
    int pend_wall = 0, pend_set = 0, pend_l = 0;   // pend_wall 1: the last eligible layer ran without the share, 2: with
    int64_t pend_wall_n = 0;
    int last_arm = 0, last_l = 0;
    double last_w = 0;
    double cpu_ratio[CPU_RATIOS] = {};
    int cpu_nratio = 0;
    bool cpu_gate = false;   // the median ratio is below 1: the layers that share are the cheaper ones
    // The grouping tables in mapped pinned memory, [ids | slot | src] of T_max * K each, then the MMQ bounds: kernels
    // read and write them in place.  A cudaMemcpyAsync of them queues behind the expert blobs the copy stream already
    // holds (up to `ring` of them, ~70 us each), and the GPU idles meanwhile - measured 4.2 s of a 128K prompt's
    // 70 s at the default ring, 0.7 s with a 16-slot one.  STRATA_GROUP_COPY=1: the copies (the A/B arm).
    int32_t* grp_host = nullptr;
    int32_t* grp_dev = nullptr;          // its device alias
    size_t grp_n = 0, grp_tk = 0;        // int32s allocated; T_max * K (the offset of slot, and of src past it)
    uint16_t* dq_gu[DQ] = {};
    uint16_t* dq_d[DQ] = {};
    uint8_t* stage_dev[RING_MAX] = {};
    int ring = STAGE;                        // the slots of this layout's ring (ring_slots)
    // THE PROMPT ROOM's resolved counts for this layout (carve): the rule's ring, the room's first slot (past the
    // staging buffers this layout holds), and the lender's slots on top of them.  `ring` is `room_at` + `room` while
    // a roomed prompt runs and `rule` alone otherwise (set_ring_room_active).
    int ring_rule = 0, ring_room = 0, ring_room_at = 0;
    // unless Mmq, a layer that runs MMQ or the FP16 path may write only stream_all_min() - 1 tokens' rows into this
    // layout's MoE buffers; get_moe_layout() keeps the two in step (#583, #954)
    MoeLayout moe_layout = MoeLayout::Mmq;
    size_t gated_room = 0;   // floats of `gated`
    std::unique_ptr<Stager> stager;          // the unpinned experts' host copies (step 4)
    std::unique_ptr<PrefillWarmer> warmer;   // STRATA_PREFILL_WARM=1: the per-layer walk's page warming
    std::vector<std::vector<int64_t>> warm_prev;   // per layer: the file-tier experts of the previous chunk
    cudaEvent_t copied[RING_MAX] = {}, used[RING_MAX] = {};
    bool stage_live[RING_MAX] = {};
    // the event that releases each ring slot: its own `used`, or - when an MMQ group is gathered in one launch - the
    // `used` of the last slot gathered with it, recorded once for all of them (a later record only waits longer)
    int used_of[RING_MAX] = {};
    // PLE
    float* ple_emb = nullptr;
    std::vector<float> ple_pageable[2];      // the fallback when no more RAM can be pinned
    float* ple_emb_host[2] = {};             // pinned, double-buffered: the next chunk's rows are read while this
    cudaEvent_t ple_copied[2] = {};          // one runs; the event marks that buffer's upload done
    std::vector<uint32_t> ple_rows[2];
    bool ple_compact[2] = {false, false};    // STRATA_PLE_COMPACT: the pinned buffer holds raw IQ4_NL rows
    uint8_t* ple_raw_dev = nullptr;          // their device copy (the chunk's 16 rows a token)
    cudaStream_t ple_copy = nullptr;         // STRATA_PLE_COPY_STREAM: the raw rows' upload stream (null: on cs)
    cudaEvent_t ple_raw_free = nullptr;      // cs has dequantized ple_raw_dev: the next chunk's upload may overwrite it
    float* ple_norm = nullptr;
    uint8_t* region = nullptr;               // the attention/MoE scratch region (idle while the PLE block runs)
    uint64_t region_bytes = 0;
    PrefillStats* stats = nullptr;
    // KV streaming: one layer's whole K/V, staged from the host copy per layer and chunk (identity layout)
    strata::kernels::KvHostPools stage;
    int32_t* ident_table = nullptr;
    cudaStream_t kv_copy = nullptr;
    cudaEvent_t kv_released = nullptr, kv_ready = nullptr;
    // layer split: the device, and the hand-off to the next stage (two pinned chunk buffers, used in turn)
    int device = -1;
    float* hand[2] = {};
    // STRATA_HANDOFF_PIPE: per hand-off buffer, "the chunk's work is done" and one "landed" event per piece
    int hand_pieces = 0;
    cudaEvent_t hand_done[2] = {};
    cudaEvent_t hand_ev[2][kHandPiecesMax] = {};
    std::unique_ptr<HandWorker> hand_worker;   // STRATA_HANDOFF_PIPE: the next stage's chunks' thread (lazily)
    // C-4: the chunk's token ids on the device, for one batched embedding gather
    int32_t* tok_dev = nullptr;
    std::vector<int32_t> tok_host;
    PinnedUpload tok_up;
    core::PinnedRing up_ring;                // #1996: every other upload of the prompt path whose host side is pageable
    // APR (prism.hadamard): per layer, this device's copies of the gate/up (n_embd) and down (n_ff) sign vectors
    // (nullptr: identity signs or not folded), resolved once in init so a prompt chunk reads a pointer
    std::vector<const float*> had_sx, had_sh;
    // layer-major prefill (STRATA_PREFILL_LAYER_MAJOR=1): a super-chunk's state between a layer's attention halves
    // and its experts - device buffers per prompt (lm_prepare / lm_release), pinned host buffers kept
    struct LmBufs {
        int64_t S = 0;                       // tokens of a super-chunk (0: not allocated)
        bool r_dev = false;                  // its residual rows in VRAM (else R_host, copied per sub-chunk)
        void* dev = nullptr;                 // the one device allocation the pointers below are carved from
        float *mixed = nullptr, *acc = nullptr, *inj = nullptr, *R = nullptr, *w = nullptr;
        uint16_t* mixed_h = nullptr;         // the FFN half's FP16 rows (the FP16 path's inputs, port 2026-10-24)
        int32_t *ids = nullptr, *tab = nullptr;
        size_t tab_n = 0;
        float* R_host = nullptr;
        size_t R_host_n = 0;
        int32_t* tab_host = nullptr;
        size_t tab_host_n = 0;
        int32_t* idsw_host = nullptr;
        size_t idsw_host_n = 0;
        int64_t free_mib = 0;                // VRAM free when the buffers were sized (the log line)
        // host mode: the residual rows of two sub-chunks on the device in turn (the chunk's R and R2), so the copy
        // stream uploads the next one and downloads the last one while the compute stream works on this one
        float* R2 = nullptr;
        cudaEvent_t ev_in[2] = {}, ev_done[2] = {}, ev_out[2] = {};
    } lm;

    /// The residual read of one half of layer `layer` for a model without hyper-connections (they have their own read
    /// in the drivers): the seam's norm of the T rows of R into `mixed`, then the 16-bit images the half's GEMMs read.
    bool read_plain_residual(int64_t layer, int half, int64_t T, cudaStream_t stream, std::string& err) {
        core::ResidualWeights rw;
        const core::ResidualHalf h = half == 0 ? core::ResidualHalf::Mixer : core::ResidualHalf::Moe;
        if (!core::find_residual_weights(*wt, *g, layer, h, stream, rw, err)) return false;
        core::residual_read_rows(*g, rw, R, T, {}, mixed, nullptr, stream);
        if (mixed_bf) to_bf16(mixed, mixed_bf, T * sizes.N, stream, mixed_bf_lo);
        if (mixed_h) to_f16(mixed, mixed_h, T * sizes.N, stream);
        return true;
    }
    /// The residual write of a half's T output rows `bo` into R: the prompt path's own hyper-connection write (its
    /// arithmetic, through `inj`), or the seam's.
    void write_residual(const float* bo, int64_t T, cudaStream_t stream) {
        if (g->has_hyper_connections())
            gr_write(R, bo, inj, sizes.HC, T, stream);
        else
            core::residual_write_rows(*g, R, bo, inj, T, stream);
    }
    /// Queues one streamed expert's upload into ring slot `sl` on the copy stream, behind the release of the slot's
    /// previous content, and records the slot's `copied` event. Returns true for a direct DMA (see upload_expert).
    /// The caller must observe the consumer's release publication before reusing a slot; only the issuer writes
    /// stage_live. This method does not synchronize host threads.
    bool upload_to_slot(int sl, const uint8_t* blob, int job, size_t bytes) {
        if (stage_live[sl])
            gpu::queue_wait_for_event(copy, used[used_of[sl]], 0);
        const bool direct = upload_expert(sl, blob, job, bytes);
        gpu::record_event(copied[sl], copy);
        stage_live[sl] = true;
        return direct;
    }
    /// Queues the copy of an expert's `bytes` into ring slot `sl`: a DMA straight from the page-locked `blob` when
    /// `job` < 0 (returns true), else from the stager's buffer once its host copy of `job` is done (waits for it).
    /// The slot's release wait and copied event are the caller's (upload_to_slot, or the threaded issuer's own).
    bool upload_expert(int sl, const uint8_t* blob, int job, size_t bytes) {
        if (job >= 0)
            blob = stager->wait(job);
        gpu::copy_async(stage_dev[sl], blob, bytes, cudaMemcpyHostToDevice, copy);
        if (job >= 0)
            stager->issued_one(job, copy);
        core::count_gpu_traffic(device, bytes, 0, 1);
        return job < 0;
    }
    /// Queues an unpinned expert for the prefill walks and returns its job index.
    /// Transient blobs are copied by the source. With copy_missing, the source also copies blobs without a stable
    /// pointer (an unmapped file on Windows); otherwise those return -1 without adding a job.
    int stage_job(std::vector<Stager::Job>& js, int64_t l, int32_t e, size_t bytes, bool copy_missing) const {
        const bool transient = src->transient(l, e);
        const uint8_t* b = transient ? nullptr : src->blob_stable(l, e);
        if (b == nullptr && !transient && !copy_missing)
            return -1;
        js.push_back(b ? Stager::Job{b, bytes} : Stager::Job{nullptr, bytes, src, (int32_t) l, e});
        return (int) js.size() - 1;
    }

    struct HcReadOpts {
        int64_t ldx = 0;
        bool xf16 = false;
        bool allow_upmix = false;
        bool detail_marks = false;
        uint16_t* narrow = nullptr;   ///< the residual's rows where they are BF16 (`Impl::narrow`), else null: they are R
    };

    struct QsaStageOpts {
        int64_t ld_a = 0;
        bool allow_two_pass = false;
        bool log_fusion_once = false;
        bool detail_marks = false;
        int64_t* kv_pending = nullptr;
        int64_t kv_qsa_index = -1;
        std::function<void(const char*, int64_t)> pf_step;
    };

    /// A place in a chunk where a restore point takes a copy of a part of the running state: after the chunk's first
    /// `rows` rows, to `offset` in `to`.
    struct PointCopy {
        int64_t rows = 0;
        std::vector<uint8_t>* to = nullptr;
        size_t offset = 0;
    };
    /// One part's copies in a chunk, in the order of their rows (none, mostly).
    using PointCopies = std::vector<PointCopy>;
    std::unique_ptr<StateCopier> state_copier;   // (made for the first restore point inside a chunk)
    /// A piece of device memory: where, and its bytes.
    using StateRegion = std::pair<const void*, size_t>;
    /// Runs `advance(first, count)`, which moves the running state in `state` past that many of the chunk's rows, over
    /// all `T` rows, in spans that end at `copies`, and there copies `state`'s regions, one after the other.
    bool advance_with_copies(int64_t T, const PointCopies& copies, const std::vector<StateRegion>& state,
                             const std::function<bool(int64_t first, int64_t count)>& advance, std::string& err);

    /// Queues one of those copies.
    bool copy_state_to(const PointCopy& copy, const std::vector<StateRegion>& state);
    /// Gets a QSA layer's indexer state: its tail, dead key and block position.
    static std::vector<StateRegion> get_indexer_state(const core::QsaState& st, const strata::kernels::QsaShapes& s) {
        const size_t key_bytes = (size_t) s.idx_dim * sizeof(float);
        return {{st.idx_tail, (size_t) (s.idx_block - 1) * key_bytes}, {st.idx_dead, key_bytes},
                {st.idx_block_pos, sizeof(int32_t)}};
    }
    bool run_ple_block(const strata::kernels::PleWeights& pw, float* ple_hist, void* ple_scratch, int64_t T,
                       bool ple_batch, const PointCopies& copies, PfTimer& pt, double& ms_ple, std::string& err);
    bool write_read_narrow(uint16_t* rows, const float* bo, const core::LayerView& v, int half, int64_t T,
                           std::string& err);
    bool run_hc_read(const core::LayerView& v, int64_t layer, int half, int64_t T, bool& normed,
                     const HcReadOpts& opts, PfTimer& pt, std::string& err);
    bool run_gdn_layer(const core::LayerView& v, float* state, int64_t T, int64_t ld_y,
                       const PointCopies& copies, PfTimer& pt, std::string& err);
    /// `tails`: where the indexer's tail, dead key and block position go, one after the other.
    bool run_qsa_layer(const core::LayerView& v, const core::QsaState& st, const strata::kernels::QsaShapes& s,
                       int64_t layer, int64_t p0, int64_t T, const QsaStageOpts& opts, const PointCopies& tails,
                       PfTimer& pt, std::string& err);
    bool run_shared_expert(const core::LayerView& v, const core::WeightRef* wgi, const core::WeightRef* wsg,
                           const core::WeightRef* wsu, const core::WeightRef* wsd, int64_t T, std::string& err);
};
}  // namespace strata::prefill
