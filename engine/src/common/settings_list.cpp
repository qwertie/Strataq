// src/common/settings_list.cpp - every setting the engines read, kept by hand: its name, kind, owner, status and what it
// does, then the other names of settings and engine options. A setting `name` is also the
// command-line option --name and the environment variable STRATA_NAME (include/strata/base/settings.hpp,
// get_variable_name); the command line wins. A setting's default is chosen where it is read; the doc describes it.
// tools/source-rules/settings-list.test.ts checks the list against the code.
#include "strata/common/settings_list.hpp"

#include "strata/base/settings.hpp"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <map>
#include <string>
#include <vector>

namespace strata {

namespace {

using enum SettingKind;
using enum SettingOwner;
using enum SettingStatus;

constexpr SettingInfo kSettings[] = {
    // ---- Shared code
    {"amd-community-tuning", Switch, Shared, Default,
     "Applies the AMD community tuning changes. On by default; 0 or N turns them all off."},
    {"argmax-multi", Switch, Shared, Rollback,
     "On sm_90+, picks the greedy token with a cluster of blocks. On by default; 0 uses one block."},
    {"b6-mmvq-rows", Int, Shared, Default,
     "Sets the row mode of the B6 quantized matrix-vector kernel. The per-card defaults set 1 on sm_86."},
    {"bf16-tc", Int, Shared, Default,
     "Chooses the BF16 GEMM path: 0 cuBLAS, 1 via FP16 tensor cores, 2 via FP32. On by default for 7.x cards."},
    {"commit-growth", Switch, Shared, Experimental,
     "Windows: counts the page file's growth room as available memory. On by default; 0 ignores it."},
    {"cpu-ymm", Switch, Shared, Rollback,
     "Uses the 256-bit CPU expert kernel instead of the AVX-512 one. Off by default; 1 turns it on."},
    {"dbg-nan", Switch, Shared, Debug,
     "Reports the first non-finite value found in GEMM outputs and the head; syncs every GEMM. Off by default."},
    {"dequant-wide", Switch, Shared, Rollback,
     "Uses the wide BF16 dequant kernels. On by default for sm_80; 0 turns them off, 1 on elsewhere."},
    {"df-pdl", Int, Shared, Default,
     "Sets programmatic dependent launch in window graphs: 0 off, 1 or 2 on. Unset: on for sm_120 cards."},
    {"dispatch-report", Text, Shared, Debug, "Writes the kernel dispatch statistics as JSON to this file at exit."},
    {"dispatch-stats", Switch, Shared, Debug,
     "Counts kernel dispatches for the report. On by default; 0 turns the counting off."},
    {"dma-batch", Int, Shared, OptIn,
     "Sets batched DMA copies: 0 off, 1 or 2 on. The default comes from the call site (0)."},
    {"ds4-read-split", Int, Shared, Experimental,
     "Splits a direct read of 2 MB or more into this many overlapped reads (1 to 16). Default 1."},
    {"ds4-restore-tail-auto", Switch, Shared, Experimental,
     "Leaves out the tail restore point when reading its tokens again costs less. On by default; 0 keeps it."},
    {"ds4-timer-ms", Int, Shared, Experimental,
     "Windows only: sets the system timer resolution to this many ms while running. Default 0 (off)."},
    {"ds4-win-direct", Switch, Shared, Rollback,
     "Windows: reads expert files unbuffered and overlapped. On by default; 0 uses buffered reads."},
    {"emulate-cc", Int, Shared, Debug,
     "Makes the engine act as if the GPU had this compute capability (75 to 119, as 86 for 8.6). 0 is off."},
    {"exp-mode", Int, Shared, OptIn,
     "Picks the expert kernel mode by number (for example 8 on sm_75). Unset: the card's default."},
    {"expdec", Switch, Shared, Default,
     "Uses the expert decode kernels for gate/up. The per-card defaults turn it on for gfx12."},
    {"expdec-d20", Int, Shared, Experimental,
     "Also uses the expert decode kernel for the IQ4_NL down rows. Default 0; it showed no gain."},
    {"expdec-down", Switch, Shared, Default,
     "Also uses the expert decode kernel for the down rows. The per-card defaults turn it on for gfx12."},
    {"expdec-dr", Int, Shared, Default, "Sets down rows per lane in the expert decode kernel: 1, 2 or 4. Default 4."},
    {"expdec-drb", Int, Shared, Experimental,
     "Sets down rows per block in the expert decode kernel. Default 0 (automatic)."},
    {"expdec-minb", Int, Shared, Experimental,
     "Sets the minimum blocks per multiprocessor for the gate/up decode kernel: 2 or 4. Built-in default."},
    {"expdec-minblk", Int, Shared, Experimental,
     "Sets the block count that automatic rows-per-block tries to keep. Default 800."},
    {"expdec-r", Int, Shared, Default, "Sets gate/up rows per lane in the expert decode kernel: 1 or 2. Default 1."},
    {"expdec-rb", Int, Shared, Experimental,
     "Sets gate/up rows per block in the expert decode kernel. Default 0 (automatic)."},
    {"expert-v2", Switch, Shared, Default,
     "Uses the S26 expert kernels for IQ3_S gate/up. The per-card defaults turn it on for gfx1151."},
    {"expert-v2k", Switch, Shared, OptIn,
     "Uses the V2 K-quant expert kernels. On for gfx12 and Windows gfx1151; 1 turns it on elsewhere, 0 off."},
    {"force-avx2", Switch, Shared, Experimental,
     "Makes the CPU expert kernels act as if there were no AVX-512. Off by default."},
    {"force-isa", Text, Shared, Experimental,
     "Caps the CPU instruction level the engine's own dispatch uses, as for an older CPU (tests)."},
    {"gdn-chunked", Int, Shared, Default,
     "Sets the chunked GDN prompt scan: 1 on, 0 off. The per-card defaults turn it on for gfx12 on Linux."},
    {"gfx1151-defaults", Switch, Shared, Rollback,
     "Turns the gfx1151 default switch set on. On by default; 0 returns to the earlier behaviour."},
    {"gfx1151-exp8", Switch, Shared, Experimental, "Uses expert mode 8 on gfx1151. On by default; 0 turns it off."},
    {"gfx12-defaults", Switch, Shared, Rollback,
     "Turns the gfx1200/gfx1201 default switch set on. On by default; 0 returns to the earlier behaviour."},
    {"gpu-experts-only", Switch, Shared, OptIn,
     "Paged engines: the GPUs compute every routed expert, those their pools lack from the RAM pool's copies; "
     "for app/scripts/model-parity.ts' gpu_stream. Off by default."},
    {"grouped-v1", Switch, Shared, Experimental, "Uses the first-version grouped expert kernels. Off by default."},
    {"gu-swiglu", Switch, Shared, Default,
     "Uses the 16-lane gate/up SwiGLU path. On for compute capability 12.0 and sm_86 defaults; 0 turns it off."},
    {"hip-prompt-f16", Switch, Shared, OptIn,
     "Runs the prompt's 16-bit GEMMs in FP16 on HIP (about 2x faster on gfx103x, not bit-identical). Off."},
    {"hip-router-fast", Switch, Shared, Experimental,
     "gfx906 only: uses the faster router top-k kernel. Off by default there."},
    {"hip-router-old", Switch, Shared, Rollback, "Uses the older router top-k kernel on HIP. Off by default."},
    {"hip-swiglu-fused", Switch, Shared, Experimental,
     "gfx906 only: uses the one-pass SwiGLU kernel. Off by default there."},
    {"hip-vmm", Switch, Shared, Default,
     "Uses HIP virtual memory management where the device supports it. On by default; 0 turns it off."},
    {"hipblaslt-table", Text, Shared, Default,
     "Chooses the hipBLASLt tuning table: on, off or auto. Found automatically on gfx1151."},
    {"hipblaslt-tuning", Text, Shared, OptIn, "Names the hipBLASLt tuning table file to use."},
    {"hipblaslt-verbose", Switch, Shared, Debug,
     "Prints hipBLASLt algorithm choices and a launch and fallback summary. Off by default."},
    {"igpu-defaults", Switch, Shared, Rollback,
     "Turns on the integrated GPU defaults (gfx1103, gfx1150, gfx1151). On by default; 0 turns them off."},
    {"igpu-prompt-set", Switch, Shared, Rollback,
     "Turns the matrix-core prompt set on or off for integrated GPUs. On for gfx1151 on Windows."},
    {"il-pad", Int, Shared, Rollback,
     "Pads IQ4_XS 5 columns to 6 in the interleaved kernel. On by default; 0 turns it off."},
    {"inject-fatal", Int, Shared, Debug,
     "Test hook: makes the Nth fatal-check call end the engine with a real GPU fatal error text. 0 is off."},
    {"inject-fatal-once", Text, Shared, Debug,
     "Names a file so inject-fatal fires once across restarts; no injection while the file exists."},
    {"io-threads", Int, Shared, Default,
     "Sets how many threads issue expert-file reads (1 to 64); larger values give no gain."},
    {"iq-gather", Switch, Shared, Experimental,
     "Turns the AVX-512 gather for IQ grid lookups on or off; on by default only where gathers are fast."},
    {"iq-mt-min", Int, Shared, Rollback,
     "Sets the fewest tokens for the multi-token CPU expert rows that take ggml's activations (IQ4_NL down rows "
     "on AVX2, the AVX1 i-quant rows); 1 uses them always, so output ignores drafting. Default 2."},
    {"iq-prefetch", Int, Shared, Default,
     "Sets the CPU prefetch distance in bytes for IQ expert rows; 0 turns it off. Default 2048."},
    {"iq-stage-grid", Switch, Shared, Default,
     "Stages the IQ codebook tables in shared memory on the GPU. On by default; 0 turns it off."},
    {"iq256-gather", Switch, Shared, Experimental,
     "Forces the AVX2 IQ3_S grid gather on (1) or off (0); unset lets the CPU check decide."},
    {"iq4-w4a8", Int, Shared, OptIn,
     "Turns on the int8 W4A8 kernel for IQ4 prompt experts (1 or 2 picks the config); off by default."},
    {"kq-split", Switch, Shared, Experimental,
     "Uses the decode-once multi-column kernels for K-quant and Q8_0 formats on the GPU; off by default."},
    {"lane-timeline", Text, Shared, Debug,
     "Appends one line per CPU-expert lane request to the file named by the value: when each step of it started "
     "and ended, per pool thread. Off by default."},
    {"lookup-chain-fixed", Switch, Shared, Experimental,
     "Always appends the lookup-chain tokens to the verify window, skipping the policy gate. Off by default."},
    {"measure-memory", Switch, Shared, OptIn,
     "Measures the read speed of the RAM and of each GPU's memory at start and prints them (the benchmark script "
     "reads them). Off by default."},
    {"mmq-direct", Int, Shared, OptIn,
     "Reads converted expert slots in place for the prompt MMQ (1 or 2 picks the mode); needs the MMQ build."},
    {"mmq-kq", Switch, Shared, Default,
     "Turns on the MMQ prompt path for K-quant experts. The per-card defaults set it for NVIDIA cc 8 and up."},
    {"mmvf-check", Switch, Shared, Debug,
     "Makes the bf16 mmvf fast path also run the plain loop and report differing accumulators. Off by default."},
    {"mmvf-rows", Switch, Shared, Default,
     "Uses the multi-row bf16 mmvf kernel for 2 to 8 tokens. The per-card defaults turn it on for gfx1151."},
    {"mmvq-il-120", Switch, Shared, Default,
     "Gives big sm_120 cards their own interleaved-mmvq row table. On by default; 0 uses the shared table."},
    {"mmvq-il-89", Switch, Shared, Rollback,
     "Gives sm_89 (Ada) cards their own interleaved-mmvq row table. On by default; 0 uses the shared table."},
    {"mmvq-il-q3k", Switch, Shared, Default,
     "Uses the interleaved mmvq rows for Q3_K. On by default; 0 keeps the older kernels."},
    {"mmvq-il-rows", Text, Shared, OptIn,
     "Overrides the interleaved mmvq row table with entries type:ncols:r0,r1,r2,r3,r4 split by semicolons. "
     "The five numbers are row classes below 2048, 4096, 8192, 12288 and above; each is 0, 1, 2 or 4."},
    {"mmvq-il-sm80", Switch, Shared, Rollback,
     "Gives sm_80 cards their own interleaved-mmvq row table. On by default; 0 uses the shared table."},
    {"mmvq-il-t1", Switch, Shared, Default,
     "Uses the one-column interleaved mmvq rows. On by default; 0 turns them off."},
    {"mmvq-il-wide", Switch, Shared, Default,
     "Uses interleaved mmvq rows for 5 to 8 columns where a card has a table. On by default; 0 turns it off."},
    {"mmvq-wave", Switch, Shared, Experimental,
     "Uses the one-wavefront-per-row mmvq kernel on wave64 AMD GPUs. On by default; 0 turns it off."},
    {"mtp-multi-copy", Switch, Shared, Default,
     "Copies several mapped buffers in one launch for the MTP drafter. On by default; 0 copies one by one."},
    {"no-avxvnni", Switch, Shared, OptIn, "Stops the engine using AVX-VNNI instructions on the CPU. Off by default."},
    {"no-iq4nl", Switch, Shared, Default,
     "Turns off the AVX2 multi-token IQ4_NL down kernel, falling back to ggml-cpu. It is on by default."},
    {"no-mmvq-rows2", Switch, Shared, Default,
     "Forces one row per block (1) or two (0) in the Q8_0 mmvq kernel; unset lets the per-card rule choose."},
    {"no-nvfp4-256", Switch, Shared, Default,
     "Turns off the 256-bit NVFP4 rows on AVX2 CPUs, falling back to ggml-cpu. They are on by default."},
    {"no-nvfp4-512", Switch, Shared, Default,
     "Turns off the 512-bit NVFP4 rows on AVX-512 CPUs, falling back to ggml-cpu. They are on by default."},
    {"no-q50-512", Switch, Shared, Default,
     "Turns off the 512-bit Q5_0 down rows on AVX-512 CPUs, keeping ggml's dot. They are on by default."},
    {"no-q8k-avx2", Switch, Shared, Default,
     "Turns off the AVX2 Q8_K activation quantizer, keeping ggml's. It is on by default."},
    {"no-tq-kernels", Switch, Shared, OptIn,
     "Turns off the engine's own CPU kernels for the trellis (Gyro) types. They are on by default."},
    {"no-vbmi", Switch, Shared, Debug,
     "Makes the CPU report no VBMI, so the substitute unpack runs on a VBMI CPU. A test switch."},
    {"numa-pool", Text, Shared, Rollback,
     "Set to 0 to turn off the automatic per-NUMA-node split of the CPU pool on multi-node machines."},
    {"numa-split", Text, Shared, Rollback,
     "Sets the CPU pool NUMA split by hand; on machines with 2 or more nodes it is automatic, 0 turns it off."},
    {"nv-kq-default", Switch, Shared, Experimental,
     "Controls the per-card default of K-quant MMQ on NVIDIA cc 8 and up: 1 forces it, 0 removes it."},
    {"nvfp4-prefetch", Int, Shared, Default,
     "Sets the CPU prefetch distance in bytes for NVFP4 rows; 0 turns it off. Default 2048."},
    {"old-iq-mmvq", Switch, Shared, Experimental,
     "Keeps the per-column IQ mmvq kernels, bitwise equal to the new ones, for A/B timing. Off by default."},
    {"old-q80-scaled", Switch, Shared, Experimental,
     "Uses the older Q8_0 activation quantizer instead of the scaled one, for A/B timing. Off by default."},
    {"pcie-min1", Switch, Shared, OptIn,
     "Gives the PCIe lane at least one expert miss per layer when there are 2 or more misses. Off by default."},
    {"peer-direct", Switch, Shared, Experimental,
     "Has the peer GPU write result rows straight to host memory. On by default; 0 copies them back."},
    {"peer-no-p2p", Switch, Shared, OptIn,
     "Treats a GPU pair as having no peer-to-peer access, a workaround for peer-mode faults. Off by default."},
    {"pf-bk64", Switch, Shared, Default,
     "Uses the BK 64 wide-shape prompt GEMM kernel on HIP. On by default; 0 uses BK 32 (same results)."},
    {"pf-f16", Switch, Shared, Default,
     "Uses F16 prompt kernels for covered formats on gfx11, over the fused path. On for gfx1151 on Windows."},
    {"pf-f16-bn", Int, Shared, Experimental,
     "Forces the F16 prompt kernel tile width to 64 or 128 columns; 0 picks by shape. Default 0."},
    {"pf-fused", Switch, Shared, Default,
     "Turns the fused prompt expert kernels on or off. Defaults depend on the card, format and operating system. "
     "The sm_86 table turns it on."},
    {"pf-fused-f16", Switch, Shared, OptIn,
     "Uses F16 products in the 256-thread fused kernels on sm_80 and up; changes output at rounding level."},
    {"pf-fused-iq2s", Switch, Shared, Default,
     "Uses the fused IQ2_S and IQ4_XS gate/up kernels on gfx12. On by default there; 0 turns it off."},
    {"pf-fused-kq", Switch, Shared, Default,
     "Lets K-quant packs use the fused prompt experts. On by default for gfx1151 on Windows; 0 turns it off."},
    {"pf-fused-native", Switch, Shared, Default,
     "Lets native packs use the fused prompt kernels under pf-fused=1. On by default; 0 keeps MMQ."},
    {"pf-fused-nt", Int, Shared, OptIn,
     "Set to 256 to use the 256-thread fused prompt kernels on sm_80 and up. Off by default."},
    {"pf-fused-q2n", Switch, Shared, OptIn,
     "Uses the fused kernels for the native Q2_0 pack's gate/up on CUDA cards. Off by default."},
    {"pf-fused-q50", Switch, Shared, Default,
     "Uses the fused Q5_0 prompt kernels; 1 on, 0 off, unset follows the platform default (gfx1151 on)."},
    {"pf-fused-sm75", Switch, Shared, OptIn,
     "Turns on the fused prefill expert kernels for Turing (sm_75) cards. Off by default."},
    {"pf-fused-tile", Int, Shared, Experimental,
     "Forces the tile size of the fused IQ expert prefill kernel; 0 (default) lets the engine choose."},
    {"pf-fused-ws", Switch, Shared, OptIn,
     "Turns on the warp-specialised variant of the fused IQ expert prefill kernel. Off by default."},
    {"pf-gemm", Switch, Shared, Default,
     "Uses the prefill GEMM path, switching paths for long prompts. Per-card defaults turn it on for gfx1151."},
    {"pf-occ", Int, Shared, Experimental,
     "Sets the blocks per WGP of the fused expert prefill kernels; 0 (default) uses the built-in choice."},
    {"pf-occ-w", Int, Shared, Experimental,
     "Sets the blocks per WGP of every occupancy variant of the fused IQ prefill kernel; 0 (default) is auto."},
    {"pf-pad", Switch, Shared, Default, "Pads the prefill GEMM shapes. The per-card defaults turn it on for gfx1151."},
    {"pf-q8d-f16", Switch, Shared, Experimental,
     "Uses half-precision Q8 activations in the fused IQ prefill kernel on gfx1151. On by default; 0 is off."},
    {"pf-switch-min-t", Int, Shared, OptIn,
     "Sets the prompt length in tokens below which prefill keeps the default numerics. Default 0."},
    {"pool-dep", Switch, Shared, Rollback,
     "Runs a native layer's CPU experts as one pool batch, each expert's down rows starting once its gate and up "
     "rows are done. On; 0 runs two batches with a wait between them."},
    {"pool-spin-us", Int, Shared, Experimental,
     "Sets how long in microseconds CPU pool workers spin before sleeping; unset keeps the built-in value."},
    {"pool-trace", Switch, Shared, Debug, "Prints a trace of the expert worker pool. Off by default."},
    {"prefill-mmq", Switch, Qwen38, OptIn,
     "Uses the integer matrix-multiply (MMQ) kernels for prefill. Qwen3.8 reads it as on by default; 0 is off."},
    {"prefill-nvfp4", Text, Shared, Default,
     "Picks the NVFP4 prefill expert mode (for example w4a4). The per-card defaults set it for sm_121."},
    {"q2-warp", Switch, Shared, Rollback,
     "Uses the warp-per-row Q2 matrix-vector kernel. On by default where supported; 0 takes the older kernel."},
    {"q50-512-min", Int, Shared, Default, "Sets the minimum for the Q5_0 512-wide CPU expert path. Default 2."},
    {"q6-packed", Switch, Shared, Default,
     "Uses the packed Q6 weight layout. The per-card defaults turn it on for gfx1151; setup turns it on too."},
    {"q6p-grid", Int, Shared, Experimental, "Sets the grid size of the packed Q6 kernel; 0 (default) uses 640."},
    {"q6p-selftest", Int, Shared, Debug, "Runs a self-test of the packed Q6 kernel. Off by default."},
    {"q8-packed", Switch, Shared, Default,
     "Uses the packed Q8 weight layout. The per-card defaults turn it on for gfx1151; setup turns it on too."},
    {"read-ahead", Switch, Shared, Default, "Reads model files ahead of use. On by default; 0 turns it off."},
    {"remote-spin", Switch, Shared, Rollback,
     "Makes remote-expert threads spin while waiting. On by default; 0 takes the earlier waiting."},
    {"remote-zerocopy", Switch, Shared, Default,
     "Sends remote-expert data without an extra copy. On by default; 0 turns it off."},
    {"rocblas-tuning", Text, Shared, OptIn,
     "Points rocBLAS at a folder of tuned GEMM solutions. Setup sets it to the tools hip folder."},
    {"rocblas-verbose", Switch, Shared, OptIn,
     "Prints which rocBLAS or hipBLASLt solution each GEMM uses. Off by default."},
    {"route-dump", Text, Shared, Debug,
     "Appends every routing decision to the file named by the value, for offline placement replay."},
    {"router-block", Switch, Shared, Experimental,
     "Uses the block router kernel instead of the wave kernel on gfx906. Off by default."},
    {"sampler-one-block", Switch, Shared, Experimental,
     "Samples with a single GPU block instead of the split top-k path. Off by default."},
    {"select-wmma", Switch, Shared, Default,
     "Uses WMMA for the attention token-select kernel. The per-card defaults turn it on for gfx1151."},
    {"sm120-perf", Switch, Shared, OptIn, "Turns on the bit-exact sm_120 kernel set. On by default; 0 turns it off."},
    {"sm75-exp", Switch, Shared, OptIn,
     "Turing: reads the decode experts' gate/up in the tensor-core layout. Follows sm75-perf when unset."},
    {"sm75-il", Switch, Shared, OptIn,
     "Turing: uses the interleaved decode kernels' own row table. Follows sm75-perf when unset."},
    {"sm75-perf", Switch, Shared, OptIn,
     "Turns on the ported sm_75 (Turing) kernel set. Off by default; 1 turns it on."},
    {"sm86-perf", Switch, Shared, Rollback,
     "Turns on the sm_86 speed defaults, including fused prompt kernels that change rounding. "
     "On by default; 0 turns it off."},
    {"small-unr", Int, Shared, Default,
     "Sets the unroll count of small-batch kernels. The per-card defaults set 3 for gfx12 and gfx1151."},
    {"spec-cost", Switch, Shared, Default,
     "Plans speculative windows by cost. The per-card defaults turn it on for sm_121."},
    {"spec-coupled", Switch, Shared, OptIn,
     "Turns on coupled sampled drafting for speculative decoding. Off by default."},
    {"spec-gumbel", Switch, Shared, OptIn, "Drafts with Gumbel-max coupled sampling. Off by default."},
    {"spec-prob", Switch, Shared, OptIn, "Turns on probabilistic acceptance of speculative drafts. Off by default."},
    {"spec-prob-dt", Number, Shared, Default,
     "Sets the draft temperature used by probabilistic acceptance. Default 1.0."},
    {"spec-prob-gate", Text, Shared, OptIn,
     "Sets the gate that decides when probabilistic acceptance applies; the value is read as text."},
    {"stage-pin", Switch, Shared, OptIn, "Page-locks the staging buffers of the expert copy. Off by default."},
    {"tc-sm75", Switch, Shared, OptIn,
     "Turing: uses the fp16 tensor-core prompt kernels, not the slower fallbacks. Follows sm75-perf when unset."},
    {"test-pageable", Switch, Shared, Debug,
     "Makes page-locked host allocations fail so the pageable fallbacks run. Off by default."},
    {"test-pin-budget-mib", Int, Shared, Debug,
     "Test knob: sets the pinned-memory budget in MiB. Default 0 (not set)."},
    {"test-sysfs-root", Text, Shared, Debug,
     "Test knob: reads CPU topology from this folder instead of the real sysfs."},
    {"tq-isa", Text, Shared, OptIn, "Picks the instruction set for the TQ (Gyro) CPU kernels, given as text."},
    {"tq-rowch", Int, Shared, Experimental, "Sets the row chunks of the Pascal TQ kernel. Default 4."},
    {"tq-sub8", Switch, Shared, Experimental,
     "Uses the sub-8 variant of the staged TQ kernel when staging is on. On by default; 0 turns it off."},
    {"tsum", Switch, Shared, Default,
     "Uses the tree-sum reduction in matrix-vector kernels. Per-card defaults turn it on for gfx12, gfx1151."},
    {"uma-headroom-gib", Int, Shared, OptIn,
     "Sets the RAM in GiB kept free on shared-memory (UMA) systems. Default 6."},
    {"uma-reserve-gib", Number, Shared, Rollback,
     "Sets the memory in GiB reserved on Strix Halo shared memory; 0 gives the old sizing."},
    {"vnni-tier", Switch, Shared, Experimental,
     "Lets CPUs with AVX-512 VNNI but no VBMI use the AVX-512 expert path (changes output). Off by default."},
    {"vram-free", Text, Shared, OptIn, "Overrides the free VRAM the expert cache sees; the value is read as text."},
    {"w4a8-cfg", Int, Shared, Experimental,
     "Picks one of four tile configurations (0 to 3) for the W4A8 IQ4 expert kernel. Default 0."},
    {"wddm-budget", Switch, Shared, OptIn,
     "Uses the Windows video-memory budget when sizing VRAM. On by default; 0 turns it off."},
    // ---- The paged engines (strata-qwen4, strata-ds41): paged_start.cpp, read_paged_settings; `true`: live
    {"adapt-overlap", Text, Shared, Default,
     "Copies the experts the adaptive tier moves into a GPU's pool while the next decode steps run: on or off. "
     "Default on in strata-qwen4, off in strata-ds41.", true},
    {"batch-groups", Text, Shared, Default,
     "Splits a step's conversations into this many groups that run on different cards of a layer split at once; "
     "auto (or 0): the most that divide them, up to one per card. Default 1.", true},
    {"concurrent", Int, Shared, Default,
     "Sets how many conversations decode together. Default: --batch, or 3 (at most --rows).", true},
    {"conversation-idle-seconds", Int, Shared, Default,
     "Sets the age after which an idle conversation may leave the GPU when memory is short. Default 66.", true},
    {"copy-back", Text, Shared, Default,
     "Copies experts the GPU's pool evicts to the RAM's pool: auto (where faster than the SSD), on or off.", true},
    {"decode-share-percent", Int, Shared, Default,
     "Lets decoding conversations take this percent of each prompt turn's time. Default 50; 0 waits.", true},
    {"disk-skip-hack", Int, Shared, Experimental,
     "Lets each token leave out this many of its lowest-ranked experts that would come from the SSD. Changes "
     "answers. Default 0.", true},
    {"draft-confidence-pct", Int, Shared, Default,
     "Stops a draft before a token the drafter is less sure of than this percent. Default: the model's.", true},
    {"draft-cumulative-pct", Int, Shared, Default,
     "Stops a draft before the drafted tokens together fall below this percent. Default: the model's.", true},
    {"draft-rule", Text, Shared, Default,
     "Chooses which drafts a sampled request keeps (exact, speculative, typical, lower-temperature, top-N). "
     "Default: the model's.", true},
    {"drafter", Text, Shared, Default,
     "Loads the model's drafter: on, off, or auto (the default), which loads it while a row is free for guesses "
     "and the GPUs' memory settings exceed 20% of the model's weights.", true},
    {"expert-drop-pct-hack", Int, Shared, Experimental,
     "Lets a token leave out a missing expert under this percent of its route weight. Changes answers. Default 0.",
     true},
    {"expert-half-life", Int, Shared, Default,
     "Sets the decode steps after which an expert's use counts half for the adaptive tier. Default: "
     "expert-popularity-decay's.", true},
    {"expert-popularity-decay", Number, Shared, Default,
     "Sets the factor each decode step multiplies the experts' use counts by. Default: --adapt-decay's per step."},
    {"expert-skip-hack", Int, Shared, Experimental,
     "Lets each token leave out this many of its lowest-ranked experts that the GPU lacks; -R keeps its top R "
     "instead. Changes answers. Default: the model's (strata-qwen4: 3 where it helps).", true},
    {"gpu-mib", Text, Shared, Default,
     "Sets each card's memory for its pool and dense weights in MiB, one per card (the last serves the cards "
     "beyond it). Default: what the GPU has free.", true},
    {"lookahead", Int, Shared, Default, "Sets how many drafted tokens a conversation's step checks.", true},
    {"lookup-chain", Int, Shared, Default,
     "Sets how many tokens a lookup in the conversation may draft (0 to 7). Default 0, off.", true},
    {"lookup-chain-min", Int, Shared, Default, "Sets the shortest match a lookup drafts from. Default 3."},
    {"max-context-live", Int, Shared, Default,
     "Sets the most tokens one conversation may hold; can change up to the loaded capacity (max-context). Default: "
     "the loaded capacity; a larger value acts as it.", true},
    {"mtp-max-t", Int, Shared, Default, "Sets the rows a model drafter's step may take. Default: the model's."},
    {"pause-dir", Text, Shared, Default,
     "Sets the folder for conversations paused to the SSD. Default: the temporary folder's <program name>."},
    {"prompt-order", Text, Shared, Default,
     "Reads a long prompt layer by layer or chunk by chunk: auto (the model's rule), layer or chunk."},
    {"prompt-turn-ms", Int, Shared, Default,
     "Sets the least time one turn of a prompt read lasts. Default 0: one chunk a turn.", true},
    {"raise-io-priority", Switch, Shared, OptIn,
     "Windows, paged engines: puts a low inherited disk priority back to normal at start. Off by default."},
    {"ram-mib", Int, Shared, Default,
     "Sets the RAM's pool in MiB. Default: the room the RAM has.", true},
    {"remote-experts", Text, Shared, Default,
     "Lets a card compute experts of other cards' layers in one hop: auto, on or off. Default auto."},
    {"route-log", Text, Shared, Debug,
     "Writes each decoded token's router inputs and expert picks (strata-ds41: and where each picked expert was) to "
     "the named file, for measuring how well experts can be guessed early. Needs one row a step (--lookahead 0). "
     "On strata-qwen4 early launch is disabled while logging. Off by default."},
    {"route-prior-pct", Int, Shared, Experimental,
     "Treats experts already on the GPU as this many percent more likely when a token's experts are picked. "
     "Changes answers. Default 0.", true},
    {"rows", Int, Shared, Default, "Sets the rows one step runs for all its conversations and drafts.", true},
    {"save-on-shutdown", Text, Shared, Default,
     "Saves the conversations to the SSD when the engine ends, for the next start: on or off. Default off.", true},
    {"ssd-pause-mib", Int, Shared, Default,
     "Sets the SSD space paused conversations may take in MiB. Default 8192.", true},
    {"step-profile", Text, Shared, Debug,
     "Prints how long each decode step's host work took, by part: on or off. Default off.", true},
    {"suffix-draft", Int, Shared, Default,
     "Sets the least repeated context a prompt lookup drafts from. Default 0, off.", true},
    {"tokens-max", Int, Shared, Default,
     "Sets the conversation tokens all GPUs hold together. Default: --max-context.", true},
    {"tokens-min", Int, Shared, Default,
     "Sets the conversation tokens whose pages experts leave free. Default 8192.", true},
    {"vram-conversations", Int, Shared, Default,
     "Sets how many conversations the GPUs hold at once. Default: one more than concurrent (at least 3 on a card "
     "with enough memory), up to as many as fit.", true},
    {"vram-reserve-mib", Int, Shared, Default,
     "Sets the memory each GPU's pool leaves free for other programs and the engine's own buffers. Default 256.",
     true},
    // ---- Qwen3.8 (strata-qwen4)
    {"adapt-callback-warmup", Switch, Qwen38, Default,
     "On by default; makes the driver start its host-callback thread early, avoiding slow callbacks."},
    {"argmax-rows", Switch, Qwen38, Experimental,
     "Forces the multi-row argmax head on (1) or off (0); unset, the card decides (RDNA4 and Ampere on)."},
    {"attn-daily", Switch, Qwen38, Default,
     "Forces the Daily decode attention kernel on (1) or off (0); the per-card defaults turn it on for sm_86."},
    {"attn-lanecell", Switch, Qwen38, Default,
     "Scores attention one cell per thread; the per-card defaults turn it on for gfx12 and gfx1151."},
    {"attn-merge-v2", Switch, Qwen38, Default,
     "Picks the attention merge kernel: 1 the v2, 0 the first. Unset, it follows attn-daily."},
    {"attn-pre75", Switch, Qwen38, OptIn,
     "Runs the faster pre-Turing attention kernel; 0 turns it off, 1 also uses it on other wave32 AMD cards."},
    {"attn-v3", Switch, Qwen38, Rollback,
     "Forces the V3 attention kernel on (1) or off (0); unset, it is on for Turing with the Turing defaults."},
    {"aux-cpus", Text, Qwen38, OptIn,
     "Sets which spare CPUs the helper threads use: off, auto or a list of CPUs."},
    {"aux-stager", Switch, Qwen38, OptIn,
     "On by default; 0 leaves the expert copy threads where they were made instead of on the spare CPUs."},
    {"batch-attn-rows", Switch, Qwen38, Default,
     "Runs all batch rows' attention in one set of launches; the parallel defaults turn it on with 2+ slots."},
    {"batch-gdn-groups", Switch, Qwen38, Default,
     "Runs the batch GDN recurrence for all slots in one launch; on by default with 2+ batch slots."},
    {"batch-self-commit", Switch, Qwen38, Default,
     "Lets each batch window commit its own rows; on by default with 2+ batch slots. 0 turns it off."},
    {"commit-batch", Switch, Qwen38, Default,
     "On by default; 0 turns off the batched per-layer commit of verified tokens."},
    {"commit-sync", Switch, Qwen38, Rollback,
     "Makes the verifier commit tokens synchronously instead of asynchronously; off by default."},
    {"copy-hip-prio", Switch, Qwen38, Experimental,
     "Gives the expert copy stream its own high-priority AMD queue so it cannot stall behind the window; off."},
    {"dbg-cpu-gate", Switch, Qwen38, Debug,
     "Prints each reading of the CPU-sharing gate and what the next layers do."},
    {"dbg-cpu-share", Switch, Qwen38, Debug,
     "Prints each reading of the CPU share's prices: the CPU's experts, rows and time, the GPU's copies and time."},
    {"dbg-force-slow-layer", Switch, Qwen38, Debug,
     "Treats layer 0 as one the fused prefill path cannot take, to test the error backstop."},
    {"dbg-gdn", Switch, Qwen38, Debug,
     "Uses the checking variant of the GDN commit kernel and the per-layer commit path; off by default."},
    {"dec-batch", Switch, Qwen38, Experimental,
     "On by default; 0 turns off batching of several decode rows into one shared-expert and window step."},
    {"df-branch", Switch, Qwen38, Experimental,
     "Runs the mixer's side branches on a second stream; off by default as it hung on some Linux setups."},
    {"df-ple", Switch, Qwen38, Experimental,
     "Does the per-layer embedding post-step for a whole verify window at once; off by default."},
    {"df-qb-q4", Switch, Qwen38, Experimental,
     "On by default; 0 keeps the batched query path off when the KV cache is q4_0."},
    {"draft-timing", Switch, Qwen38, Debug,
     "Times the drafter's and the prompt path's host and GPU steps; off records nothing."},
    {"early-launch", Switch, Qwen38, Default,
     "Queues each decode step on the GPU while the step before it runs (one GPU, all experts on it). On by default; "
     "0 turns it off. Turning it on while the engine runs works only if it was on at the start.", true},
    {"window-launch", Text, Qwen38, Default,
     "How a decode step's window reaches the GPU (one GPU, every expert on it): graph (one prerecorded graph) or "
     "direct (its kernels one by one, with the step's sampling right behind them; with early-launch a helper thread "
     "queues the next window behind its gate). Default graph.", true},
    {"early-launch-guesses", Int, Qwen38, Default,
     "With early-launch, the most guesses a conversation may have in a step queued early, which holds every row the "
     "step may use. Default 1; 0 queues only steps of one row a conversation.", true},
    {"early-remote-contexts", Switch, Qwen38, Experimental,
     "Creates every extra GPU context up front, for WSL2 where later ones can run out of pinned memory."},
    {"emb-reuse-account", Switch, Qwen38, Experimental,
     "Counts the VRAM saved by reusing the embedding buffer, allowing a larger chunk; changes rounding. Off."},
    {"embed-vram", Switch, Qwen38, OptIn,
     "Keeps the embedding table in VRAM when it fits with 512 MiB spare, for slow PCIe links. Off by default."},
    {"expert-profile-save", Text, Qwen38, OptIn,
     "Adds the experts' use counted while serving to the profile file at this path when the engine stops (if "
     "save-expert-profile is on), and ranks its experts by their use, for --expert-profile at the next start. Off "
     "unless set (the app sets it)."},
    {"fuse-head-gr", Switch, Qwen38, Experimental,
     "Fuses the head step into the residual write in the verifier and MTP; off by default."},
    {"fuse-hits", Switch, Qwen38, Experimental,
     "Folds the expert hit counting into the combine step on AMD; on for gfx12. 0 or 1 forces it."},
    {"fuse-wait", Int, Qwen38, Default,
     "Folds copy waits into kernels: 1 both, 2 the plan only, 0 none; on by default for sm_60 and Turing."},
    {"fused-swiglu-q81", Switch, Qwen38, Experimental,
     "On by default; 0 turns off the fused SwiGLU-to-q8_1 step in the shared expert."},
    {"gdn-chunked-min", Int, Qwen38, Experimental,
     "Sets the shortest prompt chunk, in tokens, that gfx12 takes the chunked GDN path for. Default 30000."},
    {"gdn-commit-split", Switch, Qwen38, Default,
     "On by default; 0 turns off the split GDN commit kernels and commits layer by layer."},
    {"gdn-convl2", Int, Qwen38, Default,
     "Sets the fused GDN conv mode (1 fused, 2 wide); the engine sets 2 on Linux CUDA. 0 turns it off."},
    {"gdn-fuse", Switch, Qwen38, Experimental,
     "On by default; 0 turns off the fused GDN wmma step in the chunked scan."},
    {"gdn-head", Switch, Qwen38, Default,
     "Uses the four-lanes-per-column GDN recurrence on AMD; the per-card defaults set it for gfx12, gfx1151."},
    {"gdn-keyhead", Switch, Qwen38, Experimental,
     "On by default; 0 turns off the key-head split of the Qwen3.8 prompt delta-net scan."},
    {"gdn-noy", Switch, Qwen38, Default,
     "Writes the delta-net output with a separate norm kernel. Per-card defaults turn it on for gfx12, gfx1151."},
    {"gdn-pp", Int, Qwen38, Default,
     "Picks the pipelined delta-net recurrence variant (2 = 2-column). Per-card defaults set 2 for gfx12."},
    {"gdn-split", Switch, Qwen38, Default,
     "Uses split delta-net kernels that hold more tokens per thread. Per-card defaults turn it on for gfx1151."},
    {"gdn-tc", Switch, Qwen38, Default,
     "Runs the chunked delta-net scan on tensor cores for long prompt chunks. On by default for Linux CUDA."},
    {"gdn-tc-fuse", Switch, Qwen38, Experimental,
     "On by default; 0 stops the tensor-core delta-net scan from writing the normed output itself."},
    {"gdn-tc-np", Int, Qwen38, Experimental,
     "Sets the split passes per product (1, 2 or 3) in the tensor-core delta-net plan. Default 3."},
    {"gdn-tc-tiles", Int, Qwen38, Experimental,
     "Sets the value tiles per head (1 or 2) for the tensor-core delta-net scan. Default chooses by card size."},
    {"gdn-w12-lb", Switch, Qwen38, Experimental,
     "On by default; 0 turns off the load-balanced scan kernel of the gfx12 chunked delta-net path."},
    {"gfx12-ring", Switch, Qwen38, OptIn,
     "On by default; 0 goes back to the shallower expert staging ring for prompts on gfx12 cards."},
    {"gfx906-attn-query-swizzle", Switch, Qwen38, OptIn,
     "Turns on the query-swizzle decode attention kernel for gfx906 with an INT8 K/V cache. Off by default."},
    {"gfx906-attn-query-swizzle-trace", Switch, Qwen38, Debug,
     "Prints a message once when the gfx906 query-swizzle attention kernel is used."},
    {"gfx906-attn-reduce12", Switch, Qwen38, OptIn,
     "Turns on the 12-way reduction decode attention kernel on gfx906 (needs the swizzle). Off by default."},
    {"gfx906-attn-reduce12-trace", Switch, Qwen38, Debug,
     "Prints a message once when the gfx906 12-way reduction attention kernel is used."},
    {"gpu-expert-plan", Switch, Qwen38, Rollback,
     "One GPU plans each layer's experts itself: those in its pool and its pcie-frac share of the others. On by "
     "default on a discrete GPU, off on an integrated one; 0 has the CPU plan them, as on a layer split.", true},
    {"gr-down-tg", Int, Qwen38, OptIn,
     "Sets the thread-group split (1 to 3) of the fused down projection; 2 measured +2.4%. Default by launch."},
    {"gr-fast", Switch, Qwen38, Experimental,
     "Forces the latency-hidden fused norm and up kernels on (1) or off (0). Default depends on the card."},
    {"gr-norm-fast", Switch, Qwen38, Experimental,
     "Forces the register-based split norm kernel on (1) or off (0). On by default on gfx12, off on CUDA."},
    {"gr-q32-g", Int, Qwen38, Default,
     "Sets the q8_1 groups per block in the fused Q8 down read (1, 2, 4, 8). Default 1; gfx12 default 2."},
    {"gr-q8-pfs", Switch, Qwen38, Default,
     "Uses the prefetching variant of the fast Q8 down kernel. Per-card defaults turn it on for gfx12, gfx1151."},
    {"gr-r2", Int, Qwen38, Default,
     "Sets the down rows per warp (1, 2 or 4) for 5 to 8 token launches; 0 uses the generic kernels. Default 2."},
    {"gr-split", Switch, Qwen38, OptIn,
     "Turns on the K-split down read on gfx906 (about 3% faster, not bitwise equal). Off by default."},
    {"gr-unfused", Switch, Qwen38, Experimental,
     "Keeps the FP32 copy of the normalized rows in the prompt pass instead of the fused path. Off."},
    {"gr-up-wide", Switch, Qwen38, Experimental,
     "Forces the wide fused up kernel on (1) or off (0); the default depends on the CUDA card."},
    {"gr-up75", Switch, Qwen38, Default,
     "Forces the 75-column fused up kernel on (1) or off (0). Per-card defaults turn it on for sm_86, sm_60."},
    {"gr-v3", Switch, Qwen38, Rollback,
     "Forces the two-kernel v3 fused read on (1) or off (0). On by default for compute 12.0 cards over 13 GiB."},
    {"gr-v3-pf", Int, Qwen38, Experimental,
     "Sets the v3 read option mask directly (0 plain kernels). Default 5 on compute 12.0 cards, 0 elsewhere."},
    {"graph-prio", Switch, Qwen38, OptIn,
     "Gives the verify graph's side-stream nodes their own priorities on CUDA. Off by default; unused on HIP."},
    {"group-copy", Switch, Qwen38, Experimental,
     "Reallocates the prompt MoE routing-table scratch on every chunk instead of keeping it. Off by default."},
    {"handoff-pipe", Int, Qwen38, OptIn,
     "Splits the layer-split hand-off into N pieces (2 to 16) so the next stage starts earlier. Off by default."},
    {"handoff-pipe-worker", Switch, Qwen38, Experimental,
     "On by default; 0 starts a thread per chunk instead of one worker thread for the pipelined hand-off."},
    {"hc-q8", Switch, Qwen38, Default,
     "Reads the hyper-connection projections as Q8_0 (1, 0, auto). Auto: on for HIP gfx1151 and gfx12 (unless "
     "gfx12-defaults=0), else off."},
    {"hc-q8-all-stages", Switch, Qwen38, Rollback,
     "Copies the Q8_0 hyper-connection rows of every layer to every split stage. Off (stage-local)."},
    {"hc-q8-inject", Switch, Qwen38, Experimental,
     "Makes a Q8_0 copy of the F32 inject rows instead of using their BF16 rows. Off by default."},
    {"hc-req8", Switch, Qwen38, OptIn,
     "Requantizes the hyper-connection projections to int8 at load to save VRAM; changes output. Off."},
    {"hc-split", Int, Qwen38, Experimental,
     "Picks the hyper-connection read variant: 0 plain, 1 split, 2 staged. Default is the newest checked one."},
    {"hc-upmix", Switch, Qwen38, Default,
     "Turns on the hyper-connection up-mix prompt path. Per-card defaults: gfx1151 (Windows), sm_121."},
    {"hcd-exact", Switch, Qwen38, Default,
     "Uses a matrix-core kernel for the hyper-connection down projection, bitwise like hipBLASLt. On: gfx1151."},
    {"head-host", Switch, Qwen38, OptIn,
     "Puts the output head in mapped pinned host memory to save VRAM (slower). Off; used if VRAM is short."},
    {"head-host-off", Switch, Qwen38, Default,
     "Refuses to start instead of moving the output head to host memory when VRAM is short. Off by default."},
    {"head-mix-multi", Switch, Qwen38, Experimental,
     "Forces the multi-token draft head mix on (1) or off (0). On by default on CUDA; HIP needs 1."},
    {"hip-queue-prime", Text, Qwen38, Rollback,
     "Primes extra GPU queues at start on AMD; 0 turns it off. On by default for gfx1200 and gfx1201 on Linux."},
    {"hip-wmma", Switch, Qwen38, Default,
     "Uses matrix-core prompt attention on AMD: 1 forces, 0 off, auto by size. On for gfx1151 on Windows."},
    {"hip-wmma-min-cap", Int, Qwen38, Experimental,
     "Sets the least K/V capacity for the auto pick of the matrix-core prompt attention. Default 0."},
    {"hip-wmma-min-q", Int, Qwen38, OptIn,
     "Sets the least prompt rows for the auto pick of the matrix-core prompt attention. Default 64."},
    {"host-core", Text, Qwen38, OptIn,
     "Picks the host thread's core: first (the default), last, or sibling (the first core's other thread)."},
    {"indexer-per-token", Switch, Qwen38, Experimental,
     "Appends the indexer keys one token at a time instead of in three batched launches. Off by default."},
    {"io-prefetch", Switch, Qwen38, OptIn,
     "Reads predicted experts ahead on I/O threads (file tier). On by default on Linux; 0 off, 1 forces on."},
    {"kv-host-dma", Switch, Qwen38, OptIn,
     "Copies streamed K/V blocks to host memory with one DMA per chunk on AMD. Off; CUDA never."},
    {"kv-host-register", Switch, Qwen38, OptIn,
     "Registers the K/V host buffer (1) instead of allocating it pinned (0). Default 1 under WSL2, else 0."},
    {"kv-main-off", Switch, Qwen38, Experimental,
     "Keeps the main layers' K/V fully resident even when streaming is on. For A/B tests; off by default."},
    {"kv-prefetch", Switch, Qwen38, OptIn,
     "Stages the next streamed layer's K/V prefix on its own stream. Off by default (slower on an RTX 5070)."},
    {"kv-resident-min", Int, Qwen38, Experimental,
     "Sets the least K/V window a streamed session keeps in VRAM, in cells (1024 or more). Default 4096."},
    {"kv-rot", Switch, Qwen38, OptIn, "Applies the Hadamard rotation to INT8 K/V, as --kv q4_0 does. Off by default."},
    {"kv-stage-own", Switch, Qwen38, Experimental,
     "Gives the K/V staging pool its own allocation, not borrowed expert slots. For A/B tests; off."},
    {"layer-split-gate", Switch, Qwen38, Debug,
     "Prints the layer split's chunk-fit decision (the gate). Off by default."},
    {"layer-split-probe", Switch, Qwen38, Debug,
     "On by default; 0 skips the pre-flight check that every layer-split card can start with its chosen split."},
    {"lfuse", Switch, Qwen38, Default,
     "Fuses the per-layer verify steps into fewer launches. Off by default; per-card defaults: gfx1151."},
    {"lfuse-gate", Switch, Qwen38, Default, "On by default; 0 turns off the gate step of the fused per-layer verify."},
    {"lfuse-pair", Switch, Qwen38, Default,
     "On by default; 0 turns off the paired step of the fused per-layer verify."},
    {"lm-hip", Switch, Qwen38, OptIn,
     "Lets AMD builds use the layer-major prompt path, which has so far been run on NVIDIA. Off by default."},
    {"lm-prefetch", Switch, Qwen38, Default,
     "On by default; 0 stops the layer-major prompt path from prefetching a layer's streamed experts."},
    {"memory-limit-mib", Int, Qwen38, OptIn,
     "Sets the RAM in MiB that the engine's container may use, when it cannot see its limit. Default 0: none."},
    {"mmq-direct-log", Switch, Qwen38, Debug,
     "Prints per-stage counts of resident experts the prompt MMQ read in place. Needs mmq-direct=1."},
    {"mmq-group-sort", Switch, Qwen38, OptIn,
     "Sorts the prompt MMQ's expert groups so full groups give the same bits. Off by default."},
    {"mmq-resident-sort-ne", Switch, Qwen38, Experimental,
     "Sorts resident experts by ID for the prompt MMQ groups. Off by default."},
    {"mmvq-il", Switch, Qwen38, Rollback,
     "On by default; 0 goes back to multi-column kernels instead of the interleaved q8_1 copy (2-4 tokens)."},
    {"mtp-batch", Switch, Qwen38, Rollback,
     "On by default; 0 fills the drafter's K/V per token instead of batched appends after the prompt."},
    {"mtp-batch-f16", Switch, Qwen38, Experimental,
     "Uses FP16 GEMMs instead of Q8_0 MMQ for the drafter's batched K/V appends, as an A/B. Off by default."},
    {"mtp-catchup-all", Switch, Qwen38, Experimental,
     "Catches the drafter's K/V up for the whole verified window, rejected rows too. Off by default."},
    {"mtp-full-head", Switch, Qwen38, Experimental,
     "Keeps the full draft head on the main head's card; the drafter does not sit on the first stage. Off."},
    {"mtp-hip-prio", Switch, Qwen38, Default,
     "Gives the drafter its own high-priority queue on AMD. On by default on some cards; 0 or 1 forces it."},
    {"mtp-prefill-sync", Switch, Qwen38, Experimental,
     "Syncs after each group in the drafter's prompt pass. On by default on HIP, off on CUDA; 0 or 1 forces it."},
    {"mtp-profile", Switch, Qwen38, Debug,
     "Times the drafter's graph stages with GPU stamps and prints the totals. Off by default."},
    {"mtp-shared-branch", Switch, Qwen38, Experimental,
     "Shares the draft chain's branch work with the main window on CUDA. On by default; 0 turns it off."},
    {"mtp-side-stream", Switch, Qwen38, Experimental,
     "Gives the draft layer a side GPU stream. On by default for gfx103x, off for other cards."},
    {"multi-block-argmax", Switch, Qwen38, Experimental,
     "Forces the multi-block argmax in the verify step on (1) or off (0); unset lets the engine choose."},
    {"nan-guard", Switch, Qwen38, Rollback,
     "Checks decode windows for NaN and retries the request once. On by default; 0 turns the check off."},
    {"nan-inject", Text, Qwen38, Debug,
     "Flags the n-th checked windows (comma list) as NaN to test the NaN guard path."},
    {"no-batch-kv-step", Switch, Qwen38, Experimental,
     "Appends the draft's K/V one token at a time instead of one batched step over all rows. Off by default."},
    {"no-multi-gr", Switch, Qwen38, Experimental,
     "Calls the hyper-connection read once per token instead of once for all tokens. Off by default."},
    {"no-norm-rope", Switch, Qwen38, Experimental,
     "Keeps the head norm and rope as two kernels instead of the fused one. Off by default."},
    {"norm-rope", Switch, Qwen38, Experimental,
     "Uses the fused per-head norm plus rope kernel on AMD (HIP), where it is off by default."},
    {"owned-price", Text, Qwen38, OptIn,
     "Set to exact to size the expert cache with the prompt path's real buffer allocations."},
    {"pa-fast", Switch, Qwen38, Default,
     "Uses single-FP16 q and p in prompt attention. The per-card defaults turn it on for gfx1151 and gfx1103."},
    {"pa-v1-prefetch", Switch, Qwen38, Experimental,
     "Forces register prefetch in the v1 prompt attention kernel on (1) or off (0); unset: Turing only."},
    {"pa-v2t", Switch, Qwen38, OptIn,
     "Uses the v2 prompt attention kernel with register staging on Turing. Off by default; changes answers."},
    {"pcie-auto-canon", Switch, Qwen38, OptIn,
     "Turns on the canonical automatic PCIe share on Windows CUDA. Off by default (3% slower on an RTX 5070)."},
    {"pcie-auto-split", Switch, Qwen38, Rollback,
     "Sets the automatic PCIe share on a layer split; 0 keeps the fixed probe share on CUDA."},
    {"pcie-frac", Number, Qwen38, Default,
     "Sets the share, 0 to 1, of each layer's experts missing from the GPU's pool that the GPU reads from the RAM "
     "pool; the CPU computes the others. Default: 1 on an integrated GPU, else from a probe of the link.", true},
    {"pcie-frac-default", Text, Qwen38, OptIn,
     "Set to old to keep the earlier starting PCIe share (the probe only) instead of the newer per-card start."},
    {"pcie-k-rule", Switch, Qwen38, Rollback,
     "Sets the miss-share rule for the PCIe share; 0 restores the 0.2.10 rule."},
    {"pcie-share-max", Number, Qwen38, Rollback,
     "Sets the ceiling of the PCIe miss share; 0.60 restores the 0.2.10 ceiling."},
    {"peer-hot", Number, Qwen38, Default,
     "Sets the fraction of the hottest experts the peer card gets first. Default 0.45; 0 turns it off."},
    {"peer-hot-at", Int, Qwen38, Default,
     "Sets how many top-ranked experts the peer hot split looks at. Default 8700."},
    {"pf-alloc-trace", Switch, Qwen38, Debug,
     "Prints free GPU memory around the prompt path's allocations. Off by default."},
    {"pf-batch", Int, Qwen38, OptIn,
     "Launches up to N experts per prompt kernel launch (bitwise same output). Default 0 (off)."},
    {"pf-dm16", Switch, Qwen38, Default,
     "Writes prompt down rows as FP16 for the combine. The per-card defaults turn it on for gfx1151 (Windows)."},
    {"pf-group-cap", Int, Qwen38, Debug,
     "Sets a smaller row cap for expert groups in the prompt scratch, so groups run in parts. Test knob."},
    {"pf-group-scratch", Switch, Qwen38, OptIn,
     "Sizes the prompt path's expert scratch per expert group to save VRAM. Off by default."},
    {"pf-hc-region", Switch, Qwen38, OptIn,
     "Lets the hyper-connection read's scratch share the attention/MoE region to save VRAM. Off by default."},
    {"pf-peer-cpu", Switch, Qwen38, OptIn,
     "Lets the CPU share short prompts with the peer prompt path. Off by default."},
    {"pf-step-sync", Switch, Qwen38, Debug,
     "Waits for the GPU after each prompt step and logs steps over 250 ms. Slower; for finding hangs."},
    {"piped-concurrent", Switch, Qwen38, OptIn,
     "Reads a prompt on its own thread while the slot groups keep decoding in the pipeline. Off by default."},
    {"piped-concurrent-prio", Switch, Qwen38, OptIn,
     "Gives the decode windows top stream priority during concurrent prompts. On by default; 0 turns it off."},
    {"ple-auto-mmap", Switch, Qwen38, Rollback,
     "Brings back the automatic switch of the n-gram table reads to mmap. Off by default; reads stay direct."},
    {"ple-auto-ram", Switch, Qwen38, Default,
     "Keeps the n-gram table in RAM when it fits and --ple-io is not given. On by default; 0 turns it off."},
    {"ple-batch", Switch, Qwen38, Default,
     "Batches the PLE post-ops of the prompt path. The per-card defaults turn it on for gfx1151."},
    {"ple-check", Switch, Qwen38, Debug,
     "Re-reads and prints a suspect n-gram table row when its values are not finite. Off by default."},
    {"ple-compact", Switch, Qwen38, OptIn,
     "Sends PLE rows raw and dequantizes them on the card (bitwise same output). Off by default."},
    {"ple-copy-stream", Switch, Qwen38, OptIn,
     "Copies the PLE rows on their own stream, falling back safely. Off by default."},
    {"ple-probe", Switch, Qwen38, Debug,
     "Runs the direct-read speed probe even with the default reads and prints the result. Off by default."},
    {"pool-cores", Text, Qwen38, OptIn,
     "Pins the CPU pool workers to this list of logical processors, in order. Experimental; off by default."},
    {"prefill-bf16x2", Int, Qwen38, Experimental,
     "Uses a two-part BF16 split in prompt projections for extra precision. Default 0 (off); not for FP16."},
    {"prefill-copy-event-every", Int, Qwen38, Experimental,
     "Records a copy event every N expert copies in the streamed prompt walk. Default 1."},
    {"prefill-copy-wait-dedupe", Switch, Qwen38, Experimental,
     "Drops repeated copy waits in the streamed prompt walk. Off by default."},
    {"prefill-cpu-share", Number, Qwen38, Default,
     "Lets the CPU pool compute rarely-routed experts in short prompts. Auto by default; 0 turns it off."},
    {"prefill-cpu-share-max", Int, Qwen38, OptIn,
     "Sets the largest chunk (tokens) the CPU share may stage. Default 3072, at least 1024."},
    {"prefill-cpu-share-nt", Int, Qwen38, OptIn,
     "Lets the CPU share take experts of up to this many of a chunk's tokens (at most 256). Default 8 (256 under "
     "the cost rule)."},
    {"prefill-cpu-share-rule", Text, Qwen38, Default,
     "Chooses how the measured CPU share picks its experts: cost (the fewest-token experts until the CPU's predicted "
     "time reaches the GPU's, the default) or count (the old share of their number)."},
    {"prefill-group-gather", Switch, Qwen38, Default,
     "Uses the grouped gather for the MoE input quantization of short prompts. On by default; 0 turns it off."},
    {"prefill-issuer", Switch, Qwen38, OptIn,
     "Streams the prompt's expert copies from an issuer thread. On by default; 0 turns it off."},
    {"prefill-layer-major", Switch, Qwen38, OptIn,
     "Reads the prompt layer by layer over several chunks; 1 turns it on, 0 off. Unset keeps each model's rule."},
    {"prefill-lend-pct", Int, Qwen38, Default,
     "Sets the percent of the expert cache the prompt path may lend. Default 85, or 90 when mostly pinned."},
    {"prefill-lm-even", Switch, Qwen38, Default,
     "Splits a layer-major prompt into even super-chunks. On by default; 0 takes the largest that fits first."},
    {"prefill-lm-force", Switch, Qwen38, Experimental,
     "Forces the layer-major walk even for a prompt under two chunks. Off by default."},
    {"prefill-lm-margin-mib", Int, Qwen38, Default,
     "Sets the VRAM margin (MiB) kept free by the layer-major prompt. Default 96 (512 when on by default)."},
    {"prefill-lm-r", Text, Qwen38, Experimental,
     "Chooses where the layer-major walk keeps its residuals: vram or host. Default automatic."},
    {"prefill-lm-tokens", Int, Qwen38, Default,
     "Sets the target size (tokens) of a layer-major super-chunk. Default 0 (engine chooses)."},
    {"prefill-pipe", Number, Qwen38, Default,
     "Evens a layer split's prompt chunks out (1, the default), or sizes them for pipeline ratio R > 1; 0 off."},
    {"prefill-ring", Int, Qwen38, Default,
     "Sets the number of ring slots of the streamed prompt walk. The engine picks a default; this overrides it."},
    {"prefill-routed-stream", Switch, Qwen38, Default,
     "Skips the streamed experts no token of a long chunk uses. On by default; on the fused kernels only on sm_86."},
    {"prefill-routed-stream-depth", Int, Qwen38, OptIn,
     "Sets how many copies the routed stream keeps queued ahead of the link. Default 16."},
    {"prefill-stream-ahead", Switch, Qwen38, Default,
     "Uploads experts ahead of the routed ones in the prompt path. On by default; 0 keeps the older schedule."},
    {"prefill-stream-min", Int, Qwen38, OptIn,
     "Sets the smallest prompt chunk (tokens) that streams on the fused experts. Default: engine chooses."},
    {"prefill-timing", Switch, Qwen38, Debug, "Prints per-stage prompt timing lines. Off by default."},
    {"prefill-warm", Switch, Qwen38, Default,
     "Runs a warm-up product while the expert arena loads. On by default; 0 turns it off; skipped on mixed HIP."},
    {"primary-device", Int, Qwen38, OptIn, "Picks which visible GPU is the primary one (Windows). Default 0."},
    {"prompt-attn-imma", Switch, Qwen38, OptIn,
     "Uses int8 tensor cores for int8-KV prompt attention. 0 or 1 forces it; unset follows the card."},
    {"prompt-attn-old", Switch, Qwen38, Rollback,
     "Uses the older one-query-at-a-time decode kernel for prompt attention instead of the newer one. Off."},
    {"prompt-attn-q4", Switch, Qwen38, Experimental,
     "Uses the Q4_0 KV prompt attention kernel. On by default; 0 uses the old kernel for A/B."},
    {"prompt-attn-q4-tc", Switch, Qwen38, Experimental,
     "Lets Turing cards use the Q4_0 prompt attention kernel on tensor cores. Off by default."},
    {"prompt-attn-v1", Switch, Qwen38, Debug,
     "Uses the first prompt attention kernel version as a control for summation-order effects. Off by default."},
    {"qfuse", Switch, Qwen38, Default,
     "Has the producing kernels write the q8_1 activation images directly. The gfx1151 defaults turn it on."},
    {"qfuse-hc", Switch, Qwen38, Experimental,
     "Fuses the quantize step into the draft layer hyper-connection read. 1 on, 0 off; unset: per card."},
    {"qfuse-hc-local", Switch, Qwen38, Rollback,
     "Uses the 32-column block-local hyper-connection up kernel. On by default; 0 uses the atomic-tail one."},
    {"qil", Switch, Qwen38, Experimental,
     "Forces the interleaved quantized-input path for 2 to 4 tokens on or off. Unset: on for sm_75 only."},
    {"qsa-cluster", Switch, Qwen38, OptIn,
     "Uses a CTA cluster per query for short sparse-attention calls on sm_90+. On by default; 0 turns it off."},
    {"qsa-early-exit", Switch, Qwen38, Rollback,
     "Lets score-kernel CTAs exit early (same scores). On by default; 0 restores the old staging."},
    {"qsa-fuse-gate", Switch, Qwen38, Experimental,
     "Fuses the attention gate into the matrix-core prompt attention epilogue. On by default; 0 turns it off."},
    {"qsa-fuse-nr", Switch, Qwen38, Rollback,
     "Fuses the norm and rotation step in the prompt path (exact result). On by default; 0 turns it off."},
    {"qsa-rows", Switch, Qwen38, Default,
     "Computes several window rows per sparse-attention launch. The sm_86 defaults turn it on."},
    {"qsa-slots", Switch, Qwen38, Default,
     "Computes several batch slots rows in one launch. On with 2+ slots on Linux CUDA and gfx1151 Windows."},
    {"qsa-warp", Text, Qwen38, Experimental,
     "Forces the warp-style scorer kernels (1 or attn). Ignored on cards below sm_75, which would crash."},
    {"ram-keep-gib", Number, Qwen38, OptIn,
     "Sets the RAM in GiB to keep free for other programs in RAM modes. Default 0 (none); the app sets it."},
    {"resident-headroom-gib", Number, Qwen38, OptIn,
     "Sets the RAM in GiB left free when the resident expert copy is sized. Setup sets 6 in some cases."},
    {"ring-bytes", Switch, Qwen38, Rollback, "Reads prompt-stager ring data as bytes. On by default; 0 turns it off."},
    {"rope-table", Switch, Qwen38, Experimental,
     "Uses a precomputed RoPE angle table; output bits differ slightly. Off by default."},
    {"route-per-token", Switch, Qwen38, OptIn,
     "Routes expert choice one token at a time instead of batched. Off by default."},
    {"route-prior", Text, Qwen38, OptIn,
     "Sets the bonus that biases expert routing toward resident experts. Unset: none; speed switch uses 1.5."},
    {"route-proj-per-token", Switch, Qwen38, Experimental,
     "Computes the router projection one token at a time. Off by default."},
    {"route-resident", Number, Qwen38, OptIn,
     "Turns on residency-biased routing with this margin in logits. Off unless set."},
    {"route-resident-ranks", Text, Qwen38, Experimental,
     "Sets the expert rank range lo-hi that residency-biased routing may swap. Default 6-9."},
    {"route-stats", Switch, Qwen38, Debug, "Collects per-layer routing statistics on the GPU. Off by default."},
    {"save-expert-profile", Switch, Qwen38, Default,
     "Saves the experts' use to expert-profile-save's file when the engine stops. On by default; 0 leaves it as is."},
    {"scores-halve", Switch, Qwen38, OptIn,
     "Halves the block-scores work in the prompt scorer. 1 on, 0 off; unset picks per card."},
    {"scores-multi", Switch, Qwen38, Experimental,
     "Uses the multi-CTA block-scores kernel. On by default; 0 turns it off."},
    {"scores-thread", Switch, Qwen38, Rollback,
     "Scores prompt blocks with the four-lanes-per-query kernel. On by default for gfx12; 1 forces on, 0 off."},
    {"scores-thread-trace", Switch, Qwen38, OptIn,
     "Prints a message once when the four-lanes-per-query block scorer runs. Off by default."},
    {"select-alt-min-tokens", Int, Qwen38, Experimental,
     "Sets the prompt length in tokens below which the alternative scorer is not used. Default -1 (no limit)."},
    {"select-old", Switch, Qwen38, Rollback,
     "Uses the old warp selection kernel instead of the tensor-core one. Off by default; 1 turns it on."},
    {"select-simt", Int, Qwen38, OptIn,
     "Picks the FP32 tiled selection scorer (1 or 2) instead of the tensor-core one. Unset: chosen per card."},
    {"select-two-pass", Switch, Qwen38, Default,
     "Uses the two-pass top-k selection for long prompts. Chosen per card; 0 turns it off."},
    {"select-two-pass-check", Switch, Qwen38, OptIn,
     "Checks the two-pass selection against the reference kernel. Off by default."},
    {"select-two-pass-min", Int, Qwen38, OptIn,
     "Sets the least number of blocks for which the two-pass selection is used. Has a built-in default."},
    {"sh-fork-late", Switch, Qwen38, Default,
     "Forks the shared expert after the CPU-expert doorbell is published. On by default; 0 forks at the top."},
    {"sh-stream", Switch, Qwen38, Default,
     "Runs the shared expert on its own GPU stream. The gfx1151 defaults turn it on; 0 or 1 overrides."},
    {"side-mixer", Int, Qwen38, Default,
     "Sets the side-mixer mode (0 to 2). The sm_86, sm_60 and sm_121 defaults use 2."},
    {"simt2-tile", Int, Qwen38, Experimental,
     "Picks the tile size of the second FP32 selection kernel; 2 means 64 x 64 (slower). Default 1."},
    {"spill-off", Switch, Qwen38, OptIn,
     "Skips the layer split's step that retries with fewer cards when memory is short. Off by default."},
    {"split-cover-b", Number, Qwen38, Experimental,
     "Sets the coverage-curve exponent of the layer split search. Default 3.0; setting it turns the curve on."},
    {"split-cpu-share", Switch, Qwen38, Default,
     "Arms the CPU prompt share by default on a layer split of two cards. On by default on CUDA; 0 turns it off."},
    {"split-early-off", Switch, Qwen38, Experimental,
     "Leaves the early explicit layer split to the placement search. Off by default."},
    {"split-link-abs", Switch, Qwen38, Experimental,
     "Uses the 0.1.41 absolute 20 GB/s link rule for split miss cost. Off by default."},
    {"split-miss-ms", Number, Qwen38, Experimental,
     "Sets the miss cost in ms used by the layer split search. Default 190."},
    {"split-near-tie-pct", Number, Qwen38, Experimental,
     "Sets the percent within which layer split placements count as tied. Default 4."},
    {"split-speed-scale", Text, Qwen38, Experimental,
     "Scales each stage speed by the listed factors, e.g. 1,0.55, to test unequal cards. Unset: no change."},
    {"split-uniform", Switch, Qwen38, OptIn,
     "Uses one miss cost for every link in the layer split, without per-link scaling. Off by default."},
    {"split-wait-ms", Int, Qwen38, OptIn,
     "Bounds the overlapped split's GPU hand-off wait in ms. Default 30000; 0 means no bound."},
    {"ssd-keepalive", Number, Qwen38, Experimental,
     "Sets the SSD keep-alive read interval in ms while experts are requested. Default 100; 0 turns it off."},
    {"ssd-keepalive-window", Number, Qwen38, Default,
     "Sets the seconds after the last row request during which the SSD keep-alive goes on. Default 60."},
    {"stager-batch", Int, Qwen38, Default,
     "Sets how many neighbouring blobs the stager reads per request. Default 8 with files, else 1."},
    {"stager-ring", Int, Qwen38, Experimental,
     "Sets the number of stager ring buffers (2 to 256). Default 4 per thread with files, else 16."},
    {"stager-sleep", Switch, Qwen38, OptIn,
     "Lets stager threads sleep to use much less CPU, at 5-6% slower prompt reads. 1 on, 0 off."},
    {"stager-ssd", Switch, Qwen38, OptIn,
     "Forces the SSD stager profile on (1) or off (0). Unset: chosen by how much of the pack is cached."},
    {"stager-threads", Int, Qwen38, Experimental,
     "Sets the number of stager threads (1 to 32). Default 32 with files, else 2 to 4 by CPU cores."},
    {"test-handoff-drop", Int, Qwen38, Debug,
     "Drops the N-th window's hand-off flag in a split, to test the bounded wait. Default 0 (none)."},
    {"test-pinned-share", Number, Qwen38, Debug,
     "Overrides the measured pinned-expert share (0 to 1) to test the Windows ring rule. Unset: measured."},
    {"test-verify-stall", Int, Qwen38, Debug,
     "Withholds the last layer's flag in the N-th window, to test the stall watchdog. Default 0 (never)."},
    {"topk-active-any", Switch, Qwen38, Debug,
     "Runs the Turing top-k dispatch on any CUDA card, for parity tests. Off by default."},
    {"topk-capacity-guard", Switch, Qwen38, Experimental,
     "Turns off the Turing active-block top-k bound and uses the capacity rule. Off by default."},
    {"topk-old", Switch, Qwen38, OptIn,
     "Uses the original top-k kernel instead of the register kernel. Off by default."},
    {"topk-reg-min-blocks", Int, Qwen38, Default,
     "Sets the block count below which the register top-k kernel is not used. Default 7168; gfx1151 uses 4096."},
    {"topk-sample", Switch, Qwen38, Rollback,
     "Uses the sampling top-k kernel on the cards it was measured on. 1 forces on, 0 turns it off."},
    {"topk-split", Switch, Qwen38, Rollback,
     "Uses the split top-k kernel on the cards it was measured on. 0 turns it off."},
    {"topk-stream", Switch, Qwen38, Rollback,
     "Uses the streaming top-k kernel past the register kernel reach. On by default; 0 restores that kernel."},
    {"trace", Int, Qwen38, Debug, "Prints engine trace messages when above 0 (launch probe, prompt path). Default 0."},
    {"verify-all-resident", Switch, Qwen38, Experimental,
     "Builds the all-resident verify graph when every expert is on the GPU. On by default; 0 turns it off."},
    {"verify-coherent", Switch, Qwen38, Experimental,
     "Puts handshake words in coherent host memory on HIP, to test verify timeouts. Off by default."},
    {"verify-debug", Switch, Qwen38, Debug, "Prints verify debug messages. Off by default."},
    {"verify-early-ple-flag", Int, Qwen38, OptIn,
     "Sets when the verifier raises the early PLE flag (0 to 2). The default depends on the build."},
    {"verify-profile", Switch, Qwen38, Debug,
     "Times the verify window's parts and prints the profile. Off by default."},
    {"verify-qdedup", Switch, Qwen38, Experimental,
     "Uses a decode variant that shares quantized activations between projections. Off by default."},
    {"xn-f16", Switch, Qwen38, Rollback,
     "Writes the hyper-connection xn as FP16 straight for the tensor-core GEMM. On by default; 0 keeps BF16."},
    // ---- DeepSeek V4.1 (strata-ds41)
    {"dense-pfgemm", Switch, DSV41, Experimental,
     "Uses the WMMA GEMM for dense prompt weights on AMD: 1 on, 0 off. Unset: the engine's rule."},
    {"ds4-a-mb", Int, DSV41, Experimental,
     "Sets the base attention slab in MiB on any GPU. Default 8 on discrete cards, 32 on unified memory."},
    {"ds4-async-t", Int, DSV41, Default,
     "Sets the largest decode window, in rows, that runs on the async path. Default 8. With 4, a Strix Halo "
     "decoded 31% faster (engine 0.1.51, 2026-10-25)."},
    {"ds4-attn-slab", Int, DSV41, Rollback,
     "Sets the attention slab size in rows. Unset: automatic, up to 2048 rows. 0: the 0.2.6 rule. "
     "The speed-ups switch sets 0."},
    {"ds4-chunk", Int, DSV41, Experimental,
     "Sets the prompt chunk size in tokens, overriding the automatic rule. Tests use sizes down to 16."},
    {"ds4-chunk-min", Int, DSV41, Experimental,
     "Sets the smallest chunk, in tokens, that a prompt is split into. Unset: the engine picks it."},
    {"ds4-cpu-lane", Text, DSV41, Experimental,
     "Names the CPU lane core layout to use instead of the first one the engine lists. Off unless set."},
    {"ds4-cpu-smt", Switch, DSV41, Experimental,
     "On Windows, also uses the second hardware thread of every core for the CPU lane. Off by default."},
    {"ds4-dbg-gg", Switch, DSV41, Debug, "Prints which CPU matrix format the CPU lane picks. Off by default."},
    {"ds4-dspark-cum", Number, DSV41, Experimental,
     "Sets the drafter's cumulative probability cut. Unset: the engine's per-backend default."},
    {"ds4-dspark-max", Int, DSV41, Experimental,
     "Sets the most draft tokens the drafter makes in one round. Unset: the engine's own limit."},
    {"ds4-dspark-qtemp", Number, DSV41, Experimental,
     "Scales the temperature of the drafter's distribution when it samples drafts. Default 1.0."},
    {"ds4-dspark-sample", Switch, DSV41, Experimental,
     "Makes the drafter sample its draft tokens instead of taking the top one. Off by default."},
    {"ds4-eg-direct", Switch, DSV41, Experimental,
     "On Windows, reads engram rows with direct (unbuffered) file reads. Off by default."},
    {"ds4-engram-cache-mb", Int, DSV41, Experimental,
     "Sets the size of the engram row cache in MiB. Default 1/64 of the free RAM, between 16 and 256."},
    {"ds4-engram-threads", Int, DSV41, Experimental,
     "Sets the number of engram reader threads. Default half the CPU threads, between 4 and 16."},
    {"ds4-fast-attn", Switch, DSV41, Rollback,
     "0 turns off the matrix-core attention kernel and 1 turns it on. Unset: chosen by the GPU. "
     "The speed-ups switch sets 0."},
    {"ds4-flow", Switch, DSV41, Experimental,
     "Turns the prompt's expert flow (streaming experts through the staging ring) on or off. On by default."},
    {"ds4-flow-buffered", Int, DSV41, Experimental,
     "Sets the longest run of tokens whose expert reads go through the buffered file path. Default 0, off."},
    {"ds4-graph", Switch, DSV41, OptIn,
     "Captures single-GPU single-token DeepSeek decode into GPU graphs. Off by default; 1 turns it on."},
    {"ds4-head-per", Int, DSV41, Experimental,
     "Sets how many columns of the output head one step computes. Default comes from the engine's rule."},
    {"ds4-hipk", Int, DSV41, Default,
     "On AMD, 0 turns off the matrix-core IQ kernel (SIMT fallback), 1 turns it on, 2 picks another kernel. "
     "On by default on gfx12 and gfx1151."},
    {"ds4-io-prio", Switch, DSV41, Experimental,
     "On Windows, raises the priority of the expert read threads. Off by default."},
    {"ds4-io-stats", Switch, DSV41, Debug,
     "Prints read-queue statistics (jobs, wait, read and copy times) at exit. Off by default."},
    {"ds4-iq-cta-per-sm", Int, DSV41, Experimental,
     "Caps the IQ kernels' blocks per multiprocessor, for benchmarking a smaller card. Default: no cap."},
    {"ds4-iq-max-sms", Int, DSV41, Experimental,
     "Caps the number of multiprocessors the IQ kernels use, for benchmarking a smaller card. Default: all."},
    {"ds4-lane-free", Int, DSV41, Default,
     "Sets how many CPU cores the CPU lane leaves free. Default 2; 0 uses them all."},
    {"ds4-lane-prof", Switch, DSV41, Debug,
     "Adds expert fetch time and low-bit GGUF CPU compute spans (quantizing, gate/up, down) to the decode "
     "counters. Off by default."},
    {"ds4-launch-check", Switch, DSV41, Debug,
     "Checks for a GPU error after every DeepSeek kernel launch and reports the failed one. Off by default."},
    {"ds4-layer-cache-mb", Int, DSV41, Experimental,
     "Sets the layer cache for the layer-major prompt order, in MiB. Unset: automatic."},
    {"ds4-layer-major", Switch, DSV41, Default,
     "1 reads a prompt one layer across several chunks, 0 chunk by chunk. Unset: the engine's rule. "
     "The --prompt-order option sets it."},
    {"ds4-moe-token", Switch, DSV41, Experimental,
     "On by default: a one-token window uses the token expert path. 0 uses the window path, with the same bits."},
    {"ds4-mx-pf", Int, DSV41, Experimental,
     "Sets how many bytes the CPU lane prefetches ahead in its matrix kernels. Default 0."},
    {"ds4-mx-tier", Text, DSV41, Experimental,
     "Names the CPU vector tier to use instead of the measured one, if the CPU supports it."},
    {"ds4-no-light", Switch, DSV41, Experimental,
     "1 sends every expert set through the GEMM tiles instead of the light kernels. Off by default."},
    {"ds4-no-tc", Switch, DSV41, Experimental,
     "1 turns off the tensor-core and matrix-core paths of the IQ kernels. Off by default."},
    {"ds4-pick", Text, DSV41, Experimental,
     "Set to adaptive to let the prompt choose between chunked and window paths by itself. Unset: fixed rule."},
    {"ds4-pick-min", Text, DSV41, Experimental,
     "Sets the prompt length, in tokens, from which the chunked pass is used. Default 96."},
    {"ds4-prof", Switch, DSV41, Debug, "Prints where the CPU lane's and the decode's time goes. Off by default."},
    {"ds4-prof-sync", Switch, DSV41, Debug,
     "Syncs the host clock at each profiling mark so the profile times are exact. Off by default."},
    {"ds4-prompt-skip", Int, DSV41, Default,
     "Sets the prompt layer-skip mode: 0 off, 1 on, 2 keeps only one window. Default 1; ds4-yoco wins."},
    {"ds4-quant-nodedup", Switch, DSV41, Experimental,
     "Turns off the merging of identical activation quantizations. Off by default (merging is on)."},
    {"ds4-quant-single", Switch, DSV41, Experimental,
     "Quantizes activations one item at a time instead of in one batch. Off by default."},
    {"ds4-readers", Int, DSV41, Experimental,
     "Sets the number of threads reading experts for the prompt flow. Default 8."},
    {"ds4-restore-points", Int, DSV41, Default,
     "Sets how many restore points one prompt keeps. The managed start sets it; the engine alone keeps 4."},
    {"ds4-ring-mb", Int, DSV41, Experimental,
     "Sets the staging ring size in MiB. Unset: automatic. The value link sizes it from the GPU link speed."},
    {"ds4-spec-q", Number, DSV41, Experimental,
     "Sets the quantile of the likely-expert list that is read ahead in the prompt flow. Default 0.9."},
    {"ds4-spec-waste", Number, DSV41, Experimental,
     "Sets the share of early expert reads that may go unused before they pause. Default 0.2."},
    {"ds4-sync", Switch, DSV41, Experimental, "Runs decode synchronously, without the async path. Off by default."},
    {"ds4-test-sample-fail", Int, DSV41, Debug,
     "Makes the Nth sample of a run fail like a CUDA error would, to test error handling. Default 0, off."},
    {"ds4-topk", Int, DSV41, Debug,
     "For tests: uses this many routed experts per token, if between 1 and the model's count. Default 0, off."},
    {"ds4-warm", Switch, DSV41, Experimental,
     "On by default: warms the expert caches in the background after loading. 0 turns it off."},
    {"ds4-win-submit", Switch, DSV41, Experimental,
     "On Windows, on by default: polls the stream to push queued kernel work out to the GPU. 0 turns it off."},
    {"ds4-windows", Switch, DSV41, Experimental,
     "Uses the window prompt path instead of the chunked path. Off by default."},
    {"ds4-yoco", Int, DSV41, Experimental,
     "Sets the prompt layer-skip mode on one GPU: 0 off, 1 on, 2 keeps only one window. Default 1."},
    {"ds4-yoco-keep", Int, DSV41, Experimental,
     "Sets how many rows the skipped layers replay, at least one window. Default 0: the full span."},
    // ---- Tests, parity and bench programs
    {"bench-qmixed", Switch, Tests, Debug,
     "Makes the fused GR benchmark also produce the Q8 image of the mixed output. Off by default."},
    {"grp-keep-going", Switch, Tests, Debug, "Makes the GR parity test continue after a mismatch. Off by default."},
    {"grp-reps", Int, Tests, Debug, "Sets the repetitions of the GR parity test. Default 200."},
};

/// Gets the negative of whole number `value` from 0 to INT32_MAX ("7": "-7"; "0" stays); any other text as it is, for
/// the reader to refuse or take as it is.
std::string negate(std::string_view value) {
    const std::string v(value);
    char* end = nullptr;
    errno = 0;
    const long long n = std::strtoll(v.c_str(), &end, 10);
    return end != v.c_str() && *end == '\0' && errno == 0 && n >= 0 && n <= INT32_MAX ? std::to_string(-n) : v;
}

/// A setting's default as short text, which --list-settings gives for the app's model configuration editor: a value,
/// or a few words where the engine works it out. A Shared entry applies to every engine without its own.
struct SettingDefault {
    const char* name;
    SettingOwner owner;
    const char* value;
};

/// The defaults of the settings that the app's editor shows, by name; each is in kSettings (checked below).
constexpr SettingDefault kDefaults[] = {
    {"adapt-overlap", Qwen38, "on"},
    {"adapt-overlap", DSV41, "off"},
    {"batch-groups", Shared, "1"},
    {"concurrent", Shared, "--batch, or 3"},
    {"conversation-idle-seconds", Shared, "66"},
    {"copy-back", Shared, "auto"},
    {"decode-share-percent", Shared, "50"},
    {"disk-skip-hack", Shared, "0"},
    {"draft-confidence-pct", Qwen38, "0"},
    {"draft-confidence-pct", DSV41, "50"},
    {"draft-cumulative-pct", Qwen38, "0"},
    {"draft-cumulative-pct", DSV41, "per card"},
    {"draft-rule", Qwen38, "exact"},
    {"draft-rule", DSV41, "speculative"},
    {"drafter", Shared, "auto"},
    {"ds4-async-t", DSV41, "8"},
    {"expert-drop-pct-hack", Shared, "0"},
    {"expert-skip-hack", Qwen38, "per model and card"},
    {"expert-skip-hack", DSV41, "0"},
    {"gpu-mib", Shared, "the GPU's free memory"},
    {"lookahead", Shared, "from the drafter"},
    {"lookup-chain", Shared, "0"},
    {"max-context-live", Shared, "max-context"},
    {"ram-mib", Shared, "the free RAM"},
    {"route-prior-pct", Shared, "0"},
    {"rows", Shared, "8"},
    {"save-on-shutdown", Shared, "off"},
    {"ssd-pause-mib", Shared, "8192"},
    {"step-profile", Shared, "off"},
    {"suffix-draft", Shared, "0"},
    {"tokens-max", Shared, "max-context"},
    {"tokens-min", Shared, "8192"},
    {"vram-conversations", Shared, "per card"},
    {"vram-reserve-mib", Shared, "256"},
};

/// Gets the first setting that kDefaults names and kSettings does not list (nullptr: none).
constexpr const char* find_unlisted_default() {
    for (const SettingDefault& d : kDefaults)
        if (std::none_of(std::begin(kSettings), std::end(kSettings),
                         [&](const SettingInfo& s) { return std::string_view(s.name) == d.name; }))
            return d.name;
    return nullptr;
}
static_assert(find_unlisted_default() == nullptr, "kDefaults names a setting that kSettings does not list");

/// Gets the default of setting `name` in the engine of `owner` from kDefaults ("" if it gives none).
const char* find_default(std::string_view name, SettingOwner owner) {
    const char* shared = "";
    for (const SettingDefault& d : kDefaults) {
        if (name != d.name)
            continue;
        if (d.owner == owner)
            return d.value;
        if (d.owner == Shared)
            shared = d.value;
    }
    return shared;
}

constexpr SettingAlias kAliases[] = {
    // older names of engine options: the old engines' (strata-dsv41, strata-q36), and the Qwen engines' --prefill and
    // --native, which older presets have and the app still writes (app/src/base/settings.ts)
    {"reserve-mib", "vram-reserve-mib", true},
    {"eos", "eos-ids", true},
    {"slots", "batch", true},
    {"n", "max-new", true},
    {"ctx", "max-context", true},
    {"chunk", "prefill-chunk", true},
    {"prefill", "prefill-chunk", true},
    {"native", "model", true},
    // keep each token's top R experts: expert-skip-hack -R (0 stays 0, off)
    {"route-tail-skip", "expert-skip-hack", true, negate},
};

/// Gets the alias called `name` among `aliases`, or nullptr.
const SettingAlias* find_alias(std::string_view name, std::span<const SettingAlias> aliases = kAliases) {
    const auto it = std::find_if(aliases.begin(), aliases.end(),
                                 [&](const SettingAlias& a) { return name == a.name; });
    return it != aliases.end() ? &*it : nullptr;
}

/// Gets the primary setting's value for `value` given under alias `a`.
std::string get_primary_value(const SettingAlias& a, std::string_view value) {
    return a.convert != nullptr ? a.convert(value) : std::string(value);
}

/// Gives each listed setting the value of an alias's variable when its own variable has none (the primary wins when
/// both have one, with a warning naming both).
void take_alias_variables(const std::string& program, std::span<const SettingAlias> aliases) {
    for (const SettingAlias& a : aliases) {
        const char* value = find_setting(a.primary) != nullptr ? settings().text(a.name) : nullptr;
        if (value == nullptr)
            continue;
        if (settings().text(a.primary) == nullptr)
            settings().set(a.primary, get_primary_value(a, value).c_str());
        else
            std::fprintf(stderr, "warning: %s: %s and %s are both set; using %s\n", program.c_str(),
                         get_variable_name(a.name).c_str(), get_variable_name(a.primary).c_str(),
                         get_variable_name(a.primary).c_str());
    }
}

/// Tells whether `text` is a value of a switch, so that a bare switch option does not take the next argument.
bool is_switch_word(std::string_view text) {
    return text.size() == 1 && std::string_view("01yYnN").find(text[0]) != std::string_view::npos;
}

}  // namespace

const SettingInfo* find_setting(std::string_view name) {
    const auto it = std::find_if(std::begin(kSettings), std::end(kSettings),
                                 [&](const SettingInfo& s) { return name == s.name; });
    return it != std::end(kSettings) ? &*it : nullptr;
}

std::pair<std::string, std::string> get_primary_setting(std::string_view name, std::string_view value) {
    const SettingAlias* a = find_alias(name);
    return a != nullptr ? std::pair(std::string(a->primary), get_primary_value(*a, value))
                        : std::pair(std::string(name), std::string(value));
}

const char* get_primary_option(const char* option) {
    static const std::vector<std::string> primaries = [] {
        std::vector<std::string> v;
        for (const SettingAlias& a : kAliases)
            v.push_back(std::string("--") + a.primary);
        return v;
    }();
    const std::string_view arg = option;
    const SettingAlias* a = arg.starts_with("--") ? find_alias(arg.substr(2)) : nullptr;
    return a != nullptr ? primaries[a - kAliases].c_str() : option;
}

bool print_settings_if_asked(int argc, char** argv, std::string_view program) {
    if (std::none_of(argv + 1, argv + argc, [](const char* a) { return std::string_view(a) == "--list-settings"; }))
        return false;
    std::fputs(get_settings_listing(program).c_str(), stdout);
    return true;
}

std::string get_settings_listing(std::string_view program) {
    static constexpr const char* kKinds[] = {"switch", "int", "number", "text"};
    static constexpr const char* kStatuses[] = {"default", "opt-in", "rollback", "experimental", "debug", "retired"};
    const SettingOwner own = program == "strata-qwen4" ? Qwen38 : program == "strata-ds41" ? DSV41 : Shared;
    std::string out;
    for (const SettingInfo& s : kSettings)
        if ((s.owner == Shared || s.owner == own) && s.status != Retired)
            out += std::string(s.name) + '\t' + kKinds[(int) s.kind] + '\t' + kStatuses[(int) s.status] + '\t' +
                   (s.live ? '1' : '0') + '\t' + s.doc + '\t' + find_default(s.name, own) + '\n';
    return out;
}

bool take_setting_args(int& argc, char** argv, const std::string& program) {
    return take_setting_args(argc, argv, program, kAliases);
}

bool take_setting_args(int& argc, char** argv, const std::string& program, std::span<const SettingAlias> aliases) {
    take_alias_variables(program, aliases);
    std::map<std::string, std::string, std::less<>> given;   // each setting given here, by the spelling used
    int out = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        const size_t eq = arg.find('=');
        const std::string spelled(arg.starts_with("--") ? arg.substr(2, eq == arg.npos ? arg.npos : eq - 2) : "");
        const SettingAlias* alias = find_alias(spelled, aliases);
        const std::string name = alias != nullptr ? alias->primary : spelled;
        const SettingInfo* s = is_setting_name(name) ? find_setting(name) : nullptr;
        if (s == nullptr || s->status == Retired) {
            argv[out++] = argv[i];
            continue;
        }
        std::string value;
        if (eq != arg.npos)
            value = arg.substr(eq + 1);
        else if (s->kind == Switch)
            value = i + 1 < argc && is_switch_word(argv[i + 1]) ? argv[++i] : "1";
        else if (i + 1 < argc && !std::string_view(argv[i + 1]).starts_with("--"))
            value = argv[++i];
        else {
            std::fprintf(stderr, "error: %s: --%s needs a value\n", program.c_str(), spelled.c_str());
            return false;
        }
        if (const auto [it, first] = given.emplace(name, spelled); !first && it->second != spelled)
            std::fprintf(stderr, "warning: %s: --%s and --%s are both given; using --%s\n", program.c_str(),
                         it->second.c_str(), spelled.c_str(), spelled.c_str());
        settings().set(name.c_str(), (alias != nullptr ? get_primary_value(*alias, value) : value).c_str());
    }
    argc = out;
    argv[argc] = nullptr;
    return true;
}

void report_unknown_settings(const std::string& program) {
    std::string unknown;
    for (const std::string& variable : settings().variable_names()) {
        if (!variable.starts_with("STRATA_") && !variable.starts_with("DS4_"))
            continue;
        std::string name = get_setting_name(variable);
        if (name.empty())
            name = variable;
        if (const SettingAlias* a = find_alias(name))
            name = a->primary;
        const SettingInfo* s = find_setting(name);
        if (s == nullptr || s->status == Retired) {
            const std::string renamed = "STRATA_" + variable;   // the DS4_* names became STRATA_DS4_*
            unknown += (unknown.empty() ? "" : ", ") + variable;
            if (variable.starts_with("DS4_") && find_setting(get_setting_name(renamed)) != nullptr)
                unknown += " (now " + renamed + ")";
        }
    }
    if (!unknown.empty())
        std::fprintf(stderr, "warning: %s: no Strata program reads these settings (misspelt, retired, or from another "
                             "version): %s\n", program.c_str(), unknown.c_str());
}

}  // namespace strata
