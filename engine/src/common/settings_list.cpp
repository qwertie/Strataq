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
    {"b6-mmvq-rows", Int, Shared, Default,
     "Sets the row mode of the B6 quantized matrix-vector kernel. The per-card defaults set 1 on sm_86."},
    {"bf16-tc", Int, Shared, Default,
     "Chooses the BF16 GEMM path: 0 cuBLAS (default), 1 FP16 tensor cores on Turing (sm_75), "
     "2 forced FP16 (test override on any card)."},
    {"df-pdl", Int, Shared, Default,
     "Sets programmatic dependent launch in window graphs: 0 off, 1 or 2 on. Unset: on for sm_120 cards."},
    {"dma-batch", Int, Shared, OptIn,
     "Sets batched DMA copies: 0 off, 1 or 2 on. The default comes from the call site (0)."},
    {"exp-mode", Int, Shared, OptIn,
     "Picks the expert kernel mode by number (for example 8 on sm_75). Unset: the card's default."},
    {"expdec", Switch, Shared, Default,
     "Uses the expert decode kernels for gate/up. The per-card defaults turn it on for gfx12."},
    {"expdec-down", Switch, Shared, Default,
     "Also uses the expert decode kernel for the down rows. The per-card defaults turn it on for gfx12."},
    {"expdec-dr", Int, Shared, Default, "Sets down rows per lane in the expert decode kernel: 1, 2 or 4. Default 4."},
    {"expdec-r", Int, Shared, Default, "Sets gate/up rows per lane in the expert decode kernel: 1 or 2. Default 1."},
    {"expert-v2", Switch, Shared, Default,
     "Uses the S26 expert kernels for IQ3_S gate/up. The per-card defaults turn it on for gfx1151."},
    {"expert-v2k", Switch, Shared, OptIn,
     "Uses the V2 K-quant expert kernels. On for gfx12 and Windows gfx1151; 1 turns it on elsewhere, 0 off."},
    {"gdn-chunked", Int, Shared, Default,
     "Sets the chunked GDN prompt scan: 1 on, 0 off. The per-card defaults turn it on for gfx12 on Linux."},
    {"gpu-experts-only", Switch, Shared, OptIn,
     "Paged engines: the GPUs compute every routed expert, those their pools lack from the RAM pool's copies; "
     "for app/scripts/model-parity.ts' gpu_stream. Off by default."},
    {"gu-swiglu", Switch, Shared, Default,
     "Uses the 16-lane gate/up SwiGLU path. On for compute capability 12.0 and sm_86 defaults; 0 turns it off."},
    {"hip-prompt-f16", Switch, Shared, OptIn,
     "Runs the prompt's 16-bit GEMMs in FP16 on HIP (about 2x faster on gfx103x, not bit-identical). Off."},
    {"hip-vmm", Switch, Shared, Default,
     "Uses HIP virtual memory management where the device supports it. On by default; 0 turns it off."},
    {"hipblaslt-table", Text, Shared, Default,
     "Chooses the hipBLASLt tuning table: on, off or auto. Found automatically on gfx1151."},
    {"hipblaslt-tuning", Text, Shared, OptIn, "Names the hipBLASLt tuning table file to use."},
    {"io-threads", Int, Shared, Default,
     "Sets how many threads issue expert-file reads (1 to 64); larger values give no gain."},
    {"iq-prefetch", Int, Shared, Default,
     "Sets the CPU prefetch distance in bytes for IQ expert rows; 0 turns it off. Default 2048."},
    {"iq-stage-grid", Switch, Shared, Default,
     "Stages the IQ codebook tables in shared memory on the GPU. On by default; 0 turns it off."},
    {"iq4-w4a8", Int, Shared, OptIn,
     "Turns on the int8 W4A8 kernel for IQ4 prompt experts (1 or 2 picks the config); off by default."},
    {"measure-memory", Switch, Shared, OptIn,
     "Measures the read speed of the RAM and of each GPU's memory at start and prints them (the benchmark script "
     "reads them). Off by default."},
    {"mmq-direct", Int, Shared, OptIn,
     "Reads converted expert slots in place for the prompt MMQ (1 or 2 picks the mode); needs the MMQ build."},
    {"mmq-kq", Switch, Shared, Default,
     "Turns on the MMQ prompt path for K-quant experts. The per-card defaults set it for NVIDIA cc 8 and up."},
    {"mmvf-rows", Switch, Shared, Default,
     "Uses the multi-row bf16 mmvf kernel for 2 to 8 tokens. The per-card defaults turn it on for gfx1151."},
    {"mmvq-il-120", Switch, Shared, Default,
     "Gives big sm_120 cards their own interleaved-mmvq row table. On by default; 0 uses the shared table."},
    {"mmvq-il-q3k", Switch, Shared, Default,
     "Uses the interleaved mmvq rows for Q3_K. On by default; 0 keeps the older kernels."},
    {"mmvq-il-rows", Text, Shared, OptIn,
     "Overrides the interleaved mmvq row table with entries type:ncols:r0,r1,r2,r3,r4 split by semicolons. "
     "The five numbers are row classes below 2048, 4096, 8192, 12288 and above; each is 0, 1, 2 or 4."},
    {"mmvq-il-t1", Switch, Shared, Default,
     "Uses the one-column interleaved mmvq rows. On by default; 0 turns them off."},
    {"mmvq-il-wide", Switch, Shared, Default,
     "Uses interleaved mmvq rows for 5 to 8 columns where a card has a table. On by default; 0 turns it off."},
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
    {"nvfp4-prefetch", Int, Shared, Default,
     "Sets the CPU prefetch distance in bytes for NVFP4 rows; 0 turns it off. Default 2048."},
    {"pcie-min1", Switch, Shared, OptIn,
     "Gives the PCIe lane at least one expert miss per layer when there are 2 or more misses. Off by default."},
    {"peer-no-p2p", Switch, Shared, OptIn,
     "Treats a GPU pair as having no peer-to-peer access, a workaround for peer-mode faults. Off by default."},
    {"pf-bk64", Switch, Shared, Default,
     "Uses the BK 64 wide-shape prompt GEMM kernel on HIP. On by default; 0 uses BK 32 (same results)."},
    {"pf-f16", Switch, Shared, Default,
     "Uses F16 prompt kernels for covered formats on gfx11, over the fused path. On for gfx1151 on Windows."},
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
    {"pf-fused-ws", Switch, Shared, OptIn,
     "Turns on the warp-specialised variant of the fused IQ expert prefill kernel. Off by default."},
    {"pf-gemm", Switch, Shared, Default,
     "Uses the prefill GEMM path, switching paths for long prompts. Per-card defaults turn it on for gfx1151."},
    {"pf-pad", Switch, Shared, Default, "Pads the prefill GEMM shapes. The per-card defaults turn it on for gfx1151."},
    {"pf-switch-min-t", Int, Shared, OptIn,
     "Sets the prompt length in tokens below which prefill keeps the default numerics. Default 0."},
    {"prefill-mmq", Switch, Qwen38, OptIn,
     "Uses the integer matrix-multiply (MMQ) kernels for prefill. Qwen3.8 reads it as on by default; 0 is off."},
    {"prefill-nvfp4", Text, Shared, Default,
     "Picks the NVFP4 prefill expert mode (for example w4a4). The per-card defaults set it for sm_121."},
    {"q50-512-min", Int, Shared, Default, "Sets the minimum for the Q5_0 512-wide CPU expert path. Default 2."},
    {"q6-packed", Switch, Shared, Default,
     "Uses the packed Q6 weight layout. The per-card defaults turn it on for gfx1151; setup turns it on too."},
    {"q8-mma", Switch, Shared, Default,
     "Runs Q8_0 products of several tokens on int8 tensor cores (the same bits). 1 forces it for every shape, 0 turns "
     "it off; unset uses it where it is faster on RTX 30 and 40 cards."},
    {"q8-packed", Switch, Shared, Default,
     "Uses the packed Q8 weight layout. The per-card defaults turn it on for gfx1151; setup turns it on too."},
    {"read-ahead", Switch, Shared, Default, "Reads model files ahead of use. On by default; 0 turns it off."},
    {"remote-zerocopy", Switch, Shared, Default,
     "Sends remote-expert data without an extra copy. On by default; 0 turns it off."},
    {"rocblas-tuning", Text, Shared, OptIn,
     "Points rocBLAS at a folder of tuned GEMM solutions. Setup sets it to the tools hip folder."},
    {"rocblas-verbose", Switch, Shared, OptIn,
     "Prints which rocBLAS or hipBLASLt solution each GEMM uses. Off by default."},
    {"select-wmma", Switch, Shared, Default,
     "Uses WMMA for the attention token-select kernel. The per-card defaults turn it on for gfx1151."},
    {"sm120-perf", Switch, Shared, OptIn, "Turns on the bit-exact sm_120 kernel set. On by default; 0 turns it off."},
    {"sm75-exp", Switch, Shared, OptIn,
     "Turing: reads the decode experts' gate/up in the tensor-core layout. Follows sm75-perf when unset."},
    {"sm75-il", Switch, Shared, OptIn,
     "Turing: uses the interleaved decode kernels' own row table. Follows sm75-perf when unset."},
    {"sm75-perf", Switch, Shared, OptIn,
     "Turns on the ported sm_75 (Turing) kernel set. Off by default; 1 turns it on."},
    {"small-unr", Int, Shared, Default,
     "Sets the unroll count of small-batch kernels. The per-card defaults set 3 for gfx12 and gfx1151."},
    {"spec-cost", Switch, Shared, Default,
     "Checks only the drafted tokens that pay by the measured step times. On by default in strata-qwen4 and "
     "strata-nemochonk."},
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
    {"tq-isa", Text, Shared, OptIn, "Picks the instruction set for the TQ (Gyro) CPU kernels, given as text."},
    {"tsum", Switch, Shared, Default,
     "Uses the tree-sum reduction in matrix-vector kernels. Per-card defaults turn it on for gfx12, gfx1151."},
    {"uma-headroom-gib", Int, Shared, OptIn,
     "Sets the RAM in GiB kept free on shared-memory (UMA) systems. Default 6."},
    {"vram-free", Text, Shared, OptIn, "Overrides the free VRAM the expert cache sees; the value is read as text."},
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
    {"lookahead", Int, Shared, Default,
     "Sets how many drafted tokens a conversation's step checks at most. Default: 7 in strata-qwen4 and "
     "strata-nemochonk, else the drafter's.", true},
    {"lookup-chain", Int, Shared, Default,
     "Sets how many tokens a lookup in the conversation may draft (0 to 7). Default 0, off.", true},
    {"lookup-chain-min", Int, Shared, Default, "Sets the shortest match a lookup drafts from. Default 3."},
    {"lookup-rows", Int, Shared, Default,
     "Sets the most rows of a step (1 to 16) that check what a lookup found, for a conversation that decodes alone. "
     "Default 16.", true},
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
     "Lets a card compute experts of other cards' layers in one hop: auto, on or off. Default auto. With layer-split "
     "auto, off makes Qwen4-35B-A3B and Mistral 5 Nano split the layers instead of having one card run them all."},
    {"route-prior-pct", Int, Shared, Experimental,
     "Treats experts already on the GPU as this many percent more likely when a token's experts are picked. "
     "Changes answers. Default 0.", true},
    {"rows", Int, Shared, Default, "Sets the rows one step runs for all its conversations and drafts; a lone conversation's lookups have "
     "lookup-rows in strata-qwen4 and strata-nemochonk.", true},
    {"save-on-shutdown", Text, Shared, Default,
     "Saves the conversations to the SSD when the engine ends, for the next start: on or off. Default off.", true},
    {"ssd-pause-mib", Int, Shared, Default,
     "Sets the SSD space paused conversations may take in MiB. Default 8192.", true},
    {"step-profile", Text, Shared, Debug,
     "Prints how long each decode step's host work took, by part: on or off. Default off.", true},
    {"suffix-draft", Int, Shared, Default,
     "Sets the least repeated context a prompt lookup drafts from; above 0 it also continues tables and lists. "
     "Default: 3 beside a drafter in strata-qwen4 and strata-nemochonk, else 0, off.", true},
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
    {"attn-daily", Switch, Qwen38, Default,
     "Forces the Daily decode attention kernel on (1) or off (0); the per-card defaults turn it on for sm_86."},
    {"attn-lanecell", Switch, Qwen38, Default,
     "Scores attention one cell per thread; the per-card defaults turn it on for gfx12 and gfx1151."},
    {"attn-merge-v2", Switch, Qwen38, Default,
     "Picks the attention merge kernel: 1 the v2, 0 the first. Unset, it follows attn-daily."},
    {"attn-pre75", Switch, Qwen38, OptIn,
     "Runs the faster pre-Turing attention kernel; 0 turns it off, 1 also uses it on other wave32 AMD cards."},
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
    {"draft-screen", Switch, Qwen38, Default,
     "Scores a drafter's Q8_0 output layer from a 2-bit copy of it and computes only the best rows exactly. On by "
     "default on NVIDIA cards; 0 reads every weight."},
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
    {"embed-vram", Switch, Qwen38, OptIn,
     "Keeps the embedding table in VRAM when it fits with 512 MiB spare, for slow PCIe links. Off by default."},
    {"expert-profile-save", Text, Qwen38, OptIn,
     "Adds the experts' use counted while serving to the profile file at this path when the engine stops (if "
     "save-expert-profile is on), and ranks its experts by their use, for --expert-profile at the next start. Off "
     "unless set (the app sets it)."},
    {"fuse-wait", Int, Qwen38, Default,
     "Folds copy waits into kernels: 1 both, 2 the plan only, 0 none; on by default for sm_60 and Turing."},
    {"gdn-commit-split", Switch, Qwen38, Default,
     "On by default; 0 turns off the split GDN commit kernels and commits layer by layer."},
    {"gdn-convl2", Int, Qwen38, Default,
     "Sets the fused GDN conv mode (1 fused, 2 wide); the engine sets 2 on Linux CUDA. 0 turns it off."},
    {"gdn-head", Switch, Qwen38, Default,
     "Uses the four-lanes-per-column GDN recurrence on AMD; the per-card defaults set it for gfx12, gfx1151."},
    {"gdn-noy", Switch, Qwen38, Default,
     "Writes the delta-net output with a separate norm kernel. Per-card defaults turn it on for gfx12, gfx1151."},
    {"gdn-pp", Int, Qwen38, Default,
     "Picks the pipelined delta-net recurrence variant (2 = 2-column). Per-card defaults set 2 for gfx12."},
    {"gdn-split", Switch, Qwen38, Default,
     "Uses split delta-net kernels that hold more tokens per thread. Per-card defaults turn it on for gfx1151."},
    {"gdn-fused", Switch, Qwen38, Default,
     "Runs a prompt's delta-net convolution, scan and norm in one tensor-core pass. On: Qwen4-35B-A3B on sm_86."},
    {"gdn-tc", Switch, Qwen38, Default,
     "Runs the chunked delta-net scan on tensor cores for long prompt chunks. On by default for Linux CUDA."},
    {"gfx12-ring", Switch, Qwen38, OptIn,
     "On by default; 0 goes back to the shallower expert staging ring for prompts on gfx12 cards."},
    {"gfx906-attn-query-swizzle", Switch, Qwen38, OptIn,
     "Turns on the query-swizzle decode attention kernel for gfx906 with an INT8 K/V cache. Off by default."},
    {"gfx906-attn-reduce12", Switch, Qwen38, OptIn,
     "Turns on the 12-way reduction decode attention kernel on gfx906 (needs the swizzle). Off by default."},
    {"gpu-expert-plan", Switch, Qwen38, Rollback,
     "One GPU plans each layer's experts itself: those in its pool and its pcie-frac share of the others. On by "
     "default on a discrete GPU, off on an integrated one; 0 has the CPU plan them, as on a layer split.", true},
    {"gr-down-tg", Int, Qwen38, OptIn,
     "Sets the thread-group split (1 to 3) of the fused down projection; 2 measured +2.4%. Default by launch."},
    {"gr-q32-g", Int, Qwen38, Default,
     "Sets the q8_1 groups per block in the fused Q8 down read (1, 2, 4, 8). Default 1; gfx12 default 2."},
    {"gr-q8-pfs", Switch, Qwen38, Default,
     "Uses the prefetching variant of the fast Q8 down kernel. Per-card defaults turn it on for gfx12, gfx1151."},
    {"gr-r2", Int, Qwen38, Default,
     "Sets the down rows per warp (1, 2 or 4) for 5 to 8 token launches; 0 uses the generic kernels. Default 2."},
    {"gr-split", Switch, Qwen38, OptIn,
     "Turns on the K-split down read on gfx906 (about 3% faster, not bitwise equal). Off by default."},
    {"gr-up75", Switch, Qwen38, Default,
     "Forces the 75-column fused up kernel on (1) or off (0). Per-card defaults turn it on for sm_86, sm_60."},
    {"graph-prio", Switch, Qwen38, OptIn,
     "Gives the verify graph's side-stream nodes their own priorities on CUDA. Off by default; unused on HIP."},
    {"handoff-pipe", Int, Qwen38, OptIn,
     "Splits the layer-split hand-off into N pieces (2 to 16) so the next stage starts earlier. Off by default."},
    {"hc-q8", Switch, Qwen38, Default,
     "Reads the hyper-connection projections as Q8_0 (1, 0, auto). Auto: on for HIP gfx1151 and gfx12 (unless "
     "gfx12-defaults=0) and, on NVIDIA cards, for a file that stores them so; else off."},
    {"hc-req8", Switch, Qwen38, OptIn,
     "Requantizes the hyper-connection projections to int8 at load to save VRAM; changes output. Off."},
    {"hc-upmix", Switch, Qwen38, Default,
     "Turns on the hyper-connection up-mix prompt path. Per-card defaults: gfx1151 (Windows), sm_86, sm_121."},
    {"hcd-exact", Switch, Qwen38, Default,
     "Uses a matrix-core kernel for the hyper-connection down projection, bitwise like hipBLASLt. On: gfx1151."},
    {"head-host", Switch, Qwen38, OptIn,
     "Puts the output head in mapped pinned host memory to save VRAM (slower). Off; used if VRAM is short."},
    {"head-host-off", Switch, Qwen38, Default,
     "Refuses to start instead of moving the output head to host memory when VRAM is short. Off by default."},
    {"hip-wmma", Switch, Qwen38, Default,
     "Uses matrix-core prompt attention on AMD: 1 forces, 0 off, auto by size. On for gfx1151 on Windows."},
    {"hip-wmma-min-q", Int, Qwen38, OptIn,
     "Sets the least prompt rows for the auto pick of the matrix-core prompt attention. Default 64."},
    {"host-core", Text, Qwen38, OptIn,
     "Picks the host thread's core: first (the default), last, or sibling (the first core's other thread)."},
    {"io-prefetch", Switch, Qwen38, OptIn,
     "Reads predicted experts ahead on I/O threads (file tier). On by default on Linux; 0 off, 1 forces on."},
    {"kv-host-dma", Switch, Qwen38, OptIn,
     "Copies streamed K/V blocks to host memory with one DMA per chunk on AMD. Off; CUDA never."},
    {"kv-host-register", Switch, Qwen38, OptIn,
     "Registers the K/V host buffer (1) instead of allocating it pinned (0). Default 1 under WSL2, else 0."},
    {"kv-prefetch", Switch, Qwen38, OptIn,
     "Stages the next streamed layer's K/V prefix on its own stream. Off by default (slower on an RTX 5070)."},
    {"kv-rot", Switch, Qwen38, OptIn, "Applies the Hadamard rotation to INT8 K/V, as --kv q4_0 does. Off by default."},
    {"lfuse", Switch, Qwen38, Default,
     "Fuses the per-layer verify steps into fewer launches. Off by default; per-card defaults: gfx1151."},
    {"lfuse-gate", Switch, Qwen38, Default, "On by default; 0 turns off the gate step of the fused per-layer verify."},
    {"lfuse-pair", Switch, Qwen38, Default,
     "On by default; 0 turns off the paired step of the fused per-layer verify, and on RTX 30 and 40 cards the shared "
     "expert's gate and up products in one launch."},
    {"lm-hip", Switch, Qwen38, OptIn,
     "Lets AMD builds use the layer-major prompt path, which has so far been run on NVIDIA. Off by default."},
    {"lm-prefetch", Switch, Qwen38, Default,
     "On by default; 0 stops the layer-major prompt path from prefetching a layer's streamed experts."},
    {"memory-limit-mib", Int, Qwen38, OptIn,
     "Sets the RAM in MiB that the engine's container may use, when it cannot see its limit. Default 0: none."},
    {"mmq-group-sort", Switch, Qwen38, OptIn,
     "Sorts the prompt MMQ's expert groups so full groups give the same bits. Off by default."},
    {"mtp-hip-prio", Switch, Qwen38, Default,
     "Gives the drafter its own high-priority queue on AMD. On by default on some cards; 0 or 1 forces it."},
    {"owned-price", Text, Qwen38, OptIn,
     "Set to exact to size the expert cache with the prompt path's real buffer allocations."},
    {"pa-fast", Switch, Qwen38, Default,
     "Uses single-FP16 q and p in prompt attention. The per-card defaults turn it on for gfx1151 and gfx1103."},
    {"pa-v2t", Switch, Qwen38, OptIn,
     "Uses the v2 prompt attention kernel with register staging on Turing. Off by default; changes answers."},
    {"pcie-auto-canon", Switch, Qwen38, OptIn,
     "Turns on the canonical automatic PCIe share on Windows CUDA. Off by default (3% slower on an RTX 5070)."},
    {"pcie-frac", Number, Qwen38, Default,
     "Sets the share, 0 to 1, of each layer's experts missing from the GPU's pool that the GPU reads from the RAM "
     "pool; the CPU computes the others. Default: 1 on an integrated GPU, else from a probe of the link.", true},
    {"pcie-frac-default", Text, Qwen38, OptIn,
     "Set to old to keep the earlier starting PCIe share (the probe only) instead of the newer per-card start."},
    {"peer-hot", Number, Qwen38, Default,
     "Sets the fraction of the hottest experts the peer card gets first. Default 0.45; 0 turns it off."},
    {"peer-hot-at", Int, Qwen38, Default,
     "Sets how many top-ranked experts the peer hot split looks at. Default 8700."},
    {"pf-batch", Int, Qwen38, OptIn,
     "Launches up to N experts per prompt kernel launch (bitwise same output). Default 0 (off)."},
    {"pf-dm16", Switch, Qwen38, Default,
     "Writes prompt down rows as FP16 for the combine. The per-card defaults turn it on for gfx1151 (Windows)."},
    {"pf-group-scratch", Switch, Qwen38, Default,
     "Sizes the prompt path's expert scratch per expert group to save VRAM. On: Qwen4-35B-A3B on sm_86."},
    {"pf-hc-region", Switch, Qwen38, OptIn,
     "Lets the hyper-connection read's scratch share the attention/MoE region to save VRAM. Off by default."},
    {"pf-narrow-residual", Switch, Qwen38, Default,
     "Keeps a prompt chunk's residual rows in BF16 between the layers. On: Qwen4-35B-A3B on sm_86."},
    {"pf-tiles", Switch, Qwen38, Default,
     "Runs a long prompt chunk's Q6_K and Q8_0 experts on FP16 tensor cores, not MMQ. On: Qwen4-35B-A3B on sm_86."},
    {"pf-peer-cpu", Switch, Qwen38, OptIn,
     "Lets the CPU share short prompts with the peer prompt path. Off by default."},
    {"piped-concurrent", Switch, Qwen38, OptIn,
     "Reads a prompt on its own thread while the slot groups keep decoding in the pipeline. Off by default."},
    {"piped-concurrent-prio", Switch, Qwen38, OptIn,
     "Gives the decode windows top stream priority during concurrent prompts. On by default; 0 turns it off."},
    {"ple-auto-ram", Switch, Qwen38, Default,
     "Keeps the n-gram table in RAM when it fits and --ple-io is not given. On by default; 0 turns it off."},
    {"ple-batch", Switch, Qwen38, Default,
     "Batches the PLE post-ops of the prompt path. The per-card defaults turn it on for gfx1151."},
    {"ple-compact", Switch, Qwen38, OptIn,
     "Sends PLE rows raw and dequantizes them on the card (bitwise same output). Off by default."},
    {"ple-copy-stream", Switch, Qwen38, OptIn,
     "Copies the PLE rows on their own stream, falling back safely. Off by default."},
    {"ple-read-ahead", Switch, Qwen38, Default,
     "Reads a prompt's n-gram rows from the SSD as soon as the prompt is known. On by default."},
    {"pool-cores", Text, Qwen38, OptIn,
     "Pins the CPU pool workers to this list of logical processors, in order. Experimental; off by default."},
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
    {"prefill-lm-margin-mib", Int, Qwen38, Default,
     "Sets the VRAM margin (MiB) kept free by the layer-major prompt. Default 96 (512 when on by default)."},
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
    {"prefill-warm", Switch, Qwen38, Default,
     "Runs a warm-up product while the expert arena loads. On by default; 0 turns it off; skipped on mixed HIP."},
    {"primary-device", Int, Qwen38, OptIn, "Picks which visible GPU is the primary one (Windows). Default 0."},
    {"prompt-attn-imma", Switch, Qwen38, OptIn,
     "Uses int8 tensor cores for int8-KV prompt attention. 0 or 1 forces it; unset follows the card."},
    {"prompt-attn-union", Switch, Qwen38, Default,
     "Reads the cells of eight neighbouring tokens once in Qwen4-35B-A3B's prompt attention. On by default (CUDA)."},
    {"qfuse", Switch, Qwen38, Default,
     "Has the producing kernels write the q8_1 activation images directly. The gfx1151 defaults turn it on."},
    {"qsa-cluster", Switch, Qwen38, OptIn,
     "Uses a CTA cluster per query for short sparse-attention calls on sm_90+. On by default; 0 turns it off."},
    {"qsa-rows", Switch, Qwen38, Default,
     "Computes several window rows per sparse-attention launch. The sm_86 defaults turn it on."},
    {"qsa-slots", Switch, Qwen38, Default,
     "Computes several batch slots rows in one launch. On with 2+ slots on Linux CUDA and gfx1151 Windows."},
    {"ram-keep-gib", Number, Qwen38, OptIn,
     "Sets the RAM in GiB to keep free for other programs in RAM modes. Default 0 (none); the app sets it."},
    {"resident-headroom-gib", Number, Qwen38, OptIn,
     "Sets the RAM in GiB left free when the resident expert copy is sized. Setup sets 6 in some cases."},
    {"route-per-token", Switch, Qwen38, OptIn,
     "Routes expert choice one token at a time instead of batched. Off by default."},
    {"route-prior", Text, Qwen38, OptIn,
     "Sets the bonus that biases expert routing toward resident experts. Unset: none; speed switch uses 1.5."},
    {"route-resident", Number, Qwen38, OptIn,
     "Turns on residency-biased routing with this margin in logits. Off unless set."},
    {"save-expert-profile", Switch, Qwen38, Default,
     "Saves the experts' use to expert-profile-save's file when the engine stops. On by default; 0 leaves it as is."},
    {"scores-halve", Switch, Qwen38, OptIn,
     "Halves the block-scores work in the prompt scorer. 1 on, 0 off; unset picks per card."},
    {"scores-thread-trace", Switch, Qwen38, OptIn,
     "Prints a message once when the four-lanes-per-query block scorer runs. Off by default."},
    {"select-simt", Int, Qwen38, OptIn,
     "Picks the FP32 tiled selection scorer (1 or 2) instead of the tensor-core one. Unset: chosen per card."},
    {"select-two-pass", Switch, Qwen38, OptIn,
     "Uses the two-pass top-k selection for long prompts on CUDA sm_80+. Off by default; 1 turns it on."},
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
    {"spill-off", Switch, Qwen38, OptIn,
     "Skips the layer split's step that retries with fewer cards when memory is short. Off by default."},
    {"split-cpu-share", Switch, Qwen38, Default,
     "Arms the CPU prompt share by default on a layer split of two cards. On by default on CUDA; 0 turns it off."},
    {"split-uniform", Switch, Qwen38, OptIn,
     "Uses one miss cost for every link in the layer split, without per-link scaling. Off by default."},
    {"split-wait-ms", Int, Qwen38, OptIn,
     "Bounds the overlapped split's GPU hand-off wait in ms. Default 30000; 0 means no bound."},
    {"ssd-keepalive-window", Number, Qwen38, Default,
     "Sets the seconds after the last row request during which the SSD keep-alive goes on. Default 60."},
    {"stager-batch", Int, Qwen38, Default,
     "Sets how many neighbouring blobs the stager reads per request. Default 8 with files, else 1."},
    {"stager-sleep", Switch, Qwen38, OptIn,
     "Lets stager threads sleep to use much less CPU, at 5-6% slower prompt reads. 1 on, 0 off."},
    {"stager-ssd", Switch, Qwen38, OptIn,
     "Forces the SSD stager profile on (1) or off (0). Unset: chosen by how much of the pack is cached."},
    {"topk-old", Switch, Qwen38, OptIn,
     "Uses the original top-k kernel instead of the register kernel. Off by default."},
    {"topk-reg-min-blocks", Int, Qwen38, Default,
     "Sets the block count below which the register top-k kernel is not used. Default 7168; gfx1151 uses 4096."},
    {"verify-early-ple-flag", Int, Qwen38, OptIn,
     "Sets when the verifier raises the early PLE flag (0 to 2). The default depends on the build."},
    // ---- DeepSeek V4.1 (strata-ds41)
    {"ds4-async-t", Int, DSV41, Default,
     "Sets the largest decode window, in rows, that runs on the async path. Default 8. With 4, a Strix Halo "
     "decoded 31% faster (engine 0.1.51, 2026-10-25)."},
    {"ds4-graph", Switch, DSV41, OptIn,
     "Captures single-GPU single-token DeepSeek decode into GPU graphs. Off by default; 1 turns it on."},
    {"ds4-hipk", Int, DSV41, Default,
     "On AMD, 0 turns off the matrix-core IQ kernel (SIMT fallback), 1 turns it on, 2 picks another kernel. "
     "On by default on gfx12 and gfx1151."},
    {"ds4-lane-free", Int, DSV41, Default,
     "Sets how many CPU cores the CPU lane leaves free. Default 2; 0 uses them all."},
    {"ds4-layer-major", Switch, DSV41, Default,
     "1 reads a prompt one layer across several chunks, 0 chunk by chunk. Unset: the engine's rule. "
     "The --prompt-order option sets it."},
    {"ds4-prompt-skip", Int, DSV41, Default,
     "Sets the prompt layer-skip mode: 0 off, 1 on, 2 keeps only one window. Default 1; ds4-yoco wins."},
    {"ds4-restore-points", Int, DSV41, Default,
     "Sets how many restore points one prompt keeps. The managed start sets it; the engine alone keeps 4."},
    // ---- Mistral 5 Nano (strata-nemochonk)
    {"cpu-ram-experts", Switch, NemoChonk, Default,
     "In a decode step the CPU computes the experts that are in RAM but not in the GPU, while the GPU runs the rest of "
     "the layer. On by default, but off on an integrated GPU; 0 has the GPU read them from RAM."},
    {"keep-bf16", Switch, NemoChonk, OptIn,
     "Keeps the 16-bit matrices of the model's file. Off: they become 8-bit (Q8_0) as the model loads, which halves "
     "their memory and makes answers faster."},
    // ---- Rollback, Experimental, and Debug settings
#include "settings_list_minor.inc"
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
    {"lookup-rows", Shared, "16"},
    {"max-context-live", Shared, "max-context"},
    {"ram-mib", Shared, "the free RAM"},
    {"route-prior-pct", Shared, "0"},
    {"rows", Shared, "8"},
    {"save-on-shutdown", Shared, "off"},
    {"ssd-pause-mib", Shared, "8192"},
    {"step-profile", Shared, "off"},
    {"suffix-draft", Shared, "3 beside a drafter"},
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
    const SettingOwner own = program == "strata-qwen4"       ? Qwen38
                             : program == "strata-ds41"      ? DSV41
                             : program == "strata-nemochonk" ? NemoChonk
                                                             : Shared;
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
