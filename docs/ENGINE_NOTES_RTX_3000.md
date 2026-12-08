# Engine notes: RTX 3000 cards (3080 + 3060)

Part of [ENGINE_NOTES.md](ENGINE_NOTES.md), which lists all the parts.

## An RTX 3080 and an RTX 3060 on one PC (4 December 2026)

The PC has an RTX 3080 20 GB on PCIe 3.0 x16 and an RTX 3060 12 GB on a PCIe 3.0 x4 slot behind the chipset (2.8 GB/s
measured), a Ryzen 5 5600G, 46 GB of RAM and a WD SN570 SSD on PCIe 3.0 x4 (2.6 GB/s for random 2 MB reads). It runs
Linux with driver 595.112. The model is Qwen3.8 on strata-qwen4, with greedy answers.

**The layer split.** Both cards, IQ3_S, 400-token answers, one or two starts per value:

| Layers on the 3060 | Decode tok/s | 37K-token prompt tok/s |
| --- | ---: | ---: |
| 4 (what `auto` chose) | 32.7, 30.0 | 1,273, 1,203 |
| 8 | 35.2, 36.7 | 1,346, 1,288 |
| 10 | 36.2 | 1,268 |
| 12 | 31.5 | 1,115 |
| 16 | 30.8 | 1,078 |

With 4 layers, the 3060 used only 3.7 of the 10.4 GiB it had free. Up to 10 layers it holds every expert of its layers,
so its narrow link carries only the hand-off. From 12 layers on, it misses experts and reads them over that link. The
best split gives the card on the narrow link as many layers as it can hold every expert of: 8 layers decoded about 15%
faster here than `auto`. On an unequal pair, try a few splits once, with long prompts as well as short ones.

**Where the SSD speed matters.** The 3080 alone, with 11.5 GB free. The experts that neither the card nor RAM holds are
read from the SSD, for every prompt and less often while the answer is written.

- **IQ3_S:** 13 to 16 GiB of its experts were on the SSD only. An 8.6K-token prompt read about 24 GB from the SSD and ran
  at 740 to 930 tok/s, so prompts are limited by the SSD. Answers read about 2.5 MB a token and decoded at 21 tok/s; the
  SSD costs about 2% of that.
- **Q2_0:** it fits in VRAM and RAM. The same prompt read under 1 GB (the lookup table) and ran at 1,300 to 1,370 tok/s.
  Answers decoded at 38.7 tok/s.

**Where the CPU lane's time goes (7 December 2026).** IQ3_S on strata-qwen4, the 3080 alone and the 8-layer split, the
app's A/B prompts. The setting `lane-timeline=FILE` writes one line per CPU-lane request: when each step started and
ended, and each pool thread's first task, last task and busy time. A request with CPU work had 3.4 experts (5.3
token rows, 7.0 MB). With the changes below it takes a median of about 250 µs, 220 of them in the pool; the GPU's work
between two requests takes a median of 270 µs.

- The pool ran a layer as two batches (gate and up rows, then down rows) with a wait and a one-thread quantization
  between them. Its 6 threads were busy for 81-89% of a batch; most of the rest was the end of each batch, while some
  threads had nothing left to take. One batch per layer (`pool-dep`, as upstream Strata does since 0.1.63) keeps them
  busy for 97%: 0.093 → 0.083 ms an expert.
- On this PC the kernel's clock source is the HPET, so each `std::chrono::steady_clock::now()` is a 1.6 µs system call
  (a coarse clock reads in 6.5 ns). The lane's path read it about 20 times a layer. Diagnostics, timeouts and the
  page pool's recency stamps now use a coarse clock, and unused timers are gone. An expert use in the RAM page pool
  searched its trees from the root six times (2.4 µs a use); it now keeps where the expert's entries are and starts
  from the page the RAM pool knows (1.5 µs a use).
- What is left: the kernels themselves (busy 0.079 ms an expert, 26 GB/s; kq_cpu_bench predicts about the same for
  this mix of 1-, 2- and 3-token experts), about 30 µs a layer of serial work on the lane (planning, quantizing the
  inputs, building the jobs, adding the rows) and 7 precise clock reads a layer for the statistics.
- Tried and dropped: SMT siblings as extra pool workers (`--pool-cores 1-5,7-11`) made decode about 40% slower; 36 or
  12 tasks a phase instead of 18 were slower; huge pages for the experts' memory gave 0.5-1% in kq_cpu_bench.

A/B, base 12f9f8c12 against the change, A B B A, three chat answers per start:

| Setup | CPU ms an expert | Decode tok/s (median of 6) |
| --- | ---: | ---: |
| 3080 alone, first A/B | 0.094 → 0.079 | 61.2 → 63.2 |
| 3080 alone, second A/B | 0.094, 0.107 → 0.095, 0.081 | 58.4 → 63.8 |
| 8-layer split, first A/B | 0.097 → 0.083 | 61.3 → 59.8 |
| 8-layer split, second A/B | 0.097 → 0.085 | 57.7 → 60.7 |

Decode moves 5-10% between starts on this PC, so only the CPU time an expert is clear in two rounds. The first A/B's
build had the one-batch layer and the clock changes but not the page pool's; parity `--exact` against 12f9f8c12
passes for `cpu`, `mix20` and `gpu_stream`.

**The lane's leftovers (7 December 2026, later).** Same PC, pack and prompts, against 5e93a3852. Each change keeps
every bit (parity `--exact`: `cpu`, `mix20`, `gpu_stream`).

- The 9 layers whose down rows are Q2_0 still ran as two batches, with the pool's threads busy for 85-88% of each.
  They now run as one batch too: pool time an expert at those layers 89.7 → 70.7 µs with the 3080 alone, 95.0 → 74.0
  µs with the 8-layer split (lane timeline, one start each; the clock change below was in the same build).
- The GPU host thread waits for each layer's answer on the lane's SMT sibling and read the precise clock once every
  1024 pauses: 100,000-190,000 system calls a second (counted with an `LD_PRELOAD` clock_gettime counter). The token
  path's timers now read the time stamp counter (`fast_now_ns`, Linux x86 only). CPU ms an expert 0.080 → 0.077
  alone and 0.084 → 0.081 split (A B B A, profile totals); the lane's serial steps got faster too (planning 12.0 →
  10.7 µs, input quantization 5.8 → 4.3, adding the rows 4.8 → 3.3, medians alone).
- The lane's thread had no current GPU, so each request's `cudaGetDevice` took ~8 µs (3.9 µs in a test program, 0.024
  after `cudaSetDevice`). The lane now sets its GPU when it starts: planning 10.7 → 1.6 µs a request alone (the split
  switched devices already and stays at 6 µs).
- Left as they are, each under ~1% of a ~650 µs layer (a request and the GPU's work after it): quantizing the inputs
  (4.3 µs), adding the rows (3.3 µs) and the RAM page pool's expert use (`blob()` takes 1.8 µs an expert, ~5 experts a
  request).
- Seen but not changed: with the 8-layer split about 20% of lane requests spend over 0.5 ms building their jobs (under
  1% with the 3080 alone). That start drops the experts the GPU evicts (`--copy-back auto` chose it: copying back 3.3
  GB/s against the SSD's 3.5), so these are probably reads from the SSD (not confirmed).

## The GPU's own plan on one card (7 December 2026)

Since 2026-12-04 one card can plan for itself which missing experts it reads over PCIe, instead of waiting in each
layer for the CPU's plan (`gpu-expert-plan`). Measured with Qwen3.8 IQ3_S, `STRATA_GPU_EXPERT_PLAN=0` against the
default, standard benchmark settings:

| Setup | GPU plan | CPU plan | Rounds |
|---|---|---|---|
| RTX 3080 alone (nixos) | decode 45.9, prompt 1,300 tok/s | 46.5, 1,293 | 2 |
| RTX 3060 alone (nixos) | decode 18.9, prompt 366 | 17.2 (-8.8%), 367 | 2 |
| Strix Halo, all experts on the GPU (`--gpu-mib 55800`) | decode 46.8, prompt 8K 714 | 46.3, 724 | 2 |
| Strix Halo, half the experts (`--gpu-mib 29700`) | ms a token per chat: 25.4-35.1 | 24.7-30.0, faster in 6 of 6 | 4 |

So the GPU's plan stays the default on a discrete card, and an integrated GPU now has the CPU plan by default
(`is_gpu_plan_chosen`). On the Strix Halo with half the experts, the CPU's plan sent many more experts to the GPU's
pool (10,600-24,000 a chat against 1,300-2,000).

## RTX 3000 cards against upstream's defaults (7 December 2026)

Upstream Strata turns on about 17 switches by default on sm_86 cards; Strataq turns on 7. Each missing one that
Strataq has was tried on the nixos PC's RTX 3080 + RTX 3060 split (Qwen3.8 IQ3_S, 2 rounds, decode 54.8 and prompt
888 tok/s without them). None was faster, so none became a default:

| Switch | Decode | Prompt | Answers |
|---|---|---|---|
| `STRATA_EXP_MODE=8` | 52.1 | 883 | same |
| `STRATA_LFUSE=1` | 54.4 | 879 | same |
| `STRATA_GDN_TC=1` + `STRATA_GDN_CONVL2=2` | 51.8 | 892 | changed |
| `DEQUANT_SIDE`, `PLE_COMPACT`, `PLE_COPY_STREAM`, `HC_UPMIX` together | 52.9 | 883 | changed |
| `STRATA_ADAPT_OVERLAP=off` (Strataq's own, for contrast) | 46.8 (-14.5%) | 886 | same |

- **Fused prompt kernels** (`pf-fused`), each card alone: 1K prompts 365 -> 387 tok/s on the 3080 and 89 -> 93 on the
  3060, 4K to 16K within 1%; per layer they are 1.4x faster than MMQ at 2K-token chunks, so the expert math is not
  what limits long prompts. They are now an sm_86 default. On the Strix Halo they never run for IQ3_S: its experts
  take the dequantize + GEMM path at 1K and 8K alike.
- **Upstream's one-token CPU rows** (`cpu-iq-all-exact1`, ggml's AVX2 dot with Q8_K activations), on the Ryzen 5 5600G
  of that PC: 2-31% faster per expert than the Q8F rows in the micro-bench, but decode on the 3060 alone 19.13 ->
  19.14 tok/s and on the 3080 alone within noise (4 rounds each). Not taken; the branch `exact1-experiment` was deleted.
- **CPU prompt share** on one card, on against off: 3080 158/124 tok/s at 264 tokens, 443/291 at 1K, 666/561 at 2K;
  3060 45/26, 113/63, 172/123. It stays on. Short prompts on one card stay slow even so (1K tokens: 2.8 s on the 3080,
  9 s on the 3060); the cause is not known yet.
