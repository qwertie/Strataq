# Engine notes: the page-pool engines (shared by Qwen and DeepSeek)

Part of [ENGINE_NOTES.md](ENGINE_NOTES.md), which lists all the parts.

## The page-pool engines

Qwen3.8 and Qwen4 run on `strata-qwen4`, DeepSeek on `strata-ds41`. The per-session engines they replaced (`strata`
and `strata-dsv41`) are gone from Strataq; measurements below that name them are from before.

These engines have live memory settings in the Memory panel, several conversations at once, pausing conversations
in RAM or on disk, saved sessions, and layer splitting. DeepSeek's layer split is still under test (D9 in
[MEMORY_MANAGER_PLAN.md](MEMORY_MANAGER_PLAN.md)). `--tp` is not available in `strata-ds41`. The pools are set with
`--gpu-mib` and `--ram-mib` in the model configuration's `args`, or live from the Memory panel; `tokens-min` and
`tokens-max` bound the token pages kept in the pools.

### Batch groups

`--batch-groups G` moves groups of conversations through separate GPU stages of a layer split, so that different cards
work on different groups at once. `1`, the default, keeps the synchronous step. `auto` selects the largest divisor of
the live Conversations at once value up to the number of stages; an explicit number that does not divide that value
runs one group. Rows per step and lookahead apply within each group; MTP, suffix lookup and pictures use the same
acceptance and row-sharing rules as the synchronous step.

How a wave runs: graphs, sampler space and conversation pages are prepared before any group launches. The shared
scheduler serves each occupied stage without blocking on another. It drains the whole wave before sampling, before
accepted prefixes are committed and before it returns to the command loop, so pauses, restores, pool changes and cut
moves happen with no groups in flight. Group waves do not teach the drafter's single-conversation timing, since their
time covers several groups. In `strata-ds41`, layer ownership is read at launch, so a cut move applies to the next
wave. An engine opened with DSpark support uses synchronous steps, even while drafting is off, because rollback
scratch is shared across groups; `--dspark none` keeps the group path.

Checks so far, all on one physical GPU (Radeon 8060S, Windows HIP), so none measures a two-card gain:

- DeepSeek (4 November 2026; 2.00 pack, two stages at cut 20, 1K context, 4 GiB pools): all 18 rounds at two, three
  and four conversations matched standalone with groups 1, 2 and auto. A longer prompt matched standalone through
  RAM/disk restores, pool resizing, concurrency 4 -> 2 -> 4 and a cut move 10 -> 20. With DSpark forced to verify,
  concurrency 1 -> 2 -> 1 matched in all six rounds. Details:
  [the local report](../benchmarks/bespoke/ds41-groups-20261104/README.md).
- Qwen3.8 IQ3_S (3 November 2026; two stages on GPU 0, `--layer-split 24 --split-device 0`, 2 GiB pools, 400
  experts, drafting off): standalone and concurrent answers matched with `1` and `auto`; one round gave 2.216
  aggregate tok/s with `1` and 2.220 with `auto`. Concurrent answers with MTP, pictures, RAM-pool changes while
  decoding, SSD pause/resume, a restored saved file and seeded sampling with penalties matched standalone.
- Failed: a three-conversation picture answer after earlier rounds differed from standalone, in the pre-change build
  too. A suffix-only picture request with live concurrency 2 -> 1 -> 2 differed with groups at output token 38 (it
  repeated a colour instead of ending; the restored logits gave 19.817 for `white` against 19.693 for the end token).
  One grouped story run differed after three tokens while a repeat passed. The causes are unresolved, so concurrent
  answers are not promised to equal standalone ones. The old `strata` engine also differed from standalone in batch
  (story, output token 186, `--batch 3`, 8K context).

Still needed: `strata-qwen4` on an NVIDIA PC with two cards, in both card orders, comparing `--batch-groups 1` with
`auto`: four conversations, a cut at layer 24, `--expert-cache 400`, no drafting; four 96-token standalone answers
must equal two rounds of concurrent answers; speed counts tokens after the last admission; the engine must report two
stages occupied together. Record identity failures apart from speeds.

### Drafting

A step checks a window of rows: the conversation's next token and guesses of the tokens after it. The guesses come from
the model's drafter or from a **lookup** in the conversation's own text, which takes no GPU time:

- What followed an earlier repeat of the last tokens (`--suffix-draft N`: of at least N; `SuffixDrafter`).
- How a repeating layout goes on (`propose_series`): after `{"id": 7}, {"id": 8}, {"id": 9},` it guesses
  `{"id": 10}`. The method is Basalt-Ampere's. It needs three blocks of the same length, of at most 256 tokens.

Lookups are on by default (`--suffix-draft 3`) in `strata-qwen4` and `strata-nemochonk` when a drafter is there, and
off (`0`) otherwise, as they forgo early launch, which must know the next step's rows. A conversation that decodes alone
may check a lookup in up to `--lookup-rows` rows (default and maximum: 16; on CUDA a build with `STRATA_WINDOW_MAX_T=8`
stays at 8); among others it has its share of `--rows`.

The `WindowPlanner` chooses each window by the time it measured (`DraftPolicy` explains the rule):

- A guess of the drafter joins if the chance that it and all before it are kept, times the time a token takes, is more
  than the time of one more row. If a token takes 6 ms and a row 3 ms, that is a chance above 1/2. The chances come from
  the share of kept guesses with about the same drafter probability. `--spec-cost 0` turns this off, and it is off in
  `strata-ds41`. `--lookahead` (default 7), `--rows`, `--mtp-max-t` and the confidence limits (`--draft-confidence-pct`,
  `--draft-cumulative-pct`; request keys `dspark_conf`, `dspark_cum` / `spec_cum`, `spec`) still cap it.
- A lookup is checked instead of asking the drafter when it should write more tokens per millisecond.
- The drafter makes at least one guess in every step without a lookup, also where none pays.

Steps of one conversation teach the costs; steps of several only teach the shares of kept guesses. A new conversation
starts with the costs that the last one learned.

Sampled requests look up too under the draft rules `exact` and `speculative`, and it does not change what their answers
are drawn from. (The other rules keep a guess that is merely likely enough. A lookup guesses that the text repeats
itself, so with them it would make answers repeat themselves more.) A lookup's guess is fixed before
anything is drawn, so a row keeps it as often as it would draw that token (`step_test` and `row_sampler_test` check the
distributions). For the same reason the planner chooses a lookup before the drafter runs, and learns from a step only
once no later step draws for its positions again. In `strata-ds41`, only greedy requests look up.

`--lookup-chain K` / `--lookup-chain-min M` append lookup guesses to the drafter's in greedy requests.

`--lookahead 0` turns all drafting off; `--drafter off` only the model drafter. `--drafter auto`, the default, loads
the model drafter while a row of each step is free for its guesses and the GPUs' memory settings exceed 20% of the
model's weights (`kAutoDrafterMinGpuShare`, a first guess, not measured), and gives its memory to the experts
otherwise. The engine decides before it is ready, then switches once the decision has disagreed with the drafter's
state for 50 generated tokens. The Memory panel's Drafter list combines the model drafter, the suffix drafter and
lookup after the model's guesses (`--lookup-chain 1`), six choices in all. It sends only the settings a choice
changes.

**Draft acceptance** (`--draft-rule`) decides which guesses a sampled request keeps. A greedy request always compares
its guesses with the most likely token. `exact` keeps a guess only when it is the token the model draws without
guesses, so the answers are those of decoding without drafts. `speculative` keeps a guess with probability
min(1, p/q) and otherwise draws from what is left of p (Leviathan et al. 2023, Chen et al. 2023): each token is still
distributed as the model's own draw, though the words can differ from `exact`'s. Three rules keep more guesses and
change the answers: `typical` (Medusa's typical acceptance, ε = 0.09, δ = 0.3), `top-<N>` (N from 1 to 99; a guess
inside the top N% of the probability, or at least as likely as the model's own draw) and `lower-temperature` (only
the latter). Defaults: `exact` in `strata-qwen4`, `speculative` in `strata-ds41`. Both engines decide in
`pick_verified_token` (`engine/include/strata/common/kernels/draft_rule.hpp`). How much each rule changes speed has
not been measured.

In `strata-ds41`, switching the drafter (`set drafter=off|on`) also releases and reloads DSpark's dense
tensors, trading whole pool chunks against them. `--drafter off` and `--dspark off` start with those tensors released;
`--dspark none` loads no DSpark and cannot turn it on live. A request's `spec=0` turns proposals off for that
request. Recent trunk taps stay in each conversation's fixed pool region beside the DSpark rings, so they travel with
pauses and checkpoints and
the rings can be rebuilt after a reload: 7,864,320 bytes a conversation for the tested pack, plus the checkpoint
copies in RAM. Measured on Windows HIP, Strix Halo, the IQ2_XXS pack, 8,192 context, `--gpu-mib 10240`: switching off
released 752,205,056 dense bytes and the GPU pool grew by 536,739,840 (chunk rounding); switching on restored both, in
two cycles. Greedy continuations across on/off switches, pause/resume and rewind matched uninterrupted tokens. A
switch sent during a legacy `GEN` request in that test waited until `DONE`; this did not test a live switch between
decode steps.

In `strata-qwen4`, the MTP draft layer's 512 experts (1.32 MiB each, 675 MiB in all) live in the last card's page
pool, ranked before the card's own experts ("Drafter / Layer 48" in the Memory panel). Only its dense weights (about
130 MiB) are an allocation of their own, traded against pool chunks. Switching the drafter on pushes the card's least
ranked experts out, and its experts load between steps; off gives their pages back. A guess whose step routes to a
draft expert not in VRAM leaves it out when `--expert-skip-hack` would leave out such an expert of the model;
otherwise the guesses end before that step. Neither changes the answers: every guess is still checked. The draft
layer's routings count toward its experts' popularity, so the adaptive tier swaps its popular experts back in. A draft
layer that does not load at start is switched off with a warning. Measured on Strix Halo (Windows, HIP), IQ3_S, one
greedy 160-token request, twice each: 123 of 169-170 guesses accepted, 3.9-4.3 s of decode against 6.3-6.8 s with the
drafter off; switching it on again loaded its experts in 2.1 s.

DeepSeek offers DSpark guesses when several conversations share a step: one batched drafter forward and one trunk
verification pass, the step dividing `--rows` among them. Each request rebuilds its own token index from its full
prompt, including after pauses and restores; learned costs follow the conversation through pauses and are rebuilt
after a restart.

### DeepSeek drafting and concurrency measurements

All on Strix Halo, Windows, HIP.

- D7 (IQ2_XXS pack, 8,192 context, DSpark on, 1,200 trunk and 384 drafter experts on the GPU, two alternating rounds
  of 64 tokens): story / code / count decoded at 3.62 / 4.06 / 7.92 tok/s* with `strata-dsv41` and 3.80 / 4.79 /
  9.41 with `strata-ds41`. Equal expert totals placed different experts on the GPU.
- Commit `ff7e608e` (same pack, 48 GiB GPU and 6 GiB RAM pools, adaptive placement, DSpark off, 64-token code / story
  / count answers): three conversations gave 8.98 / 10.38 aggregate tok/s* in two rounds, against 6.69 / 7.51 for
  one (+34-38%). With DSpark on, three were slower than one (7.10 / 7.15 against 8.61 / 7.55); that build did not
  draft in mixed-conversation steps. Sources: D7, D8 and M12 in [MEMORY_MANAGER_PLAN.md](MEMORY_MANAGER_PLAN.md).
- Concurrent DSpark drafting (5 November 2026, IST-DAS 2.00 bpw, 256-token greedy answers, 49.99 GiB GPU pools,
  24.74 / 35.74 GiB RAM pools): the best DSpark-on rates were 7.83 tok/s (three conversations, `--rows 5`) and
  10.54 tok/s (three, `--rows 4`). Two conversations gave 5.97 / 8.24 with `--rows 4`, 5.41 / 7.33 with `--rows 5`.
  At `--rows 8`, one batched drafter forward took 35.56 / 40.97 / 53.08 ms for one / two / three conversations.
  The owner reports 96-99 °C under load, without per-round logs. Concurrent and live 1 -> 2 -> 1 answers matched
  standalone through 256 tokens in a fixed-placement suite. Details:
  [batched drafting report](../benchmarks/bespoke/2026-11-05-ds41-drafting/README.md).
- DeepSeek's page-pool engine against the engine it replaced, 2026-11-26:
  [report](../benchmarks/bespoke/2026-11-26-ds41-old-vs-new/README.md).

\* on Windows (users have seen Strix Halo much faster on Linux)

## Quantization coverage of the page-pool engines (4 November 2026)

The page-pool engines share the model loaders, quantization readers and kernels of the engines they replaced. The app
makes each model's pack from its GGUF files on the first load (`app/src/packs/qwen38-pack.ts` for `qwen4exp`,
`deepseek-pack.ts` for `deepseek41`); the models and quants it offers are in `data/downloadable-models.json`. The Qwen
pack keeps the experts in the GGUF; it adds `hadamard.txt` for models stored rotated and `experts.bin` for NVFP4.

At the kernel level, Qwen shares Q4_0/Q4_1, Q5_0/Q5_1, Q2_K/Q3_K/Q4_K/Q5_K/Q6_K, Q8_0, IQ1_M, IQ2_XXS/IQ2_XS/IQ2_S,
IQ3_XXS/IQ3_S, IQ4_NL/IQ4_XS, Q2_0, NVFP4 and trellis 144/145/146 (Q6_K depends on the build option). DeepSeek shares
MXFP4, the IQ and K-quant expert kernels, and experimental TQK6/TQK7 and TQK5X/TQK4X/TQK5T/TQK4T. Kernel coverage does
not establish that a given export has the required dense tensors, geometry or metadata.

Inference was checked on 4 November 2026 only for Qwen3.8 IQ3_S and DeepSeek IST-DAS 2.00 bpw (Windows HIP, Strix
Halo): two 8-token greedy answers matched between the old and new engines, and a concurrent pair matched standalone
(Qwen: 6 GiB GPU / 1 GiB RAM pools, 480 GPU experts; DeepSeek: 4 / 1 GiB, 200 GPU experts, DSpark off). These are
correctness checks, not speed comparisons. Every other quant (Q2_0, the other IST and Unsloth sets, Gyro, Coder,
NVFP4, Hadamard-folded APR, DeepSeek's EXL3) was covered then only by reader tests, not by inference.

## Guessing a layer's experts early (7 December 2026)

Before building an expert prefetcher we measured how well a layer's routed experts can be guessed while earlier layers
still run. The debug setting `route-log FILE` writes each decoded token's router inputs and expert picks (strata-ds41:
also where each expert was); it needs one row a step (`--lookahead 0`; strata-qwen4 then launches no window early). The
guesses were scored offline: a later layer's router (from the GGUF) applied to an earlier input. Each layer's own
router on its logged input gave back 100% of the logged picks.

Measured on the Ryzen AI Max+ 395 (Windows, HIP), 95a10d577, 8 prompts (2 code, 3 prose, 3 chat), greedy, 128 tokens
each. Qwen3.8 IQ3_S with every expert on the GPU and no drafter (1,056 rows). DeepSeek V4.1 IST-DAS 2.00 bpw with
`--gpu-mib 57000 --ram-mib 36864 --dspark none` and a fixed expert profile (1,024 tokens; 5 experts a token): its
picks were on the GPU 85.0%, in RAM 13.2% and on the SSD 1.8% (3.7 reads, 31.4 MB a token). "Misses" are the picks
that would be fetched: DeepSeek's SSD reads; for Qwen, the picks outside a simulated 13 GiB GPU pool filled in the
expert profile's order (6,851 of 24,576 experts; 254 misses, 521 MB a token). "Used" is the share of the guessed
misses that the layer then picked. Layers 2 and up; widths are top-k of the guessing router.

| Guess | Qwen: picks / misses caught, used | DeepSeek: picks / SSD reads caught, used |
| --- | --- | --- |
| Next layer's router on this layer's MoE input, top k | 67.9% / 68.8%, 64.2% | 75.2% / 52.5%, 27.8% |
| The same, top 2k | 85.4% / 86.9%, 37.3% | 89.8% / 76.4%, 7.9% |
| Next layer's router on its own attention input | 61.6% / 54.8%, 59.9% | 71.9% / 58.8%, 20.9% |
| Two layers ahead (router on this layer's MoE input), top k | 58.2% / 58.4%, 53.7% | 67.9% / 44.5%, 17.6% |
| The same layer's picks for the previous token | 36.8% / 41.7%, 41.6% | 37.3% / 0%, - |
| The expert profile's top k of the layer | 6.4% | 8.8% |

In bytes a token, top k one layer ahead: Qwen 346 MB of misses caught and 192 MB guessed in vain; DeepSeek 15.4 MB
caught and 38.9 MB read in vain. DeepSeek's SSD reads are its hardest picks to guess: an expert just read from the SSD
stays in the RAM pool, so an SSD read is an expert's first use in a while. Of the wasted SSD guesses, the same layer
used 1.8% within the next token and 18.5% within 64 tokens. Rescaling the input by the two layers' norm weights
changed nothing (under 0.4 points).

Lead time against fetch time, DeepSeek (a start without the log, same prompts, `ds4-prof` and `ds4-lane-prof`,
13.2-16.4 tok/s): the GPU's work is about 1.2 ms a layer (attention 25.4-26.0 ms a token, routing 8.9-9.3, experts
before the CPU wait 9.3-10.7, between layers 1.3-5.4); the CPU wait was 9.5-20.7 ms and the SSD fetch 8.2-18.9 ms a
token. One expert of 7.7-10.2 MB takes 2.4-4.6 ms at the engine's 2.2-3.2 GB/s, longer than a layer. A simple model
(one read queue, the logged misses a token, the measured layer times; an estimate, not a measurement) gives: a perfect
guess one layer ahead saves 3.6 ms a token, two layers ahead 6.5-6.7 ms. The top-k router guess saves 1.2-3.1 ms if
wasted reads cost nothing, and costs 4.6-10.2 ms more if they queue with the needed reads. Qwen over PCIe 3.0 x16
(12 GB/s, every miss copied, simulated 13 and 21 GiB pools; the 3080's GPU time a layer not measured, 0.3 and 0.6 ms
tried): a perfect next-layer guess saves 6.2-12.4 ms a token; the top-k guess, with its wasted copies, is 8.9 ms
slower to 0.1 ms faster, since the link is already the bottleneck (521 MB a token is 43 ms). The simulated pool is a
crude stand-in for the NVIDIA PC, where the 3060 holds some layers and the adaptive tier learns, so fewer experts miss
there.

What existed: the old engine's opt-in `RouterLookahead` (in `engine/src/core/expert_source.cpp` until December 2026)
was the first guess above, on the CPU, and fed the file tier's read-ahead and the Foresight swap space (`--fs-slots`);
strata-qwen4 never ran it. Upstream's DeepSeek Metal engine had a GPU version of the same guess (e527bfefc,
`DS4_LOOKAHEAD`), measured slower there. The expert profile, the adaptive tier, `--copy-back` and `--route-prior-pct`
place or favour experts; none guess ahead.

What follows: an SSD prefetcher for DeepSeek on this PC is not worth building with these guesses (at most about 3 ms of
61-76 ms a token, and a loss once wasted reads compete with needed ones). For Qwen on a card that misses many experts,
the next-layer guess is good enough to try, but only with a byte budget the link has room for beside the needed
copies; measure it on the NVIDIA PC (the old `RouterLookahead` and Foresight swap are in the git history).
