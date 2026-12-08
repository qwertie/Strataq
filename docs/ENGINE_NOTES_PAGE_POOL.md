# Engine notes: the page-pool engines (shared by Qwen and DeepSeek)

Part of [ENGINE_NOTES.md](ENGINE_NOTES.md), which lists all the parts.

## The page-pool engines

Qwen3.8 runs on `strata-qwen4` and DeepSeek on `strata-ds41`. The engines they replaced (`strata` and `strata-dsv41`)
are gone from Strataq.

These engines have live memory settings in the Memory panel, several conversations at once, pausing conversations
in RAM or on disk, saved sessions, and layer splitting. DeepSeek's layer split is still under test; separate-card
validation remains open in D9. `--tp` is unavailable; DeepSeek uses the shared group scheduler described below.
The server keeps context, GPU selection and `parallel` (starting conversations at once). It logs options it leaves
out. Use `--set gpu-mib=18432 --set ram-mib=8192` to set the pools; `tokens-min` and `tokens-max` bound the token
pages kept in the pools. These are engine options in the config's `args`, also available through `--set`.

`--batch-groups G` moves groups of conversations through separate GPU stages, so that different cards work on
different groups at once. Qwen3.6 (`strata-q36`) does not implement this option.

`strata-qwen4` runs pipeline groups through the shared paged step. `--batch-groups 1` keeps its synchronous
path, which remains the default when the option is omitted. `auto` selects the largest divisor of the live
Conversations at once value up to the number of stages. An explicit number must divide that live value, otherwise
it runs one group. `--batch` sets only the initial concurrency. Rows per step and lookahead apply within each group;
MTP, suffix lookup and pictures use the
same acceptance and row-sharing rules as the synchronous path.

Groups have separate hand-off rows, picture coordinates, sampling histories, deferred commit inputs and MTP
residuals. Graphs, sampler space and conversation pages are prepared before any group launches. The shared
scheduler serves each occupied stage without blocking on another stage. Snapshot copies are polled too. It drains
the whole wave before sampling the saved logits, before accepted prefixes are committed and before
it returns to the serve loop. Pauses, saved restores, pool changes and cut moves therefore happen with no groups
in flight. Deferred commit buffers and MTP residuals count as model scratch outside the page pools. Several
stages can work on different groups within one wave; this version drains between waves. Group waves do not
update the drafter's learned single-conversation timing, since their elapsed time covers several groups.

`strata-ds41` uses the same stage launch/poll interface and scheduler. Its independent rows use the same
conversation bindings as the synchronous batch pass: rings, compressors, page tables, Engram history and absolute
positions. Each group retains its embeddings, Engram rows, attention plans, hand-off rows, logits and DSpark taps.
Compressed-row copies keep separate host buffers for each group and row. The CPU expert mailbox assigns sequences
in stage launch order. Layer ownership is read at launch, so a cut move applies to the next drained wave.
The shared step applies the drafting limit to all conversations in a wave, including singleton groups.
With DSpark loaded, eligible conversations share one batched drafter forward and one trunk verification pass.
Each row reads its conversation's own rings and pages. The existing row budget limits the guesses per conversation;
drafting phases out as conversations consume that budget. An engine opened with DSpark support uses synchronous
steps, including while drafting is switched off, because rollback scratch is shared across stage groups.
`--dspark none` keeps the existing group path. There is no new setting or automatic drafting mode.
The omitted option and `1` still use the synchronous pass. Real two-card identity and speed require measurement;
implementation alone does not establish either.

Local DeepSeek validation (4 November 2026, Ryzen AI MAX+ 395 / Radeon 8060S, HIP gfx1151, one physical GPU,
2.00 pack, two stages at cut 20, 1K context, 4 GiB GPU pools per stage and 4 GiB RAM pool, eight output tokens):
all 18 rounds at two, three and four conversations match standalone and groups 1/2/auto. Mean aggregate rates
for auto were 2.255, 1.981 and 1.814 tokens/s respectively; these short timings are noisy. A longer-prompt run
crossed the first compressor boundary and matched standalone through RAM/disk restores, pool resizing,
concurrency 4 -> 2 -> 4 and a cut move 10 -> 20. A separate DSpark test used a 7.5 GiB last-stage pool and
confidence 0 to force draft verification; concurrency 1 -> 2 -> 1 matched standalone in all six rounds.
A one-group comparison with rebuilt original DeepSeek components showed no consistent regression across
opposite-order short runs. Setup, samples and limits are in
[the local report](../benchmarks/bespoke/ds41-groups-20261104/README.md). None of these runs measures two-card overlap.

A check of strata-qwen4 on an NVIDIA PC with two cards is still needed, in both card orders. It should compare
`--batch-groups 1` with `auto` on two actual cards, using four conversations, a cut at layer 24, the fixed
`--expert-cache 400` budget and no drafting. Four 96-token standalone answers must equal two rounds of concurrent answers. Decode
speed counts tokens emitted after the final admission, excluding prompt reads and earlier tokens. The new
engine must also report two stages occupied together. These checks have not been run on real NVIDIA cards here.

Validation limits (3 November 2026): on Windows HIP, Ryzen AI Max+ 395 / Radeon 8060S, native IQ3_S, two stages on
GPU 0 (`--layer-split 24 --split-device 0`), the two 64-token code/count standalone answers and their concurrent
32-token prefixes matched with `1` and `auto`. Standalone answers matched the saved pre-change binary. With 2 GiB
per stage, 2 GiB RAM, 400 requested experts, no adaptation or PCIe expert work, rows 8 and drafting off, one final
round measured 2.216 aggregate tokens/s with `1`, 2.220 with `auto`. Standalone code/count rates were 3.162/2.864
and 3.000/2.468 respectively. These are same-GPU scheduling checks, not evidence of a two-card gain. In two earlier
rounds, omitting the option measured median 3.080/2.509 tokens/s against the saved binary's 3.043/2.532.
The original `strata.exe`, with its own 2 GiB resident budget, measured 1.985/1.879 median standalone tokens/s
(two rounds). It refuses concurrent batching when both split stages use GPU 0, so its group speed comparison
needs real cards. The resolved cache sizes differ, so this is not an equal-cache old/new speed comparison.
These restricted-memory checks do not establish performance at the owner's normal expert residency.

Passed in the final HIP run: two and four concurrent 16-token answers matched standalone with MTP enabled;
the four included a picture, and two RAM-pool changes completed while decoding. A picture's continuation matched
after an SSD pause/resume and after restoring its saved file in a fresh engine. Seeded sampling with repetition,
frequency and presence penalties also matched standalone for two concurrent 16-token requests with `1` and `2`.
Separate suffix-only runs exercised accepted lookup drafts with two groups, including a picture, without a live
concurrency change. All inference starts checked free commit and physical RAM and had a PID-scoped 16/4 GiB
watchdog; no memory watchdog tripped. The user's server was not used.

Build checks passed for `strata-qwen4`, `strata-ds41`, `strata` and `step_test` on Windows HIP and Linux CUDA 13
(sm_86, compile only). `step_test` passed on both; 57 Python tests and 5 subtests passed for the launcher, NVIDIA
kit and architecture checks. CUDA inference, Metal/SYCL builds and a grouped live cut move were not run here.

Failed checks: exact answer identity is not established for every request sequence. A three-conversation picture
answer after earlier rounds differs from standalone in both the saved pre-change binary and `1`, with identical tokens in those
two builds. A suffix-only picture request with sparse slots and live concurrency 2 -> 1 -> 2 differs with groups:
at output token 38 it repeats a color instead of ending. The corresponding serial control passes, and groups
without that live change pass. The restored logits themselves select the emitted token (19.817 for `white`,
19.693 for the end token); the cause is unresolved. One grouped story run also differed after three tokens while
a repeat passed. The final MTP run's three-conversation picture check also failed. These failures prevent claiming
universal concurrent/standalone identity. Keep the option opt-in while investigating them; a check on NVIDIA cards
should record identity failures separately from the measured speeds.

A separate full-residency old-engine control on 3 November used `--batch 3`, 8K context,
`--resident-budget-gib 4`, no drafting, the seasons/list/story prompts above and two 256-token batch rounds.
The old story differs from standalone at output token 186 in both rounds; seasons and repetition match.
This confirms batch dependence in the original engine too, but does not establish the cause of the new
engine's token-2 story divergence or reproduce the exact sparse-slot/live-group failures above.
At 204,800 context that old three-slot control hit the 3 GiB commit watchdog during startup; the 8K control
completed with all experts on the GPU. The main one-conversation comparison retains 204,800 context.

Both page-pool engines can use greedy prompt lookup with `--suffix-draft 3` (`0`, the default, turns it off).
They use the original Qwen engine's shared `WindowPlanner`, including its measured row costs, lookup acceptance
rates, and `--lookup-chain K` / `--lookup-chain-min M` extension after model drafts. `--mtp-max-t M` caps the
model drafter's window, while `--lookahead` and `--rows` bound all guesses and the step's total work.
`STRATA_SPEC_COST=1` also selects the original planner's probability-based MTP stopping rule; it applies with
suffix drafting both on and off. The model supplies its confidences, and solo steps teach the planner their full
draft, verification and commit time. Joint steps keep acceptance tallies but do not teach solo row costs.
The shared step also applies the configured individual and cumulative confidence floors before the cost choice,
including with cost mode enabled. It reads the existing `dspark_conf`, `dspark_cum` / `spec_cum`, and `spec`
request keys; a negative floor uses the engine's default. Model adapters run their networks, bind state, and
return raw proposals and confidences. DeepSeek's plain step after a rejected model proposal is scheduled here too.
`--lookahead 0` disables all drafting. `--drafter off` switches off only the model drafter. `--drafter auto`, the
default, loads the model drafter while a row of each step is free for its guesses beside the conversations decoding
and the GPUs' memory settings are more than 20% of the model's weights, and gives its memory to the experts
otherwise. The engine decides before it is ready (for one conversation), then switches once the decision has
disagreed with the drafter's state for 50 generated tokens. The 20% is a first guess; it has not been measured.
The Memory panel's Drafter list combines the model drafter, the suffix drafter (`--suffix-draft 3`: a step takes its
guesses instead of the model's where the planner expects them to pay) and lookup after the model's guesses
(`--lookup-chain 1`), six choices in all. It sends only the settings a choice changes, so a `--suffix-draft` or
`--lookup-chain` the engine started with stays unless the choice needs another value.

**Draft acceptance** (`--draft-rule`, the Memory panel's choice of the same name, `CHANGE_SETTINGS draft-rule=`)
decides which guesses a sampled request keeps. A greedy request always compares its guesses with the most likely
token. `exact` keeps a guess only when it is the token the model draws without guesses, so the answers are those of
decoding without drafts. `speculative` keeps a guess with probability min(1, p/q) and otherwise draws from what is
left of p (Leviathan et al. 2023, Chen et al. 2023): each token is still distributed as the model's own draw, so the
answers are as good, though their words can differ from `exact`'s. Three rules keep more guesses and change the
answers: `typical` (Medusa's typical acceptance, ε = 0.09, δ = 0.3) keeps a guess the model finds likely enough,
`top-<N>` (N from 1 to 99; the panel offers 75, 90 and 99) one inside the top N% of the model's probability or at
least as likely as the model's own draw, and `lower-temperature` (top-0) only the latter. A guess they reject is
replaced by the token decoding without guesses writes there. The defaults are each engine's earlier rule: `exact` in
`strata-qwen4`, `speculative` in `strata-ds41`. Both engines decide in one shared function, `pick_verified_token` in
`engine/include/strata/common/kernels/draft_rule.hpp`. How much each rule changes speed has not been measured yet.

In `strata-ds41`, the Memory panel's Drafter switch (`CHANGE_SETTINGS drafter=off|on`) also releases and
reloads DSpark's dense tensors. `--drafter off` and `--dspark off` start with those tensors released;
`--dspark none` loads no DSpark at all. A request's `spec=0` disables proposals for that request only.
The shared memory manager trades whole pool chunks against the dense allocation. The panel separates
Drafter (dense weights) and Drafter experts from the main model's weights and experts.
Recent trunk taps stay in each conversation's fixed pool region, beside the DSpark rings. They travel with
pauses and checkpoints, so the engine can rebuild the rings after loading the tensors again. This adds
7,864,320 bytes per conversation for the tested pack, plus the checkpoint copies in RAM.

In `strata-qwen4`, the MTP draft layer's 512 experts (1.32 MiB each, 675 MiB in all) live in the last card's page
pool, ranked before the card's own experts, and the Memory panel lists them as "Drafter / Layer 48". Only the draft
layer's dense weights (about 130 MiB) are an allocation of their own, traded against pool chunks like DeepSeek's.
Switching the drafter on pushes the card's least ranked experts out to make room, and its experts load between
steps; switching it off gives their pages back. A guess whose step routes to a draft expert that is not in VRAM
leaves it out when `--expert-skip-hack` would leave out such an expert of the model itself; otherwise the guesses end
before that step. `--route-prior-pct` also makes the draft layer prefer its experts in VRAM. Neither changes the
answers: every guess is still checked. The draft layer's routings count toward its experts' popularity as the
model's own do, so the adaptive tier (`--adapt-every`) swaps its popular experts back in; switching the drafter off
clears those counts. A draft layer that does not load at start is switched off with a warning.
Measured on Strix Halo (Radeon 8060S, Windows, HIP), the IQ3_S pack, one greedy request of 160 tokens, twice each:
123 of 169 to 170 guesses accepted with the experts in the pool, 3.9 to 4.3 s of decode against 6.3 to 6.8 s with
the drafter off; switching it on again loaded its experts in 2.1 s.

Measured on Windows HIP, Strix Halo (Radeon 8060S), the IQ2_XXS pack copy, context 8192,
`--gpu-mib 10240 --ram-mib 512 --expert-cache 480 --no-expert-cache --adapt-swaps 0`,
`--dspark-conf 0.65`, and `DS4_COMMIT_CAP_GB=18`: switching off released 752,205,056 dense bytes;
the GPU pool grew from 10,734,796,800 to 11,271,536,640 bytes. Switching on restored the dense allocation
and the original pool size in two cycles. Chunk rounding transfers 536,739,840 bytes into the pool;
the remainder stays available outside it. The panel reports 7,219,445,760 bytes of drafter experts
separately; after refilling they return to that size. A greedy 16-token continuation after on, off,
a different 8-token conversation, and on again matched uninterrupted tokens, including pause/resume
and rewind to the prompt checkpoint. Lowest free commit/physical RAM: 50.37/26.72 GiB.
Startup with `--drafter off` and a continuation checkpoint created while off also passed; the latter
matched after pause/resume. That run kept at least 50.92 GiB free commit and 26.62 GiB free physical RAM.
Switches sent during a single `GEN` were queued until `DONE`; its 32-token answer matched the
uninterrupted answer. This checks safe deferral, not a switch applied inside a decode window.
These checks used stdin/stdout, not the user's server. Logs and the harness are in
`%TEMP%/dspark-memory` and `%TEMP%/dspark-harness.py`. CUDA, real multi-GPU hardware and browser rendering
were not tested. HIP builds of `strata-ds41`, `strata-dsv41` and `strata-qwen4` passed.
DeepSeek can offer DSpark guesses when several conversations share a step. The shared step divides `--rows`
among them; `--batch` and live Conversations at once set the concurrency. Each request rebuilds its
own token index from its full prompt, including after pauses and session restores. Learned costs follow the logical
conversation through in-process pauses; costs are rebuilt after a process restart. Stderr reports suffix and
chained guesses kept and offered per request.


Measured on Strix Halo on Windows, HIP, the IQ2_XXS pack, 8,192 context, D7: with DSpark, 1,200 trunk experts
and 384 drafter experts on the GPU, two alternating rounds of 64 tokens per answer, story / code / count decode
was 3.62 / 4.06 / 7.92 tok/s* with `strata-dsv41`, against 3.80 / 4.79 / 9.41 tok/s* with `strata-ds41`.
The new engine used 18,432 MiB GPU and 8,192 MiB RAM pools; the old engine used `DS4_COMMIT_CAP_GB=26.10`,
`--no-expert-cache --ssd-cache 0`. Both used `--dspark-conf 0.65`. Equal expert totals placed different experts
on the GPU, so this compares those placements too.

On the same hardware and pack on Windows, commit `ff7e608e`, 8,192 context, default adaptive placement,
48 GiB GPU and 6 GiB RAM pools, DSpark off, 64-token code / story / count answers: three conversations gave
8.98 / 10.38 aggregate tok/s* in two rounds, against 6.69 / 7.51 tok/s* for one. That is 34–38% more aggregate
speed. Timing starts after the last admission and excludes prefill. With DSpark on, three were slower than one
(7.10 / 7.15 against 8.61 / 7.55 tok/s*); mixed-conversation steps did not draft in that build.
Sources and limits: [D7, D8 and M12](MEMORY_MANAGER_PLAN.md).

Concurrent DSpark drafting is restored on 5 November 2026. On Windows HIP, Ryzen AI MAX+ 395 / Radeon 8060S,
the IST-DAS 2.00 bpw pack and 256-token greedy answers, the allocator granted 49.99 GiB GPU pools and
24.74 / 35.74 GiB page-locked RAM pools (80.24 / 92.05 decimal GB combined). Across the three-prompt grids,
the highest pooled DSpark-on rates were 7.83 tok/s at three conversations, `--rows 5`, and 10.54 tok/s at
three conversations, `--rows 4`, respectively. Two conversations with `--rows 4` gave 5.97 / 8.24 tok/s;
`--rows 5` gave 5.41 / 7.33. These runs do not establish two conversations with one or two guesses each as
the fastest choice. A reversed-order larger-pool check with two concurrent seasons/repetition answers favored
`--rows 5` at 16.84 tok/s against 14.97 without guesses; it does not compare widths or the full prompt mix.
At `--rows 8`, one batched drafter forward takes 35.56 / 40.97 / 53.08 ms for one / two / three eligible
conversations in the larger working pool; the time grows less than the conversation count.
Each grid cell has at least two measured answers per prompt. The long sequential grids include
adaptive placement, accumulated paused histories and any thermal variation; the owner reports 96–99 °C under load,
without per-round clock or temperature logs. In a separate 32 GiB requested-RAM fixed-placement suite,
concurrent and live 1→2→1 answers match standalone
through 256 tokens; SSD restore also matches. Full ranges, per-conversation draft counts, expert reads,
fresh controls, drafter timings and validation limits are in the
[batched drafting report](../benchmarks/bespoke/2026-11-05-ds41-drafting/README.md).

* on Windows (users have seen Strix Halo much faster on Linux)

## Quantization coverage of the page-pool engines (4 November 2026)

The replacement engines must retain the old engines' model formats. They share the model loaders,
quantization readers and kernels. No pack format is retired in this change; no conversion or download is needed
when selecting a page-pool engine. Source files stay read-only. Keep `--native SHARD1` for Qwen's dense weights
and head, including with a canonical Q2_0 pack. Ready packs also retain their explicit `--native-dense-gguf`,
`--embd-gguf` and `--ple-gguf` paths through server/launcher argument translation.

Inventory from `setup.py`, `terminal/strata_common/catalog.py`, the shared expert-layout reader and both model loaders:

| Family | Model files / quantization | Pack / reader | Local files and validation |
|---|---|---|---|
| Qwen3.8 original ISTA | Q2_0 | Canonical `strata_pack.py` + `pack_index.py`, or native `iq_pack.py` | Absent; canonical verify kernel and source-reader paths retained; inference unverified |
| Qwen3.8 original ISTA | IQ2_XS, IQ3_XXS, IQ3_S | Native expert manifest | IQ3_S present; old/new and concurrent checks below; others unverified |
| Qwen3.8 Coder | IQ1_M, pruned expert count | Native manifest, experts stored as IQ3_S | Absent; reader fixture checks pruned count; inference unverified |
| Qwen3.8 Swift 1.5 | IQ2_XS, IQ3_XXS, IQ3_S | Native manifest, arbitrary split layout | Absent; split reader fixtures; inference unverified |
| Qwen3.8 Unsloth | UD-IQ4_XS, UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL, Q8_0 | Native, `--compat-bf16`; mixed types and per-role shards | Absent; pack conversion and split-reader tests; inference unverified |
| Qwen3.8 Gyro | Gyro-S, Gyro-M | Native trellis experts, compatibility dense conversion | Absent; shared reader/kernels; inference unverified |
| Qwen3.8 NVFP4 | Strata GPTQ, NVIDIA, QAD | Ready native pack; local NVIDIA checkpoint preparation also supported | Absent; separate-file launch regression test; inference unverified (NVIDIA only) |
| Qwen3.8 OrcaRouter | Uncensored IQ3_XXS | Explicit native compatibility conversion | Absent; shared native loader; inference unverified |
| Qwen3.8 APR | Hadamard-folded experts | Native manifest v5 plus `hadamard.txt` | Absent; existing shared rotation paths; inference unverified |
| DeepSeek IST-DAS | 1.75 / 2.00 / 2.25 bpw (IQ1_M / IQ2_XXS / IQ2_XS) | `ds4.txt`, `tensors.txt`, Engram hash table, GGUF source spans | 2.00 present; others absent and inference unverified |
| DeepSeek Unsloth | UD-Q8_K_XL (MXFP4 experts, BF16 dense) | Same GGUF pack reader | Absent; shared MXFP4 CPU/GPU paths; inference unverified |
| DeepSeek manual EXL3 | Safetensors, per-matrix trellis widths | Existing EXL3 tensor map and nine-piece expert blobs | Absent; synthetic nine-piece file test passes; inference unverified |

Native Qwen manifests v2/v3, v4 per-role shard names and v5 rotations use the same reader as `strata.exe`.
Experts may be in the model shards or optional `experts.bin`; the canonical Q2_0 reader remains available.
DeepSeek accepts the current six-shard ISTA layout (metadata shard plus four tensor shards and the separately
named Engram), older four-shard ISTA layouts, and first-release `model-2.00bpw` / `model-2.25bpw` names through
setup's pinned layouts and `pack_gguf.py`. These older layouts are absent here and inference is unverified.
DSpark Q8_0 is a separate optional model and uses the same loader in both DeepSeek engines.

At the kernel level, Qwen also shares Q4_0/Q4_1, Q5_0/Q5_1, Q2_K/Q3_K/Q4_K/Q5_K/Q6_K, Q8_0,
IQ1_M, IQ2_XXS/IQ2_XS/IQ2_S, IQ3_XXS/IQ3_S, IQ4_NL/IQ4_XS, Q2_0, NVFP4 and trellis
144/145/146 implementations (Q6_K depends on the build option). DeepSeek shares MXFP4, the IQ and K-quant
expert kernels, plus experimental TQK6/TQK7 and TQK5X/TQK4X/TQK5T/TQK4T. Kernel coverage does not establish
that an arbitrary model export has the required dense tensors, geometry or metadata.

Local inventory: `Strata-data/models/IQ3_S`, `Strata-data/packs/iq3_s`, and the IST-DAS 2.00 pack under
`Strata-data/packs/deepseek-v4.1-flash-ist-das-2.00bpw`. Its original model and DSpark files are in
`../DeepSeek-V4.1-Flash`; tests use copied pack manifests and profiles, never modify those files.
Qwen3.6 UD-Q4_K_XL files are also present; that family is outside this replacement task.

Evidence and limits: Windows HIP on Strix Halo; temporary scripts and logs in `%TEMP%/quant-compat`.
The Qwen IQ3_S test runs two 8-token greedy answers in each engine, then a concurrent pair in strata-qwen4:
all token IDs match. GPU pool 6144 MiB, RAM pool 1024 MiB, context 8192, 480 GPU experts.
Every launch checks Docker/WSL processes, existing engines, free commit and physical RAM. A PID-scoped watchdog
stops the test below 3 GiB free commit or 4 GiB free physical RAM. No port 8080 or browser work is used.
CUDA, SYCL and Metal builds and absent model inference remain unverified.

DeepSeek IST-DAS 2.00 bpw also passes two 8-token greedy old/new answers and a concurrent pair matching
standalone tokens. Context 8192, DSpark off, paged GPU/RAM pools 4096/1024 MiB, 200 GPU experts;
the old engine uses `DS4_COMMIT_CAP_GB=12` and `--ssd-cache 1`. These are correctness checks, not speed
comparisons. Lowest free commit / physical RAM: Qwen old 57.06/25.26 GiB, new 52.69/25.47;
DeepSeek old 55.51/25.95, new 54.91/26.31. Initial old DeepSeek runs with `--ssd-cache 0` were stopped
by the physical-RAM watchdog; the bounded-store retry passed. The harness stages runtime DLLs beside each
test executable; an initial unstaged launch failed before model load.

File-free checks: 33 `terminal/tools/test_iq_pack.py` tests, the native manifest fixtures in `expert_layout_test`,
`file_expert_source_test`, and 343 `ds4_expert_files_test` checks (including nine EXL3 pieces across two files).
Two launch-argument regressions and five architecture checks pass. HIP sources compile and the four selected
targets link; a direct rebuild reports no work. The local Visual Studio environment script prints a missing
`vswhere.exe` diagnostic and returns a nonzero wrapper status despite the successful Ninja build.
EXL3 inference and its chunked prompt path remain unverified; that path retains the old region staging reader.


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

Lead time against fetch time, DeepSeek (a start without the log, same prompts, `STRATA_DS4_PROF` and
`STRATA_DS4_LANE_PROF`, 13.2-16.4 tok/s): the GPU's work is about 1.2 ms a layer (attention 25.4-26.0 ms a token,
routing 8.9-9.3, experts before the CPU wait 9.3-10.7, between layers 1.3-5.4); the CPU wait was 9.5-20.7 ms and the
SSD fetch 8.2-18.9 ms a token. One expert of 7.7-10.2 MB takes 2.4-4.6 ms at the engine's 2.2-3.2 GB/s, longer than a
layer. A simple model (one read queue, the logged misses a token, the measured layer times; an estimate, not a
measurement) gives: a perfect guess one layer ahead saves 3.6 ms a token, two layers ahead 6.5-6.7 ms. The top-k
router guess saves 1.2-3.1 ms if wasted reads cost nothing, and costs 4.6-10.2 ms more if they queue with the needed
reads. Qwen over PCIe 3.0 x16 (12 GB/s, every miss copied, simulated 13 and 21 GiB pools; the 3080's GPU time a layer
not measured, 0.3 and 0.6 ms tried): a perfect next-layer guess saves 6.2-12.4 ms a token; the top-k guess, with its
wasted copies, is 8.9 ms slower to 0.1 ms faster, since the link is already the bottleneck (521 MB a token is 43 ms).
The simulated pool is a crude stand-in for the NVIDIA PC, where the 3060 holds some layers and the adaptive tier
learns, so fewer experts miss there.

What existed: the old engine's opt-in `RouterLookahead` (in `engine/src/core/expert_source.cpp` until December 2026)
was the first guess above (the next layer's router on this layer's MoE input, on the CPU), with its own scoring
(`--lookahead-stats`), and fed the file tier's read-ahead and the Foresight swap space (`--fs-slots`: VRAM slots copied
ahead); strata-qwen4 never ran it. Upstream's
DeepSeek Metal engine had a GPU version of the same guess (e527bfefc, `DS4_LOOKAHEAD`), measured slower there. The
expert profile, the adaptive tier, `--copy-back` and `--route-prior-pct` place or favour experts; none guess ahead.

What follows: an SSD prefetcher for DeepSeek on this PC is not worth building with these guesses (at most about 3 ms of
61-76 ms a token, and a loss once wasted reads compete with needed ones). For Qwen on a card that misses many experts,
the next-layer guess is good enough to try, but only with a byte budget the link has room for beside the needed
copies; measure it on the NVIDIA PC (the old `RouterLookahead` and Foresight swap are in the git history).
