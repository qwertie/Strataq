# Engine notes: Qwen on strata-qwen4

Part of [ENGINE_NOTES.md](ENGINE_NOTES.md), which lists all the parts.

## Rows per step, lookahead and conversations at once (strata-qwen4)

strata-qwen4 decodes each step as one pass of up to 8 rows, 16 in a HIP build ("rows per step"). Each conversation
that decodes gets a row for its next token; the rows left over go to the drafter's guesses, shared evenly, at most
"lookahead" per conversation ([MEMORY_MANAGER_PLAN.md](MEMORY_MANAGER_PLAN.md#how-rows-are-shared-the-owners-rule)).
Both, and the conversations at once, change while the engine runs (the Memory panel, `CHANGE_SETTINGS`).

Measured on the Strix Halo (Radeon 8060S) on Windows 11, Qwen3.8 IQ3_S, 204,800 context, int8 K/V, the MTP drafter
(`--spec-min-p 0.5`), temperature 0, 160 tokens per conversation, 2026-11-01. Three prompts: a story, a Python module
and a travel question ("chat"). One engine start per memory case, the settings changed live between runs, three rounds
with the order reversed every other round, medians (`terminal/tools/measure_rows.py`). The memory cases: **GPU**, a 48 GiB GPU
pool, every expert on the GPU; **RAM**, a 16 GiB GPU pool and a 32 GiB RAM pool, two thirds of the experts read by the
GPU from RAM; **SSD**, a 16 GiB GPU pool and a 4 GiB RAM pool, about 26 GiB of experts read from the SSD.

One conversation, tokens/s* for story / code / chat. "1x4" is one conversation and 4 rows, so 3 guesses a step:

| Rows (lookahead) | GPU | RAM | SSD |
|---|---|---|---|
| 1 (no guesses) | 21.2 / 20.3 / 21.2 | 13.4 / 13.0 / 13.0 | 11.7 / 8.7 / 8.8 |
| 3 (2) | 31.3 / 39.3 / 30.6 | 20.5 / 22.5 / 20.1 | 11.7 / 7.7 / 11.5 |
| 4 (3) | 32.4 / 39.3 / 30.9 | 20.2 / 21.9 / 20.6 | 14.1 / 7.2 / 11.6 |
| 8 (7) | 29.3 / 40.0 / 29.1 | 18.8 / 24.3 / 18.8 | 13.6 / 6.5 / 11.6 |

Of the guesses, 70-72% were kept with 2 a step, 62-64% with 3 and 50-51% with 7.

Several conversations at once, tokens/s* of all together (each: story, code, chat):

| Conversations x rows | GPU | RAM | SSD |
|---|---|---|---|
| 2 x 2 (no guesses) | 33.1 (16.6, 16.5) | 20.4 (10.2, 10.1) | 12.7 (6.4, 6.3) |
| 2 x 6 | 48.3 (20.0, 28.3) | 31.9 (13.8, 18.2) | 15.7 (6.7, 9.1) |
| 3 x 3 (no guesses) | 40.8 (13.7, 13.6, 13.6) | 24.9 (8.3, 8.3, 8.3) | 13.5 (4.5, 4.5, 4.5) |
| 3 x 8 | 52.0 (14.9, 21.0, 16.2) | 32.9 (9.5, 13.1, 9.9) | 14.2 (4.1, 5.4, 4.2) |

**Guesses touch fewer experts than other conversations' tokens.** A row of one token routes to 480 experts (48 layers
of 10). A step of three conversations' tokens routed to 462 different experts a row, a step of one token and its
guesses to 353 (2 guesses), 330 (3) and 295 (7): a guess shares about a quarter to two fifths of its experts with the
rows before it, as the same text routes alike. Three conversations with 8 rows (6.3 rows a step, guesses among them)
routed to 337 a row. The counts were the same in the three memory cases (they are the CPU's view of the routing).
Where experts are read from RAM or the SSD, a guess so costs fewer reads than another conversation's token, but it
is also less often kept.

What follows:

- Guesses pay most on one conversation: 1.5 to 1.9 times the speed on the GPU and in RAM with 2 or 3 a step. On
  the SSD they helped the story (+21% with 3) and the chat (+32%) and slowed the code (-17%).
- 3 guesses a step were as fast as 2 and faster than 7 for prose; 7 helped only the code (+2% on the GPU, +11% in
  RAM).
- With several conversations, 8 rows beat one row each: three conversations +27% on the GPU, +32% in RAM, +5% on the
  SSD; two +46%, +56%, +24%. Each conversation is slower than alone (story 14.9 against 32.4 tok/s on the GPU), the
  total higher (52.0 against 32.4).

Measured again on 2026-11-25 with every expert on the GPU (engine 0.1.59.1, a 48.75-50.74 GiB GPU pool,
`--ram-mib 2048`, the same Strix Halo and settings otherwise). The engine reported a 1.03 GiB RAM pool after its
other allocations. Each conversation decoded 1,024 tokens instead of 160, from
prompts whose answers run longer than that: a five-chapter story, "Print out a JS-based game of Tetris in HTML" and a
ten-day trip plan. **Greedy** is temperature 0, where a guess is kept only when it is the most likely token, whatever
the draft rule. **Sampled** is `temperature=0.7 seed=1` with `--draft-rule typical`. Three rounds, medians; raw
results in [benchmarks/bespoke/2026-11-25-q38-rows](../benchmarks/bespoke/2026-11-25-q38-rows/README.md).

| Conversations x rows | Greedy, tok/s* | Guesses kept | Sampled, tok/s* | Guesses kept |
|---|---|---|---|---|
| 1 x 1 (no guesses) | 28.9 / 29.2 / 28.2 | - | 30.8 / 31.1 / 31.1 | - |
| 1 x 3 | 41.4 / 52.7 / 47.8 | 72% | 48.6 / 57.0 / 52.1 | 80% |
| 1 x 4 | 44.1 / 58.4 / 48.4 | 65% | 49.2 / 62.1 / 55.2 | 77% |
| 1 x 8 | 39.9 / 60.2 / 44.7 | 52% | 46.8 / 67.9 / 54.0 | 68% |
| 2 x 2 (no guesses) | 47.8 together | - | 48.3 together | - |
| 2 x 6 | 65.0 | 69% | 67.5 | 81% |
| 3 x 3 (no guesses) | 60.4 | - | 59.0 | - |
| 3 x 6 | 66.7 | 77% | 71.5 | 88% |
| 3 x 8 | 68.1 | 69% | 69.8 | 80% |
| 4 x 6 | 70.4 | 81% | 70.9 | 87% |
| 4 x 7 | 71.3 | 78% | 73.0 | 90% |
| 4 x 8 | 73.2 | 77% | 75.1 | 88% |

One conversation is story / code / chat. The 3 x 6 row and the 4 x rows were measured later the same day in runs of
their own, with a 48.75 GiB GPU pool. The 3 x 6 row's first greedy round ran before the computer's fans were back on
full and was 9% slower than the other two. The 4 x rows add a fourth prompt, a beginner's guide to sourdough bread,
and room for four conversations in VRAM (`--batch 4 --concurrent 4 --vram-conversations 4`). In the greedy run's
third round most configurations were 5-35% slower than the mean of the first two rounds. Windows Setup was running
at the time. Each median uses the middle of three values, so the third round still supplies some of the reported
values.

- Without guesses, two conversations decoded 1.6-1.7 times as many tokens a second as one, and three 1.9-2.1 times.
  A rough size estimate puts each token at about 3.5-4 GiB of dense weights (the shared expert among
  them) and about 1 GB of routed experts (480 of about 2 MB at IQ3_S), and other conversations' tokens route to
  experts of their own (462 different ones a row, above). Two conversations then read about 5.8 GB a step instead of
  2 x 4.8 GB (1.7 times), three about 6.8 GB instead of 3 x 4.8 GB (2.1 times). This is an estimate from sizes,
  not a measured byte count.
- One conversation already reads several rows a step: its token and its guesses. Against the default of 4 rows,
  more conversations add less: 1.1-1.5 times with two (6 rows), depending on the prompt, and hardly more with three
  (66.7 greedy and 71.5 sampled at 6 rows, 68.1 and 69.8 at 8 rows, against 65.0 and 67.5 for two). Four reached
  73.2 greedy and 75.1 sampled at 8 rows, 5-7% more than three's best and the most of any setup. With three
  conversations, 6 rows gave each one guess a step, and more of them were kept than at 8 rows (77% against 69%
  greedy, 88% against 80% sampled); sampled, that made 6 rows the faster of the two.
- With `typical`, 8-16 more guesses in a hundred are kept than greedy keeps, and one conversation with guesses was
  6-21% faster. The runs also differed without guesses (1 x 1): the sampled run was 6-10% faster there.

The defaults chosen from this: rows per step 8; lookahead 3 when the engine has the drafter (`--mtp`; before, it was 0
unless `--lookahead` was given, so no guesses), which gives one conversation the 4 rows that measured best and several
conversations the 8; conversations at once, initially `--batch` (or 1 without it; 3 since 2026-12-14, chosen so that
a second and a third conversation do not wait for the first, not from a measurement).
For `strata-qwen4` and `strata-ds41`, `--concurrent` overrides that initial value. The server's `--parallel` sets
the initial `--batch` value too. The live memory panel can raise it without restarting, up to the rows per step
(at most 8) and the model's own limit. These engines report that
capacity as `slots`; the server can admit that many requests, and the live setting decides how many decode in a step.

Two more defaults were checked and kept: the
conversation token minimum (8,192 tokens, about 0.24 GiB of the pool) made no measurable difference to a new 4,000-token
prompt with three idle conversations in a 16 GiB GPU pool (prompt 8.5 s against 8.7 s without it and 8.7 s with 32,768,
four alternating runs, medians); and copying an evicted expert back to RAM (`--copy-back auto`, which copies here: the
copy measured 35-41 GB/s against 2.4-2.5 GB/s for an SSD read) took at most 40 ms in the three
rounds of any configuration above, as the RAM pool seldom had room for a colder expert. The same measurement is still
needed on an NVIDIA PC.

DeepSeek's page-pool engine against the engine it replaced, 2026-11-26:
[report](../benchmarks/bespoke/2026-11-26-ds41-old-vs-new/README.md).

* on Windows (users have seen Strix Halo much faster on Linux)

---

## Qwen page-pool benchmark budgets

The Qwen timings attached to `4c047a0f` (suffix drafting), `dce39bcf` (pictures) and `0b8b86ab`
(batch groups) used restricted memory. They do not measure performance at the owner's normal settings and do
not establish that the replacement engine matches or beats the original engine at those settings.

The saved source-setup config inspected on 3 November 2026, `strata-iq3_s.json`, selects Windows HIP,
native IQ3_S from `Strata-data`, `--expert-cache auto --resident-experts --prefill auto --spec 4
--spec-min-p 0.5 --mtp ../Strata-data/mtp/rt --max-context 204800 --kv int8 --vision
--vram-reserve-mib 700`, with server `parallel: 2`. Its existing `strata-iq3_s.log` records 24,576 GPU
expert slots using 46.84 GiB, 2.69 GiB of resident RAM experts and no file blob reads in the reported requests.
These are historical configuration and residency records, not a new throughput measurement or proof of stable
residency for a different workload. The page-pool GPU budget must also cover conversation pages; it cannot be
set to the old expert-cache size alone. Unified memory must be counted once.

For comparison, the suffix report at `%TEMP%/suffix-drafter/planner/warm/REPORT.md` used Strix Halo,
Windows HIP, IQ3_S, 8,192 context, greedy decoding and `STRATA_SPEC_COST=1`. The new engine used
`--gpu-mib 14336 --ram-mib 2048 --lookahead 5 --remote-experts off`; the original used
`--mmap-experts --resident-budget-gib 2 --spec 6`. Both requested 6,000 GPU experts, disabled adaptive swaps
and capped MTP with `--mtp-max-t 4`. Actual GPU residency differed. Two fixed warm-up rounds preceded two
measured rounds of 64 tokens per answer; the report does not establish a residency-stability stopping condition.
Rates below pool the two measured decode times and exclude prefill. They are retained only as restricted-memory
results from that report; they were not rerun during this inspection.

| Prompt | MTP | Original suffix off / on, tok/s | Page-pool suffix off / on, tok/s |
|---|---|---:|---:|
| Repetitive list | Off | 3.22 / 4.46 | 4.46 / 4.94 |
| Seasons | Off | 3.93 / 4.03 | 6.91 / 6.68 |
| Repetitive list | On | 4.95 / 4.86 | 5.50 / 5.50 |
| Seasons | On | 5.71 / 5.25 | 8.81 / 9.02 |

A full-residency rerun completed on 3 November 2026, on the same Windows HIP Strix Halo and native IQ3_S,
with the saved 204,800 context, int8 K/V and vision settings. The original engine used
`--expert-cache auto --resident-experts --resident-budget-gib 4 --vram-reserve-mib 700`.
The replacement requested `--gpu-mib 61440 --ram-mib 512 --expert-cache 24576 --vram-reserve-mib 4300`,
with `STRATA_COMMIT_RESERVE_MIB=3072`. Its actual GPU pools were 52.50-53.75 GiB after automatic caps;
**both engines held all 24,576 experts, 46.84 GiB, on the GPU**. The old RAM complement used 2.69 GiB.
The owner explicitly allowed a 3 GiB commit floor for this task; the physical floor stayed at 4 GiB.
Both were checked before every start and every 250 ms by a PID-scoped watchdog. The main matrix had no trip.
No Docker VM, browser rendering or encoding ran with inference. Tests used private engine pipes, with no
listener or use of the owner's server. Exploratory watchdog stops, including an old mapped-startup physical
floor trip, are recorded separately in the report.

GPU residency stayed unchanged through idle checks and two complete warm-up rounds before timing.
Each standalone case pools two measured 256-token answers. Three-conversation rates pool two measured
rounds after a separate batch warm-up, counting only tokens after the last admission and excluding prefill.
Normal is a detailed seasons explanation; repeat is the five-word repeated list from the historical table.
The concurrent workload adds a lighthouse story. These are decode tokens/s:

| MTP | Suffix | Old normal | New normal | Old repeat | New repeat | New three, aggregate |
|---|---|---:|---:|---:|---:|---:|
| Off | Off | 25.20 | 23.98 | 25.05 | 24.28 | 48.38 |
| Off | On | 25.29 | 24.56 | 75.91 | 72.49 | 49.47 |
| On | Off | 43.21 | 37.08 | 60.97 | 58.00 | 54.48 |
| On | On | 39.47 | 37.10 | 60.29 | 67.37 | 56.05 |

These realistic numbers replace the restricted-memory table as evidence of this setup's throughput.
They do not establish a win in every case. Normal MTP accepts 158/239 drafts in the old engine against
144/243 in the new one, requiring 97 against 111 decode windows. Old/new greedy answers differ on normal
and story prompts; the repeated list matches. Concurrent/standalone identity also fails on normal and story.
The old engine's own MTP-on/off answers differ too. These failures are separate from the measured rates;
their cause is not established by the timing data. An owned-prefill control did not remove the old/new mismatch.

In these runs, shared startup filled GPU expert pools before `READY`, instead of relying on later idle refill. (The
engines now fill them after `READY`: [The memory panel](ENGINE_NOTES_SETTINGS.md#the-memory-panel).)
Full-residency startup took old 39.41-40.28 s and new 39.29-45.65 s, including 16.55-19.42 s of final pool fill.
The saved old resident mode maps files, stages one expert at a time into the GPU cache, then trims mapped
working-set pages and pins the RAM complement. Its RAM peak is not a full private committed expert arena.
The replacement also stages host data into GPU pages. Once both are fully resident, neither reads expert
files during decode, so startup placement cannot explain the remaining steady-state gap.

The final matrix's minimum free commit was 3.538 GiB; minimum free physical RAM was 18.356 GiB.
Observed system commit increases were 56.657-62.471 GiB for the original and 63.204-64.854 GiB for the
replacement. These include background application changes; they are not an exact per-process attribution.
The commit limit stayed at 127.295 GiB. Do not add GPU use to system charge on unified memory.
[The full report](../benchmarks/bespoke/2026-11-03-q38-realistic/README.md) gives exact flags, round times,
per-case memory floors, load-path source locations, profiling, identity failures and validation limits.
The initial pass stopped at a preflight with 64.479 GiB free commit
against a revised 68 GiB requirement, despite 23.879 GiB free physical RAM. The retained exploratory logs
include a 0.004 GiB commit minimum and a 3.960 GiB physical minimum in separate killed attempts; they are
not successful runs. The main matrix remains separate. No engine is left running. The system-managed
page file was 65,174 MiB and did not grow in the logs. The report includes every retained run's minimums.

## Short prompts in the full-residency follow-up

The story's old/new token-2 difference was caused by different prompt paths. The old server's default
`--short-read 64` reads short segments through verify windows, with a split at the final chat-turn
boundary. The paged adapter always used batched prefill, whose FP16/BF16 projection inputs round
differently from the verifier's Q8_1 inputs. Owned prompt scratch did not change that choice.
At story position 34, the old engine preferred ` storm` over ` wind`; the new engine reversed them.
Their maximum logit difference was 0.8460803. This was a missing prompt-selection policy in the adapter.
No position, expert-layout, K/V-format or HC-weight change was needed.

The adapter now honors short reads with the original window width and final turn boundary, and feeds
the drafter from verified residuals using its own prefill pass. All 41 captured story prompt/decode rows
then matched exactly across 47 completed-layer HC means and all 248,320 logits per row. The verifier's
existing layer-tap exporter also supports batch rows and their actual positions. Raw dumps and their
hashes are retained in the [full report](../benchmarks/bespoke/2026-11-03-q38-realistic/README.md).

Single-conversation batch windows reuse the ordinary QSA attention, grouped K/V and indexer appends,
and combined GDN convolution/gate kernels. Per-slot recurrence writes quantized outputs directly.
Both commit paths share the existing
all-layer QSA indexer helper, including the conversation's rotary table, with the existing per-layer
fallbacks and overrides. These changes do not promise identical answers across concurrent row layouts.

The fully resident paged path also keeps shared projections on the main stream for the measured
single-gfx1151 GGUF IQ3_S tier. Two warm and two measured 256-token seasons controls improved to
32.62 tok/s without MTP and 52.04 with it; answers stayed identical. The preceding default-path pair
was 24.83 and 44.34. The model metadata selects the tier. Explicit `STRATA_SH_STREAM` settings win;
other devices, tiers, partial-residency graphs, split runs and legacy callers retain their policy.
These controls and the final comparison are retained in the linked report.

On one GPU, the next MTP draft can overlap the verified state commit. Commands, actual page growth,
interleaved prompt chunks, request completion and engine cleanup drain pending state first. Advancing
within already published physical units needs no device-table write. Verifier row coordinates have
their own buffer, so the drafter keeps its full cell table between steps. Short prompt reads preserve any
pending drafter residuals from other conversations. Snapshot and coordinate copies run on the draft
stream; prompt admission waits before reusing the source scratch. A guarded text/image control keeps
both 256-token outputs identical after live memory changes and cancellation of three requests.
Legacy batch callers stay synchronous; `STRATA_COMMIT_SYNC=1` keeps the explicit wait available.

The final 4 November 2026 two-round Windows HIP comparison on Strix Halo, all 24,576 experts
resident, measured seasons at 26.50/31.85 tok/s old/new without drafts and
44.34/51.14 with MTP. Story was 27.04/31.15 without drafts and
36.46/42.37 with MTP. New was faster in all 12 standalone prompt/mode comparisons, by 11.3% to 40.2%.
New three-conversation aggregate rates were 60.09 without drafts and
65.65 with MTP. The full suffix matrix, exact answers, memory floors and
passed/failed/not-run checks are in the [paired report](../benchmarks/bespoke/2026-11-03-q38-realistic/README.md).
Suffix-history and concurrent-layout differences remain; these measurements do not promise universal identity.

## Pictures in the page-pool engines

`strata-qwen4` reads the same `GENI` embedding files as `strata`, using the same prompt row and M-RoPE builder.
The server keeps the configured CPU or GPU encoder. Picture and text conversations decode together in one step.
Each row uses its conversation's rotary coordinates; pooled indexer keys keep a separate table per conversation.
`strata-ds41` uses DeepSeek's existing RGB reader, span cache and built-in vision tower. A model without a tower
refuses pictures. Existing vision settings still apply; there are no new picture settings.

Measured on 3 November 2026, Windows HIP, Strix Halo (gfx1151), Qwen3.8 IQ3_S, 8K context, vision on,
4,096 MiB GPU and 2,048 MiB RAM pools, 400 GPU experts, adaptation off, no drafting, temperature zero:
one conversation gave 2.55 before / 2.65 after tokens/s; three gave 2.01 / 2.15 aggregate tokens/s.
These restricted-memory checks do not describe the owner's normal setup (see the budget correction above).
This is one round of 64-token answers: a picture with counting, then Python and story prompts alongside it.
Timing starts after the last admission and excludes prefill and earlier tokens (one: 63 tokens in each run;
three: 187 before, 183 after). Small pools on this setup do not make three conversations faster than one.
The before binary is 4c047a0f. All three answers match standalone and that binary exactly.

At realistic budgets on the same Windows HIP Strix Halo and native IQ3_S, the 204,800-context,
full-residency setup above gave **25.06 old / 24.76 new tok/s** for a picture followed by counting,
and **49.91 aggregate tok/s** for the new engine with that picture, seasons and repetition together.
Both draft sources were off. Two measured 256-token rounds followed warm-up; the mixed batch also had
its own warm-up and counts 762 tokens after the last admission per measured round. This uses an existing
16-row embedding file, excluding image encoding time. The picture matches old/new and concurrent/standalone
in both rounds; the mixed seasons answer differs from standalone at token 56 and repetition matches.
All 24,576 experts were on the GPU. Minimum free commit/physical RAM was old 8.068/23.723 GiB and
new 5.785/26.262 GiB. These are realistic-budget picture checks; the earlier 4 GiB-pool numbers above
remain historical restricted-memory evidence, not this setup's speed.

Both engines reuse a kept conversation only up to the first picture that differs, in its place or its content;
from there the prompt is read again from the latest checkpoint before that picture, as for changed text. Pauses and
saved sessions keep each picture's place and hash; Qwen also keeps rotary coordinates.
The DeepSeek tower's allocated memory is counted as scratch. An external encoder is included in system use
(the panel's Other), rather than the language engine's weights.

## Qwen4-35B-A3B on strata-qwen4: speed and memory (7 December 2026)

Measured on the Ryzen AI Max+ 395 (Radeon 8060S, gfx1151; Windows 11 Pro build 26300, AMD driver 32.0.32015.7029,
the pip ROCm SDK 10.2.0a20260930; Windows sees 63.6 GB of RAM, the engine reports 64 GB of graphics memory), fans on,
under the machine lease, 7 December 23:29 to 8 December 00:54. Before each speed run, Task Manager, VS Code and Edge
used under 30% of one processor each and no other program used the GPU; a Rust build and an Edge window (about one
processor each) were busy as the first drafter series ended. "B" is strata-qwen4
built from the tree of 55811f9d9 (sha256 27409cf884adf736...). Speeds are the engine's own, in tokens a second.

**Flash-Next before and after the shape templates.** A is strata-q38 at ff92bfa2e (main just before the qwen4
branch). The preset was `strata-iq3_s.json` (IQ3_S, drafter on, lookahead 5, `--vision`, `--kv int8`, `--gpu-mib
55800`) with `--save-on-shutdown off`. 8 starts in the order A B B A A B B A; each start: a warm-up, three chat prompts
and a prompt of 7,255 tokens, greedy 128-token answers, the same prompts in every start. The answers and the drafts
accepted were the same in every start of both builds. Medians of 4 starts (range):

| Request | A (ff92bfa2e) | B |
| --- | --- | --- |
| Chat 1, decode | 72.59 (71.43-73.71) | 71.02 (63.06-72.78) |
| Chat 2, decode | 45.04 (41.88-46.28) | 46.26 (44.87-46.53) |
| Chat 3, decode | 47.88 (47.51-48.28) | 47.71 (32.06-48.08) |
| Decode after the long prompt | 44.28 (42.88-44.59) | 43.90 (43.56-44.37) |
| Reading the long prompt | 706.5 (702.8-713.0) | 708.0 (695.5-714.3) |

Equal within the spread. B's two slowest figures came from one start (the seventh).

**Qwen4's drafter, off and on.** Qwen4-35B-A3B-UD-Q4_K_S with its in-file MTP layer (`"mtp": true`),
`--max-context 65536`, the engine's defaults for the rest (`--kv` fp16, 8 rows, lookahead 3, draft rule exact). The
drafter was switched live inside one start, off on on off, then on off off on in the next. Each block had its own
prompt marker, and over two starts both arms got the same four sets of prompts. Same requests as above. The answers
were the same with the drafter on and off. Two series of 2 starts; the second (00:19-00:24, nothing else busy):

| | Drafter off | Drafter on |
| --- | --- | --- |
| Chat decode, median of 12 (range) | 49.10 (45.41-49.81) | 58.18 (50.64-77.91) |
| Chat decode, geometric mean of each block | 47.78-49.34 | 59.07-62.89 (+24%) |
| Decode after the long prompt | 45.91 (45.06-46.52) | 46.70 (44.86-48.69) |
| Reading the long prompt | 1114.5 (1072.8-1148.8) | 1103.7 (1059.4-1134.6) |

Prompt by prompt, on was 1.02 to 1.60 times off; 28-61% of the drafts were accepted (median 39%). The first series
(23:40-23:44) agreed but for one slow block with the drafter on (45.77 against 59-63) and slower blocks without it in
its first start (43.1 and 44.7).

**Standard benchmarks.** `node scripts/benchmark.ts <preset> --standard` (this branch's tool: temperature 0.7,
`--max-context 240000`, `--drafter auto`, hacks off), with `STRATA_VRAM_CONVERSATIONS=4` in the preset's env: without
it the engine held 3 conversations in graphics memory and refused the tests with 4 (this branch's tool does not raise
that limit). Each trial's speed, lowest to highest:

| Test | Qwen4-35B-A3B UD-Q4_K_S | Flash-Next IQ3_S |
| --- | --- | --- |
| Reading a 14,336-token prompt | 1103.8-1132.5 | 606.8-607.5 |
| The same, drafter loaded | 1109.9-1123.1 | 596.0-596.5 |
| 1 + 0 | 40.81-47.39 | 31.91-32.48 |
| 2 + 0 | 70.84-75.20 | 51.00-51.04 |
| 3 + 0 | 93.38-94.17 | 63.64-63.68 |
| 4 + 0 | 103.66-104.85 | 71.61-71.87 |
| 1 + 2 | 72.38-73.78 | 54.65-54.67 |
| 1 + 7 | 37.53-39.35 | 40.66-42.32 |
| 2 + 6 | 89.76-91.60 | 68.25-69.21 |
| 2 + 6, T=0 | 85.14-86.13 | 62.50-62.51 |
| 3 + 5 | 105.67-107.88 | 76.50-79.10 |
| 4 + 4 | 115.61-115.99 | 75.05-81.25 |

With 7 draft rows, one Qwen4 conversation was slower than with none. The results are in `benchmarks/2026-12/`. Their
commit reads `55811f9d-dirty` because the tree had uncommitted engine changes made after B was built. The tool named
Qwen4 "Qwen3.8-Flash-Next" (its `getModelName` knows no Qwen4), so its entry was moved by hand into its own file
with the name corrected.

**Conversation memory** (`CONVERSATION_SIZES` in `app/src/base/model-sizes.ts`). 8 starts of B without a request,
with the drafter loaded and no `--gpu-mib`, at `--max-context` 32768 and 131072 for each `--kv`:

| `--kv` | Bytes a token | Bytes a conversation | Bytes a token of max context |
| --- | --- | --- | --- |
| fp16 | 24,068 | 65,863,680 | 281 |
| int8 | 13,112 | 65,863,680 | 281 |
| k8v4 | 10,672 | 65,863,680 | 281 |
| q4_0 | 7,832 | 65,863,680 | 281 |

Without `--gpu-mib` the pool grows with `--max-context` (the default of `--tokens-max`): at fp16 it was 2.25 GiB
larger at 131072. The blocks outside the pool grew by 281 bytes a token: the model's working buffers 270, the
verifier 8, the drafter 3.

**Answers against llama.cpp.** llama.cpp master aa16847d7 (CPU build) and strata-qwen4 (HIP, built 7 December
18:50, defaults, every expert on the GPU) read the same token ids: 4 chat prompts (a fact, code, a math step, a
Chinese one), thinking off, each with llama.cpp's greedy 128-token answer forced. Over the 494 positions, the most
likely token agreed at 94.9%, with a mean KL of 4.1e-2 (median 3.9e-5, max 2.5) from the 20 listed tokens. That is
this model's own spread, not an engine fault: llama.cpp's decode against its own prompt path gave 3.7e-2, llama.cpp
with the file's Q8_0 hyper-connection weights against F32 copies 3.9e-2, and strata-qwen4's `hc-q8` on against off
3.3e-2. The large values sit at near-ties. The same method on Flash-Next IQ3_S gives 1.3e-3, so Qwen4 is about 30
times as sensitive to rounding, and a Qwen4 parity check needs a looser bar than Flash-Next's.

Not measured: CUDA and other cards, sampled answers in the drafter A/B, contexts beyond the 14,336-token prompt.
