# Engine notes: Qwen on strata-qwen4

> **Current state:** `strata-qwen4` serves Qwen3.8, Qwen4-35B, and Qwen3.6 on one paged engine (default window cap:
> 8 rows on CUDA, 16 on HIP; live-adjustable via `--rows`, `--lookahead`, `--concurrent`). Key takeaways from the
> measurements below: 2–3 draft guesses give the best single-conversation speed (1.5–1.9× on GPU/RAM), 8 rows beat
> 1-row/conversation for multi-user batches, and `strata-qwen4` supports Qwen3.6 drafting even under penalties.

Part of [ENGINE_NOTES.md](ENGINE_NOTES.md), which lists all the parts.

## Rows per step, lookahead and conversations at once (strata-qwen4)

strata-qwen4 decodes each step as one pass of up to 16 rows (`kVerifyMaxT`; `STRATA_WINDOW_MAX_T` can set the build's
limit to 8, 12 or 16), 8 by default ("rows per step"; a lookup's guesses may take more, `--lookup-rows`). Each conversation that decodes gets a
row for its next token; the rows left over go to the drafter's
guesses, shared evenly, at most "lookahead" per conversation ([MEMORY_MANAGER_PLAN.md](MEMORY_MANAGER_PLAN.md#how-rows-are-shared-the-owners-rule)).
Both, and the conversations at once, change while the engine runs (the Memory panel, `set`).

Measured on the Strix Halo (Radeon 8060S) on Windows 11, Qwen3.8 IQ3_S, 204,800 context, int8 K/V, the MTP drafter
(`--spec-min-p 0.5`), temperature 0, 160 tokens per conversation, 2026-11-01. Three prompts: a story, a Python module
and a travel question ("chat"). One engine start per memory case, the settings changed live between runs, three rounds
with the order reversed every other round, medians (measured with the old Python tool `terminal/tools/measure_rows.py`;
`npm run ab` replaces it). The memory cases: **GPU**, a 48 GiB GPU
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

The defaults chosen from this: rows per step 8; lookahead 3 when the engine has the drafter, which gives one
conversation the 4 rows that measured best and several conversations the 8; conversations at once, initially
`--batch` (or 3 without it, since 2026-12-14, chosen so that a second and a third conversation do not wait for the
first, not from a measurement). `--concurrent` overrides that initial value; a model configuration's `parallel` sets
`--batch` (`app/src/engine/launch.ts`). The live memory panel can raise it without restarting, up to the rows per
step and the model's own limit. The engines report that capacity as `slots`; the server can admit that many
requests, and the live setting decides how many decode in a step.

Two more defaults were checked and kept. The conversation token minimum (`--tokens-min`, 8,192 tokens, about
0.24 GiB of the pool) made no measurable difference to a new 4,000-token prompt with three idle conversations in a
16 GiB GPU pool (prompt 8.5 s against 8.7 s without it and 8.7 s with 32,768, four alternating runs, medians).
Copying an evicted expert back to RAM (`--copy-back auto`, which copies here: 35-41 GB/s against 2.4-2.5 GB/s for an
SSD read) took at most 40 ms in the three rounds of any configuration above, as the RAM pool seldom had room for a
colder expert. The same measurement is still needed on an NVIDIA PC.

\* on Windows (users have seen Strix Halo much faster on Linux)

---

## Qwen page-pool benchmark budgets

The Qwen timings attached to `4c047a0f` (suffix drafting), `dce39bcf` (pictures) and `0b8b86ab` (batch groups) used
restricted memory (for example a 14 GiB GPU pool at 8,192 context). They do not describe the owner's normal settings.
A page-pool GPU budget must cover conversation pages too, so it cannot be set to the old expert cache's size alone.
Unified memory must be counted once.

Historical suffix check from `%TEMP%/suffix-drafter/planner/warm/REPORT.md`: Windows HIP, Strix Halo, IQ3_S,
8,192 context, greedy, `STRATA_SPEC_COST=1`, two warm-up and two measured rounds of 64 tokens, excluding prefill.
The paged engine used `--gpu-mib 14336 --ram-mib 2048 --lookahead 5 --remote-experts off`; the old engine used
`--mmap-experts --resident-budget-gib 2 --spec 6`. Both requested 6,000 GPU experts, adaptation off and
`--mtp-max-t 4`, but actual residency differed; the report does not establish convergence. Decode tok/s:

| Prompt | MTP | Old suffix off / on | Paged suffix off / on |
|---|---|---:|---:|
| Repetitive list | Off | 3.22 / 4.46 | 4.46 / 4.94 |
| Seasons | Off | 3.93 / 4.03 | 6.91 / 6.68 |
| Repetitive list | On | 4.95 / 4.86 | 5.50 / 5.50 |
| Seasons | On | 5.71 / 5.25 | 8.81 / 9.02 |

The realistic comparison, 3 November 2026: Windows HIP, Strix Halo, native IQ3_S, 204,800 context, int8 K/V, vision
on. The old per-session engine used `--expert-cache auto --resident-experts --resident-budget-gib 4
--vram-reserve-mib 700`; the paged engine `--gpu-mib 61440 --ram-mib 512 --expert-cache 24576
--vram-reserve-mib 4300` (its GPU pools got 52.50-53.75 GiB). **Both held all 24,576 experts, 46.84 GiB, on the
GPU.** Each standalone case pools two measured 256-token answers after two warm-up rounds; the three-conversation
rate counts only tokens after the last admission and excludes prefill. Normal is a seasons explanation, repeat a
five-word repeated list; the three conversations add a lighthouse story. Decode tokens/s:

| MTP | Suffix | Old normal | New normal | Old repeat | New repeat | New three, aggregate |
|---|---|---:|---:|---:|---:|---:|
| Off | Off | 25.20 | 23.98 | 25.05 | 24.28 | 48.38 |
| Off | On | 25.29 | 24.56 | 75.91 | 72.49 | 49.47 |
| On | Off | 43.21 | 37.08 | 60.97 | 58.00 | 54.48 |
| On | On | 39.47 | 37.10 | 60.29 | 67.37 | 56.05 |

Normal MTP accepted 158/239 drafts in the old engine against 144/243 in the new one. Old/new greedy answers differed
on the normal and story prompts (the next section found why); the repeated list matched. Once both are fully
resident, neither reads expert files during decode, so start-up placement cannot explain the gap. Full-residency
start-up took old 39.41-40.28 s and new 39.29-45.65 s. The lowest free commit in the runs was 3.538 GiB and the
lowest free physical RAM 18.356 GiB; the commit limit stayed at 127.295 GiB. Do not add GPU use to the system's
commit charge on unified memory. Exact flags, round times, memory floors and identity failures:
[the full report](../benchmarks/bespoke/2026-11-03-q38-realistic/README.md).

## Short prompts in the full-residency follow-up

The story's old/new difference at token 2 came from different prompt paths. The old engine's `--short-read 64` reads
short segments through the decode (verify) windows, split at the last chat-turn boundary. The paged engine used the
batched prompt path, whose FP16/BF16 projection inputs round differently from the verifier's Q8_1 inputs. At story
position 34 the old engine preferred ` storm` over ` wind`; the new one reversed them (largest logit difference
0.846).

`strata-qwen4` now honours `--short-read` (default 64, 0 off) with the same window width and turn boundary, and feeds
the drafter from verified residuals. All 41 captured story rows then matched exactly, across 47 completed-layer
means and all 248,320 logits a row. This does not promise identical answers across different row layouts of
concurrent conversations.

Two later changes, same setup. Keeping the shared projections on the main stream for the single-gfx1151 IQ3_S tier
raised two warm 256-token seasons runs from 24.83 to 32.62 tok/s without MTP and from 44.34 to 52.04 with it, with
identical answers. The setting is `sh-stream`; the settings list now says the gfx1151 defaults turn the shared
expert's own stream on, which this page has not re-checked. And on one GPU the next MTP draft overlaps the verified
state commit; `commit-sync` turns the wait back on.

The final two-round comparison (4 November 2026, all experts resident): seasons 26.50 / 31.85 tok/s old/new without
drafts and 44.34 / 51.14 with MTP; story 27.04 / 31.15 and 36.46 / 42.37. New was faster in all 12 standalone
prompt/mode comparisons, by 11.3% to 40.2%. New three-conversation aggregates: 60.09 without drafts, 65.65 with MTP.
Details: the [paired report](../benchmarks/bespoke/2026-11-03-q38-realistic/README.md).

## Pictures in the page-pool engines

`strata-qwen4` reads `RUNI` requests with the embedding files the picture reader (`strata-vision`,
`app/src/engine/picture-reader.ts`) writes. Picture and text conversations decode together in one step; each row
uses its conversation's rotary coordinates. `strata-ds41` uses DeepSeek's built-in vision tower; a model without a
tower refuses pictures. The tower's memory is counted as scratch; the external picture reader counts as another
program (the panel's Other).

Both engines reuse a kept conversation only up to the first picture that differs, in its place or its content; from
there the prompt is read again from the latest checkpoint before that picture, as for changed text. Pauses and saved
sessions keep each picture's place and hash; Qwen also keeps rotary coordinates.

Historical picture check (3 November 2026, Windows HIP, Strix Halo, Qwen3.8 IQ3_S, 8K context, 4 GiB GPU / 2 GiB
RAM pools, 400 GPU experts, adaptation and drafting off, greedy): one round of 64-token answers gave 2.55 / 2.65
before/after tok/s for one conversation, 2.01 / 2.15 aggregate for three (picture/counting, Python, story).
Timing began after the last admission (63 tokens for one; 187 before / 183 after for three); all answers matched
standalone and the before build `4c047a0f`. These restricted pools do not describe the owner's normal setup.

Measured on 3 November 2026 at the realistic budget above (Windows HIP, Strix Halo, IQ3_S, all experts on the GPU,
both draft sources off, two measured 256-token rounds after warm-up, a 16-row embedding file, encoding time
excluded): **25.06 old / 24.76 new tok/s** for a picture followed by counting, and **49.91 aggregate tok/s** for the
new engine with that picture, seasons and repetition together. The picture's answer matched old/new and
concurrent/standalone; the mixed seasons answer differed from standalone at token 56.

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

**Standard benchmarks.** `npm run benchmark -- <preset> --standard` as it was then (temperature 0.7,
`--max-context 240000`, `--drafter auto`, hacks off), with `STRATA_VRAM_CONVERSATIONS=4` in the preset's env, since
that version did not raise the engine's limit of 3 conversations in graphics memory for the tests with 4 (the tool
now does). Each trial's speed, lowest to highest:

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
commit reads `55811f9d-dirty` because the tree had uncommitted engine changes made after B was built.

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

## Qwen3.6-35B-A3B's drafter on strata-qwen4 (16 December 2026)

Qwen3.6's GGUF holds an MTP block (blk.40) without hyper-connections. The app makes the drafter folder from it
(`app/src/packs/drafter-pack.ts`) and strata-qwen4 runs it on one residual stream with plain norms (`mtp.cpp`). Its hidden
input is the model's normed hidden state, as in strata-q36.

Measured on the Strix Halo (Radeon 8060S, gfx1151, Windows 11), under the machine lease, fans not checked, with
Qwen3.6-35B-A3B-UD-Q4_K_XL, `--max-context 32768 --concurrent 2 --vision off` and the engine's defaults for the rest.
`npm run ab` with three chat prompts and a 2,048-token prompt, 256-token greedy answers, two rounds of two starts.
Decode in tokens a second, the median of each arm's 8 requests (geometric mean):

| | Drafter off | Drafter on | Guesses kept |
| --- | --- | --- | --- |
| `presence_penalty` 0 (at 0c3752321) | 48.33 (47.70) | 76.48 (81.20) | 538 of 910 (59%) |
| The server's default `presence_penalty` 1.5 (at 0c3752321) | 48.58 (48.57) | 70.54 (76.14) | 535 of 968 (55%) |
| `presence_penalty` 0, other prompt markers (at 726c41301) | 48.62 (47.82) | 70.03 (77.89) | 530 of 931 (57%) |

The answers were the same with the drafter on and off in every start. strata-q36 `--mtp 3` (3 drafts a step) on the
same prompts at `presence_penalty` 0, one start: 72.69 (77.44), 534 of 891 drafts accepted (60%); it drafts nothing
under a penalty. Per prompt the two engines kept nearly the same share (code 87% and 89%, the rest 40-58%).

The drafter's K/V for a long prompt, one start each (at 0c3752321): after the 2,048- and 8,193-token prompts, the
prompt path's batched pass (`Prefill::draft_kv`) kept 74 of 165 and 96 of 204 guesses, the drafter's own pass
(`--mtp-batch 0`) 73 of 168 and 95 of 207. The batched pass read the prompts at 905 and 964 tok/s, the other at 697
and 809.

The parity tool with the drafter on (128 forced tokens) is bitwise the drafter-off snapshot in every setup. Before
726c41301 it ended the engine in 4 of 4 starts: with all experts on the GPU and no picture reader, strata-qwen4 queues
one-row steps early, and the drafter's K/V catch-up waited behind the early window on its HIP hardware queue. With 16
queues (`GPU_MAX_HW_QUEUES`, now the default there) 28 windows ran early and the run passed.

Not measured: CUDA, other cards, sampled answers, conversation memory with the drafter's K/V (`CONVERSATION_SIZES`
was measured without it).

## Qwen3.6-35B-A3B's pictures on strata-qwen4 (16 December 2026)

strata-qwen4 reads Qwen3.6's pictures with no change of its own. Qwen3.6 has Qwen3.8's `<|image_pad|>` id
(248056) and rotary sections (11, 11, 10, 0), so `read_prompt_images` and the M-RoPE table serve both. The app finds
the picture reader's weights (the add-on `mmproj-F16.gguf`, 2048 wide like the model) beside the model and starts
the engine with `--vision`. The drafter stays on with pictures.

Checked on the Strix Halo (Radeon 8060S, gfx1151, Windows 11), under the machine lease, at f32b89412, with
Qwen3.6-35B-A3B-UD-Q4_K_XL, `--max-context 32768 --concurrent 2`, the GPU picture reader and thinking off. The
question: "Describe this picture: what shapes and colors are there, where, and what does the text say?" about a
red circle, a blue square and the bold text "CAT 42" on white. strata-q36 (the main checkout's build) read the same
token ids and picture rows. strata-qwen4's greedy answer was forced on both engines (top 20 log-probabilities):

| Picture | Picture tokens | Most likely token agreed | KL mean | KL max | Greedy answers |
| --- | --- | --- | --- | --- | --- |
| 512 x 384 | 192 | 98.1% of 160 | 1.6e-3 | 1.8e-2 | same for 54 tokens, then reworded |
| 1024 x 768 | 768 | 98.7% of 151 | 5.2e-4 | 7.9e-3 | same for 58 tokens, then reworded |

The same comparison on text during the port (the parity check's story question and a 3,212-token prompt, 128
answer tokens each) gave 98.4% and 100%, with KL means of 2.9e-3 and 1.9e-3, so pictures add no difference of
their own. Both engines named the shapes, colors and places right. On the small picture both read the text as
"CAIT" (through the server, whose default `presence_penalty` is 1.5, strata-q36 read "OAT"); on the large one both
read "CAT 42". The picture reader warns that Qwen-VL models need at least 1024 picture tokens to read details
well, and small pictures get fewer.

Not measured: CUDA, other cards, several pictures in one conversation, pauses with pictures, speed.

## Qwen4-35B-A3B on strata-qwen4: how it fits, checks and known gaps

Qwen4-35B-A3B has Qwen3.8-Flash-Next's design (hyper-connections, QSA attention with an indexer, the PLE table, GDN
layers, an MTP block) at Qwen3.6-35B-A3B's sizes. Both GGUFs declare the architecture `qwen4exp`, and `strata-qwen4`
runs both. Qwen says Flash-Next previews Qwen4's architecture. Qwen4-Flash is not out and has no published sizes, so
whether it fits this engine is unknown.

| Size | Flash-Next | Qwen4-35B-A3B |
| --- | ---: | ---: |
| hidden (`n_embd`) | 2560 | 2048 |
| layers | 48 | 40 + MTP block `blk.40` in the file |
| query heads : KV heads | 24 : 2 | 16 : 2 |
| GDN value heads | 48 | 32 |
| hyper-connection low rank | 320 | 256 |
| experts, used per token | 512, 10 | 256, 8 |
| expert width | 640 | 512 |

Equal in both: head width 256, GDN state 128 and 16 key heads, 4 hyper-connection streams, the indexer's sizes, the
rotated width 64.

**One program, two compiled shapes.** The kernels are compiled for each shape in `CompiledShapes` (`FlashNext`,
`Qwen4_35B`). At load the engine picks the shape whose sizes match the file, or refuses the file and names the first
size that differs. How it works and how to add a shape: `engine/include/strata/core/geometry.hpp`. The layer count,
expert count, vocabulary, context and MTP layers are read at run time, so pruned or fine-tuned versions of either
model load.

**Names.** The engine was called `strata-q38`. The app (`formerNames` in `app/src/base/engines.ts`) and
`Build-engine` still accept that name. Its folder `engine/src/models/qwen38` and namespace `strata::qwen38` keep the
old name, so the path map for upstream ports keeps working. The app tells the two models apart by the model file's
name (`findSizedModel` in `app/src/base/model-sizes.ts`), for labels and memory figures.

**Its GGUF.** In every layer, three tensors hold two of the engine's tensors each: the first part's rows, then the
second's. Both GGUF readers (the engine's `gguf_reader.hpp` and the app's `app/src/packs/gguf.ts`) show each part as
a tensor of its own, a view of the merged tensor's rows, with no copy. The kernels do not change.

| In the file | Parts (rows) | Type in Unsloth's files |
| --- | --- | --- |
| `attn_qkv_gate` [2048, 12288] | `attn_qkv` (8192), `attn_gate` (4096) | Q8_0 |
| `ssm_beta_alpha` [2048, 64] | `ssm_beta` (32), `ssm_alpha` (32) | Q8_0 |
| `hc_attn_down_inject`, `hc_ffn_down_inject` [8192, 260] | `hc_*_down` (256), `hc_*_inject` (4) | Q8_0 |

The MTP block `blk.40` is not part of the trunk: the engine counts it in `n_mtp_layers`, and the pack builder leaves
its experts out of `native_experts.txt`.

**Its drafter.** The pack builder makes the drafter folder that `--mtp` reads from `blk.40`
(`app/src/packs/drafter-pack.ts`). The projections become Q8_0 and the small tensors BF16. The routed experts keep the
GGUF's Q5_K rows, so the trunk's expert kernels run them. On the Strix Halo, 4 prompts at temperature 0 gave the same
answers with and without the drafter, and 301 of 611 drafts were kept. Taking the norm of the hidden input per stream
(`--mtp-hnorm stream`, as llama.cpp does) kept fewer (288 of 650), so the default stays. Its speed is in the section
above.

**Checks (18 December 2026).** On the Strix Halo (HIP), with the main checkout's `strata-qwen4` built on 14 December,
Unsloth's UD-Q4_K_S, `--max-context 135000`, the drafter on, the learned expert profile and every expert on the GPU.
Thinking off, temperature 0.

- **Tokenizer.** The app's `qwen4` tokenizer gave exactly llama.cpp's ids on 9 texts, 73,615 tokens in all. The
  llama.cpp was the shared pin 3cf03257f with the Qwen4 tokenizer backport, as the picture reader builds it. The texts:
  English with contractions and numbers; Chinese, Japanese and Korean; Cyrillic, Greek, Arabic, Hindi and Thai; emoji
  and combining accents; runs of spaces, tabs and newlines; Python; this file; `model.cpp`; `tokenizer.ts`.
- **Picture reader.** Qwen4's `mmproj-F32.gguf` has the same kind of projector as Qwen3.8's (`qwen3vl_merger`, no
  deepstack layers), 2048 wide. Through `strata-vision-hip`, Qwen4 described a drawn 768 × 512 picture correctly: 3
  red circles, 2 blue squares, 1 green triangle and the text "HARBOR 42".
- **Long-context needle.** The text was the repository's own Markdown docs (`docs/` and `benchmarks/`), which the
  model has not seen, cut at 32,000, 64,000 and 128,000 tokens. One invented sentence that fits among the notes'
  measurements was added: "On a Radeon RX 9070 XT (16 GB, gfx1201), Qwen3.8 IQ3_S decoded at 38.6 tokens a second with
  300 of its experts in graphics memory." No doc names that card. The sentence ended the paragraph about speed nearest
  10%, 50% or 90% into the text; the real places were 9-17%, 50-57% and 81-91%. A question after the text asked for
  that speed. All 9 answers were 38.6, and at 128,000 tokens the model also quoted the sentence and named its doc.
  Without the sentence, at 32,000 tokens, it answered "not stated". The requests ran one after another, so each reused
  the text the one before it had read, up to its own needle.

**Known gaps.**

- **A layer split across GPUs** was not tried. A split needs an expert profile (which experts are used most), and
  Qwen4 ships none. The engine learns one in the model's pack (`--expert-profile-save`), but only while some experts
  are outside graphics memory. So on two cards the first start should stay on one card, and a later start should split.
  Another way: let a split use the even ranking that the engine uses without a profile. Test either on two cards.
- **NVIDIA.** The owner has run Qwen4 on two NVIDIA cards; those results are not in this repository yet. The other
  files offered for download are marked untested in `data/downloadable-models.json`.
- **Speed.** Where Flash-Next has fast paths for its own sizes, Qwen4 takes the general path: `iq_kernels.cu`
  (`n_ff == 640`), the prompt's `moe_ws_*` kernels, `native_bf16.cu` and `verify_kernels.cu` (`n == 2560`), the fused
  router (512 experts, 10 used) and `qsa_pattn` (12 query heads per KV head). Upstream's Qwen4 speed work and an fp8
  KV cache are not ported. Change these only where measured faster.
