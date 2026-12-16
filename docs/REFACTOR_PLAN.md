# The code-sharing refactor

This fork reorganizes Strata's engine so that code is written once and shared: between the model engines and between
the GPU backends (CUDA and HIP). The goal is less code to read, change and test. The SYCL (Intel) and Metal (Mac)
engines have since been deleted, and upstream's Python programs, which phase A also reorganized, were replaced by the
TypeScript app in `app/`.

- The target layout and its rules: [ARCHITECTURE.md](ARCHITECTURE.md).
- Which old path goes where, and how to carry an upstream change over: [UPSTREAM_PORTING.md](UPSTREAM_PORTING.md).

## Measuring

Phases A to D-5 were measured in non-blank lines of Strata's own code, by `tools/loc_report.py`, against the
**baseline** `06fcbe98` (the last commit before this work): **493,148 lines** (C++ 249,138, Python 155,555, CUDA
72,947, other 15,508). The counter left out third-party code, community results and upstream's desktop app. It was
deleted with the Python programs (`313b8c23c`), so the [results](#results) end at D-5.

## Order

Steps are ordered by **risk first, lines saved second**. Moving a file without changing it is safe at any time,
because a broken include fails the compile checks. Changes to what NVIDIA-only code does wait for a test session on an
NVIDIA machine. Changes nobody can test come last. "Est." is a rough estimate of lines saved, not a measurement.

### Phase A: fully testable on the owner's PC (AMD Strix Halo, Windows)

| Step | Work | Est. | Status |
|---|---|---:|---|
| A0, A1 | The line counter, the baseline, this plan; the new folders, ARCHITECTURE.md, UPSTREAM_PORTING.md, the layering test | — | done |
| A2 | Upstream's Python programs: shared packages, no import cycles, one copy of each helper | 2–5K | done; moot since `app/` replaced them |
| A3 | Move every whole file whose new place is clear, unchanged | 0 | done |
| A4 | DeepSeek's own copies of host code | ~1K | `ds4_os.hpp` done; the sampler done in B2; the pool not merged ([open issues](#open-issues)) |
| A5 | `engine/src/base/gpu` (shared code must not call the CUDA runtime directly), then `engine/src/common/{state,serve,spec}` and the one-GPU parts of `engine/src/common/experts` | 3–7K | serve: all three engines; state: the descriptor, Qwen3.6's and Qwen3.8's running state on it, Qwen3.8's K/V left; spec: the window planner; experts: the one-GPU helpers (`ExpertCache` waits for the runtime interface) |
| A6 | SYCL copies shared | ~2.4K | done; moot since `sycl/` was deleted |

### Phase B: changes NVIDIA-only code

| Step | Work | Est. | Status |
|---|---|---:|---|
| B1 | Split `src/kernels/` and `src/prefill/` by what they depend on | small | done: moves only; the GPU kernels that include `geometry.hpp` are Qwen's and moved to `engine/src/models/` |
| B2 | DeepSeek's own quant kernels and sampler replaced by the shared ones | 3–5K | the sampler's plain draw shared; the quant kernels kept ([open issues](#open-issues)) |
| B3 | The multi-GPU parts of `engine/src/common/experts` (`peer_experts`, `remote_experts`) | ~0.5K | kept in `engine/src/core` (they use Qwen3.8's kernels and the CUDA runtime directly); duplicates merged |
| B✓ | A test session on NVIDIA cards ([below](#b-test-list)) | | see below |

### Phase C: removed

C1 and C2 (share or generate the SYCL copies) are moot: `sycl/` was deleted.

### Phase D: DeepSeek V4.1 shaped like Qwen3.8

The goal is that `strata-ds41` and `strata-qwen4` share names, interfaces, file layout and the shape of the decode
step, before more speed work. The math stays the same: the same kernels, the same order of sums, the same tokens.
Each step is checked by greedy answers of both builds compared token for token (one start with DSpark off: 1, 2 and 4
conversations, route prior 0 and 1000; one with DSpark drafting), and by decode speed in alternating starts.

| Step | Work | Status |
|---|---|---|
| D-1 | Delete what the old DeepSeek engine `strata-dsv41` alone used from `ds4::Model` | done: `ds4_model.cu` 16,139 → about 9,200 lines |
| D-2 | Split `ds4_model.cu` by job behind a private header | done: `ds4_model_impl.hpp` and `ds4_{model,load,prefill,verify,cpu_lane,dspark,engram,vision_tower,checkpoints}.cu` |
| D-3 | One settings reader for every family ([design](#d-3-one-settings-reader)); CUDA calls through `engine/src/base/gpu` | settings: done ([results](#d-3-results)). CUDA calls: copies, waits, events and streams done, through thin stand-ins ([results](#d-3-results-cuda-calls)); graphs, kernel launches and device queries are still made directly |
| D-4 | Share per-card execution through `CardStage` and `CardPipelineModel` | done: `engine/include/strata/models/common/card_stage.hpp` ([ARCHITECTURE.md](ARCHITECTURE.md#the-command-loop)) |
| D-5 | A shared CPU-expert service | done: `CpuExpertLane` ([design and measurements](#d-5-one-cpu-expert-lane)) |

### D-3: one settings reader

Before this step, engine code called `getenv` 928 times on 870 lines in 113 files (counted at `c7cdc239`), each read
parsed its value its own way, and engine code also wrote settings into the environment as a channel from the command
line and the per-card defaults to the kernels. The rules that replace this are in
[ARCHITECTURE.md](ARCHITECTURE.md#rules-for-new-code) ("One settings reader"); the design behind them:

**The reader.** `strata::Settings` (`engine/include/strata/base/settings.hpp`, layer 0: it knows no setting's name) is
an abstract source of settings, and `strata::settings()` gets the one the process uses: the one a test installed with
`install_settings`, else `EnvironmentSettings`, a copy of the environment taken on first use plus what the engine sets.
It is header-only, so that none of the ~225 programs and tests that read a setting needs a new library. Each kind has
one meaning (owner decision, 2026-11-28): `is_on(name, default)` and `tri` read a switch, on for `1`, `y` or `Y` and
off for `0`, `n` or `N`; `int_or`, `i64_or` and `double_or` read a number, the whole text (spaces around it allowed);
`text` gets the value (nullptr when unset or empty), and the pointer stays valid for the process. Any other value is
said once on stderr, naming the setting, and the reader returns its default. `set`, `set_default` and `unset` change
the store and the environment (which the GPU runtime and child programs read). On Windows a name is matched without
case, as the environment does.

**Where values reach model code.** Model code calls `strata::settings()` where it called `getenv`; reads kept in a
`static` stay so. A settings object handed down from the serve code was rejected: most reads sit in kernel launchers
far below any object that could carry it, so it would add parameters to hundreds of functions and change no
behavior. Where one name is read with a default that depends on the place (a backend, a card), it is read with `tri`
and the place applies its default.

**Live changes** (owner decision, 2026-11-29: "only one system, and live changes supported in it, with optional
persistence"):
- The paged engines' own options (`--rows`, `--expert-skip-hack`, `--route-prior-pct` ...) are entries of the one
  list. An entry that may change while the engine runs is marked `live`. The command line and the environment give
  its start value through `take_setting_args`, as for every other setting.
- `CHANGE_SETTINGS` and `GET_MEMORY_USE` name a setting by its name in the list (`expert-skip-hack`, `gpu-mib` with
  one size per card); `CHANGE_SETTINGS` also takes an alias the list registers (owner decision, 2026-12-07: "a
  setting should always be transmitted with the same name everywhere"). A setting that is not live is refused.
- One function reads every paged setting by name from a settings source (`read_paged_settings`). At the start the
  source is `strata::settings()`; for a change it is the change alone (`MemorySettings`) read over the engine's
  current settings, so a change is read, checked and refused exactly as a start value, and nothing changes on a
  refusal. An accepted change is written to the reader (`Settings::set`), so the reader holds every setting's
  current value. The engine reacts in the same call (pool resizes, the drafter, the model's setters), on its own
  thread between two steps; nothing polls for changes.
- Persistence is per change and is the server's (the engine writes no files): `POST /api/memory` with `save` writes
  each live setting as its own option, `--<name> <value>`, into the model configuration's `args`
  (`saveLiveSettings` in `app/src/server/app.ts`), so the next start reads it through the same list.
- Not folded yet: `prefill-chunk`, which each model takes as its own option (`--prefill-chunk`) and which
  `change_settings` handles apart; and the server's own checks of a change's value before it reaches the engine.

**Declaring a setting.** `engine/src/common/settings_list.cpp` lists every setting once, by hand: its name, kind,
owner, status and a one-line doc that says what it does and its default. It replaced a generated 31,000-line register
(owner decision, 2026-11-28): read sites, commits and dates are for `git grep` and `git log`. A setting's default stays
in the code that reads it. The `DS4_*` names became `ds4-*` (owner decision, 2026-11-29; no aliases for old
variables). Older names are aliases (`kAliases`: name, primary, hidden, an optional conversion of the value), resolved
at the start, so engine code reads only the primary; the engines' older option names (`--native`, `--prefill`,
`--reserve-mib` ...) are aliases there too. `tools/source-rules/settings-list.test.ts` fails when:
- code reads a setting the list does not have, or the list has one no code names that is not Retired;
- a read's kind is not the listed one (a `text` read beside a typed one is allowed: a keyword checked first, or the
  value in a message), or the owner is not the code that reads it;
- engine code names a setting by its variable, or an engine parses an option of a setting's name itself;
- an alias is unsound;
- code outside the engine names a `STRATA_*` or `DS4_*` variable that is not a live setting.

**Unknown settings.** Each engine prints one line at start (`report_unknown_settings`) listing the `STRATA_*` and
`DS4_*` variables that no Strata program reads.

**Enforced by** `tools/source-rules/settings-reader.test.ts`: `getenv` or an environment write in `engine/src/` or
`engine/include/` fails, except in `settings.hpp` and in tests, parity, bench and screen programs (their own knobs;
they set engine settings through `settings().set`).

### D-3 results

The reader and its checks, the shared code, Qwen3.8, DeepSeek V4.1 and Qwen3.6, one commit each.

- **getenv:** 928 calls before; none after in engine code. What remains is 105 calls in tests, parity and bench
  programs and 55 in `src/split/`.
- **Values that read differently** (from reading the code, not measured; documented values read as before): about
  70 switches that any value turned on (debug, trace and A/B switches) read `=0` as off; a switch set to `2`, `yes`
  or `on`, and a number with text after it, warn and read the default; `STRATA_AMD_COMMUNITY_TUNING` no longer takes
  `off`, `false` or `no`; `STRATA_EXPERT_NIBBLE=2` and a malformed `STRATA_MEMORY_LIMIT_MIB` warn instead of ending
  the engine; settings that some places read as a level are read as a number everywhere (`STRATA_TRACE`,
  `_VERIFY_NODES`, `_HC_SPLIT`, `_HC_PERSIST`, `_FUSE_WAIT`, `_GDN_CHUNKED`, `_PIPED_MTP`, `_DF_PDL`); and a negative
  value that some numbers clamped to their lowest now counts as unset (for example `STRATA_GDN_CHUNKED=-1`, which was
  on).
- **Answers** (Strix Halo, HIP): `model_parity --exact` bitwise the `b26f591f7` snapshots at every placement for
  Qwen3.8 IQ3_S (7 setups) and DeepSeek V4.1 IST-DAS 2.00 bpw (8). Qwen3.6-35B-A3B UD-Q4_K_XL: 64 greedy tokens after
  a 12-token prompt the same as the build before.
- **Speed** (paired starts, interleaved, 3 rounds, medians, decode timed from the stream): Qwen3.8 within noise
  (decode 66.4 / 40.1 / 43.2 / 36.9 tok/s before, 66.1 / 40.4 / 43.4 / 36.6 after; prompt 1,134 / 1,141 tok/s).
  DeepSeek and Qwen3.6 ran while a game used the GPU, so their numbers show only that the builds did not differ.
- **Follow-up:** helpers that parsed a setting's text themselves now take the reader's kinds, except the route-prior
  helpers, which another piece of work owns. Eight engine options that were only a setting (`--aux-cpus`,
  `--batch-mtp`, `--host-core`, `--kv-grow`, `--memory-limit-mib`, `--pool-cores`, `--prefill-pipe`,
  `--ram-keep-gib`) are taken as the setting, so the command line wins over the variable for each.

### D-3 results: CUDA calls

The owner chose thin stand-ins ("rule A") over an abstract runtime interface: `strata::gpu::copy_async` makes
`cudaMemcpyAsync` with the same arguments, and so on for each copy, memset, synchronize, stream wait, query, and event
and stream call (`engine/include/strata/base/gpu/runtime_calls.hpp`). A call site changes only its name. Each stand-in
tells a hook, if a tool installed one (`set_call_hook`), before and after its call; without one it adds one load and
one branch. `tools/source-rules/gpu-calls.test.ts` keeps the rule.

- **Calls moved:** 1,370 in 60 files.
- **Left raw:** test, parity and bench programs, the harness programs (`sampler_stat`), the DeepSeek tests' shim
  `hip_or_cuda.h`, and llama.cpp's MMQ units (`moe_mmq.cu`, `mmq_nvfp4_w4a4.cu`): HIP builds compile `moe_mmq.cu` on
  ggml's own mapping of the CUDA names, where the stand-ins do not compile.
- **Answers** (Strix Halo, HIP): `model_parity --exact` bitwise the `137185291` (Qwen3.8 IQ3_S, 7 setups) and
  `2edae7a38` (DeepSeek V4.1 IST-DAS 2.00 bpw, 8 setups) snapshots; Qwen3.6-35B-A3B UD-Q4_K_XL: the full logits of 64
  greedy tokens bitwise those of `aed391d62`.
- **Speed** (paired starts of `aed391d62` and the change, base/new/new/base, 2 rounds, medians of 4 starts; decode
  from the engine's DONE line; 2026-11-29): within noise. Qwen3.8 (`--gpu-mib 55800`) decode 39.9 / 60.5 / 40.0 tok/s
  before, 41.3 / 61.1 / 41.1 after, an 8.1K-token prompt 1,342 / 1,339 tok/s; DeepSeek V4.1 (`--gpu-mib 57000`, a
  fixed expert profile) 13.2 / 11.7 / 12.7 before, 13.4 / 11.6 / 13.2 after, a 7.8K-token prompt 376 / 376 tok/s;
  Qwen3.6 (`--bench-pp 2048 --bench-tg 128`) pp2048 860 tok/s and tg128 54.2 before and after.

### D-5: one CPU-expert lane

`CpuExpertLane` (`engine/src/models/common/cpu_lane.cpp`, its kernels in
`engine/src/models/common/kernels/cuda/cpu_lane.cu`). The GPU plans its own experts from its residency table,
publishes each layer's routing to a mailbox in mapped memory and goes on. The service's thread has the engine compute
the CPU's share, adds the rows up, weighted, for each token and answers. The GPU adds each token's sum to its own
(DeepSeek in its combine, as before; Qwen3.8 after it).

Qwen3.8 and DeepSeek did this job differently before: Qwen's host planned the GPU's share (`GpuPlanSink`) and the
GPU added the CPU's rows; DeepSeek's GPU planned and a thread of its own summed the CPU's experts on the host. Each
choice was measured in both engines behind a temporary switch, in paired starts, interleaved, 30 s apart, median of 3
(Strix Halo, fans on; Qwen3.8 IQ3_S, `--gpu-mib 40000`, 1 conversation, 256 tokens, story / code tok/s; DeepSeek V4.1
IST-DAS 2.00 bpw, `--gpu-mib 57000`, 1 conversation, 128 tokens, seasons / pacman / sprites / parser tok/s):

| Variant | Qwen3.8 | DeepSeek |
|---|---|---|
| GPU plans, host sums, own thread | 27.98 / 25.82 | 15.14 / 11.88 / 14.21 / 14.59 |
| the host plans (the GPU waits for it) | 27.53 / 24.98 | 14.94 / 10.75 / 12.49 / 13.46 |
| the GPU sums every row | 28.17 / 25.69 | 14.93 / 12.13 / 14.14 / 14.49 |
| the engine's thread answers (no own thread) | 28.07 / 25.88 | 13.23 / 10.65 / 14.00 / 14.41 |

- Kept: the GPU's plan and the service's own thread (each slower to replace in one engine, no faster in the other),
  and the host's sum. The sum's place did not change the speed, so the tokens decided: with the GPU's sum all 14
  greedy answers of DeepSeek changed; with the host's sum, added in DeepSeek's combine, none did.
- Qwen3.8's answers change either way (approved by the owner, 2026-11-28): 8 of 8 differ from the build before, from
  tokens 5-59, still coherent, where two starts of one build agree on 6 to 8 of 8.
- Since 2026-12-04 the GPU's plan also has the PCIe share and the expert skips, and every single-GPU card uses it
  (`gpu-expert-plan 0` goes back to the pool's plan, `Verifier::set_gpu_plan(false)`); a layer split's cards with a
  PCIe share keep the pool's plan. On the Strix Halo both plans gave the same tokens and speed with the same share and
  skip (Qwen3.8 IQ3_S, `--gpu-mib 30000`); a discrete card:
  [ENGINE_NOTES_RTX_3000.md](ENGINE_NOTES_RTX_3000.md#the-gpus-own-plan-on-one-card-7-december-2026).
- An own thread on the host's core slowed the expert copies between windows 3x (0.66 to 2.1-3.2 s a 256-token
  answer); on the core's other logical processor it does not.

## Checks for every step

Run the checks of the [engine-work](../.agents/skills/engine-work/SKILL.md) skill that the step touches (the CPU
checks, the source rules, the HIP build and GPU tests, the answer-parity check), and these:

| Check | How |
|---|---|
| CUDA compile | Docker on this PC, the command below; about 3 minutes after the first build |
| Speed | for a step that touches engine code: decode and prompt speed within noise of a same-day run of the previous commit (`npm run ab` in `app/`) |
| Answers | for a step that should not change answers: `npm run parity -- run <config> --out <dir> --exact` in `app/` for Qwen3.8 IQ3_S and DeepSeek V4.1 IST-DAS 2.00 bpw, every comparable placement bitwise the pack's newest snapshot ([README](../engine/tests/model_parity/README.md)) |
| App | for a change that reaches the app (settings it passes, the protocol): `npm test` and `npm run typecheck` in `app/` |

The CUDA image is made once with an inline Dockerfile (`nvidia/cuda:13.0.0-devel-ubuntu24.04` plus
build-essential, git, python3-venv, cmake 4.4.3 and ninja 1.13.2), tagged `strata-cuda-dev`. It builds into a Docker
volume, so nothing is written to the checkout. ggml comes from the vendored `engine/third_party/strata-ggml`. From
Git Bash:

```sh
# CUDA: every target, both NVIDIA code families (sm_75, sm_120) and sm_86, the DeepSeek engine
MSYS_NO_PATHCONV=1 docker run --rm -v "$(pwd -W):/work/Strata" -v strata-cuda-build:/build strata-cuda-dev bash -c '
  cd /work/Strata && ( [ -f /build/build.ninja ] || cmake -G Ninja -S engine -B /build -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_DSV41=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON \
    -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_MMQ_KQUANTS=ON "-DCMAKE_CUDA_ARCHITECTURES=75-real;86-real;120-real;120-virtual" \
  ) && cmake --build /build -j 32 && cmake --build /build --target strata_kq'
```

A move that changes CMake paths can leave a stale build in a volume: delete it with `docker volume rm
strata-cuda-build` and build again.

## Rules for each step

- One subsystem per commit, so that a reviewer can read the work commit by commit.
- A commit that fills a new folder also updates that folder's README and the path map in
  [UPSTREAM_PORTING.md](UPSTREAM_PORTING.md#path-map).
- Upstream's CONTRIBUTING.md rules about byte-identical default paths and agreeing a refactor in an issue first do
  not apply to this fork.

## Open issues

Found during the work; each needs a decision or a later step.

- **Two CPU worker pools, not merged.** They share an idea (one 64-bit claim word tagged with the batch, so a late
  worker cannot take a job of the next batch; spin, then sleep), but differ where the speed is decided:

  | | DeepSeek `ds4::Pool` (`ds4_pool.hpp`) | Qwen `ExpertPool` (`engine/src/common/kernels/cpu/pool.cpp`) |
  |---|---|---|
  | Jobs | any `fn(i)` through `std::function`; `start`/`help`/`wait` run two pools (two NUMA nodes) at once | expert jobs in 7 modes (whole experts, row parts, native rows), one scratch per worker |
  | Claim | `generation << 32 \| index`, the job count in its own atomic | `epoch \| njobs \| index`; per NUMA slice with `numa-split` |
  | End of a batch | the caller waits for `done` | the host waits for `done` and for every worker to park |
  | Idle workers | spin 20 ms (the CPU lane) or 50 µs (the prompt path's readers), then sleep | spin 20 ms (`pool-spin-us`), then sleep |
  | Placement | the caller's CPU list, hard affinity, Windows processor group 0 | its own: topology, hybrid cores, `--pool-cores`, `--host-core`, processor groups |
  | Stalls | none | 60 s without progress stops the engine through the watchdog hooks of `engine/include/strata/common/state/progress.hpp` |

  A pool sharing only the waiting (the threads, the spin, the sleep and the wake-up, with three hooks for the owner)
  was written on 2026-10-29 (not compiled or run) and made the code 8 lines longer (the line counter). Sharing more
  (the claim word, the park barrier, the stall wait) means one claim layout for both, which would change `ExpertPool`'s
  issue #29 protocol or `ds4::Pool`'s 32-bit job count, and the NUMA paths of both cannot be measured on a one-node
  PC. Not worth doing for the line count alone.
- **DeepSeek's draft sampling is its own.** Since B2, DeepSeek's plain draw is the shared `sample_tokens` (the same
  tokens: 10,800 rows of random logits, and 136 sampled draws of the engine replayed from its logits, gave the same
  token from DeepSeek's old kernel and from each of the shared sampler's three paths, 2026-10-29, Strix Halo).
  `engine/src/models/deepseekv41/vendor/sampler.cu` keeps the speculative sampling of the NextN / DSpark drafts
  (`SpecList`, `sample_draft`, `sample_verify`, `ds4-dspark-sample`). The shared sampler's probabilistic acceptance
  (`spec_draft_sample`, `sample_tokens_spec`, `spec-prob`) does the same job differently: one draft row at a time
  through a ring of mapped memory, and other Philox streams, so moving DeepSeek onto it would change its sampled
  tokens and add the ring set-up to the engine. Not done.
- **DeepSeek's quant kernels are not copies of the shared ones.** `ds4_iq.cu`, `ds4_gguf.cu` and `ds4_tq.cu` round
  the activations to int8 with an F32 scale per 32 values and sum each 32-value block exactly in integers; the shared
  kernels (`engine/src/common/kernels/cuda/iq_kernels.cu`, `engine/src/common/kernels/prefill/`) take llama.cpp's
  `q8_1` activations (an F16 scale) and its `vec_dot` arithmetic. Their arguments also differ: DeepSeek's take an
  expert's gate, up and down in one blob, groups of window entries and its MXFP4, trellis and prompt-set layouts.
  Using the shared kernels would change DeepSeek's numbers, so B2 kept them. The CPU lane already uses the shared CPU
  kernels (`ds4_gg_cpu.cpp`: the Q8F rows of `q8f.hpp`; `ds4_tq_cpu.cpp`: the trellis rows of `tq_cpu.hpp`).
- **Ideas to port to the per-32 CPU rows.** Every CPU with AVX2 computes the i-quant and K-quant experts with the Q8F
  rows (`q8f.hpp`: one activation scale per 32 values, as on the GPU). The older rows, which took ggml's Q8_K
  activations (one scale per 256 values), were deleted with their settings (now `Retired` in `settings_list.cpp`).
  A micro-benchmark of the old rows against the Q8F rows (the Strix Halo's Ryzen AI Max+ 395, AVX-512, 16 threads, GB/s
  of weights read, two repeats each, `ds4_gg_bench` from `engine/tests/dsv41/gg_dot_bench.cpp` at `2edae7a38`,
  2026-11-29) found the Q8F rows slower for IQ2_XS (-20 to -25% at 2-4 tokens) and IQ2_XXS (-6 to -13%), and faster
  for IQ1_M and the K-quants. (`iq_avx2_parity --bench` now times the Q8F rows against ggml's dot.) What the old rows
  did that the Q8F rows do not:
  - Gate and up in one pass (`iq512-fused-max`, opt-in, AVX-512): each token's 64 activation bytes were loaded once
    for both rows; 1.27-1.34x the old 512-bit rows at 2-3 tokens on Zen 4. `q8f_gu_rows` makes two passes.
  - ggml's vectorized IQ2_XS sign decode (the old AVX2 rows): the 8th sign bit from parity with shifts and a pshufb,
    and the 16 half-scales of a block unpacked at once. The AVX2 Q8F rows (`Fmt32<17>`) look each sign index up in
    `ksigns_iq2xs` and build the scales for each half.
  - One float multiply-add per 256-value block: the old rows summed a block in integers, the Q8F rows convert and
    scale every 32 values for each token. This costs most where the weight decode is cheap, as for IQ2_XXS and IQ2_XS.

  Nothing to port from the other retired settings: the Q8F rows gather their grid entries where `iq-gather` /
  `iq256-gather` say so (`no-iq512x1`, `iq3s-mt1`), beat ggml's one-token dot and give the same bits at any token
  count (`cpu-iq-all-exact1`, `iq3s-mt1`, `iq-mt-min` for these types), and have their own 512-bit IQ4_XS form
  (`iq4xs512-min`, `no-iq4xs512`).
- **Qwen3.6 drafted nothing at temperature 0** (gone with `strata-q36`, deleted in December 2026). With thinking
  off, the server adds the model card's `presence_penalty: 1.5` for the Qwen families (`getDefaultSampling` in
  `app/src/server/model.ts`), and the old Qwen3.6 engine drafted for greedy requests without a penalty only.
  Measured 2026-10-28 on the Strix Halo through upstream's Python server, UD-Q4_K_XL, 2,000-token prompt: 47 tok/s
  decode with the penalty, 65 tok/s with `presence_penalty: 0`. strata-qwen4 drafts under the penalty too
  ([ENGINE_NOTES_QWEN.md](ENGINE_NOTES_QWEN.md#qwen36-35b-a3bs-drafter-on-strata-qwen4-16-december-2026)).
- **A Qwen3.6 prompt read that never ended** (the old engine, `strata-q36`). On 2026-10-28, in one of four server
  runs of the build before `9f3ac8a3` (UD-Q4_K_XL, Strix Halo), a greedy 2,031-token prompt read gave no output for
  341 s, after the same request had taken 2.5 s in the run before; the server ended the engine. Not seen again; cause
  unknown.
- **DeepSeek was not deterministic on this PC** (2026-10-29, the old engine `strata-dsv41`, IQ2_XXS, Strix Halo). Two
  runs of one build gave different long answers at temperature 0: the experts kept in graphics memory are counted from
  free VRAM at start, and each run rewrites the pack's `expert-profile.bin`. With `--expert-profile none
  --no-expert-cache`, greedy answers to fresh prompts agreed, but sampled answers (fixed seed) and some continued
  conversations still differed between runs. Not checked again with `strata-ds41`; compare its tokens only on short
  answers or with a fixed expert profile.

## B✓ test list

A list of NVIDIA runs for phases A and B was written for the original Qwen3.8 engine (`strata`) and the old DeepSeek
engine (`strata-dsv41`), both since deleted; a scripted session ran it against the build of `87d20a5c`. Its results
are not recorded on this page. What it said stays untested on the RTX 3060 + 3080 machine (both sm_86;
[ENGINE_NOTES_RTX_3000.md](ENGINE_NOTES_RTX_3000.md)):

- Paths for sm_90 and later (the sampler's cluster argmax `sampler_greedy_cluster_kernel`, NVFP4 on sm_120) and Ada
  (sm_89).
- The peer-expert direct path and `p2p_copies_data`: GeForce cards on Windows usually have no peer-to-peer access, so
  the fallback path runs; the direct path needs Linux or workstation cards.

## Running engines and GPU tests on this PC

Windows loads a program's DLLs from the program's folder and System32 before `PATH`, and System32 holds the AMD
driver's `amdhip64_7.dll`, which lacks entry points the engines need. So an engine run without the HIP runtime beside
it exits with 0xC0000139, and a test hangs or crashes. `Build-engine.cmd` copies the HIP runtime (`amdhip64_*.dll`,
`amd_comgr*.dll`, `rocm_kpack.dll`) beside the engines and, with `--tests`, builds the tests there
([DEVELOPING.md](DEVELOPING.md#gpu-tests)). For a build made by hand, copy those DLLs next to the program, and put the
SDK's `bin` on `PATH` for rocBLAS and hipBLASLt. Compare two builds with `npm run ab` in `app/`. Model configurations
on this PC (in the main checkout's `user-data`): Qwen3.8 IQ3_S (`iq3_s.json`), DeepSeek V4.1 IST-DAS 2.00 bpw
(`deepseek-v4.1-flash-ist-das-2.00bpw.json`) and Qwen4-35B-A3B (`Qwen4-35B-A3B-UD-Q4_K_S.json`).

## Results

Lines after each step, by `tools/loc_report.py` (one row per step: the last commit of the step).

| Step | Commit | Lines after | Change from baseline | Notes |
|---|---|---:|---:|---|
| baseline | `06fcbe98` | 493,148 | — | |
| A0, A1 | `d757595f` | 493,367 | +219 | the line counter and the layering test |
| A2 | `87d20a5c` | 492,885 | −263 | the Python programs: moves, then one copy of each helper |
| A3 | `0bb91482` | 492,909 | −239 | moves only |
| A4 | `874ed84c` | 492,906 | −242 | DeepSeek's OS helpers moved to `base/platform` |
| A6 | `89a96beb` | 491,154 | −1,994 | 8 SYCL copies replaced by the shared sources |
| A5 | `62bb0aac` | 490,952 | −2,196 | the shared command loop, state descriptor, window planner and expert-store helpers |
| A2b | `043ccf2e` | 490,670 | −2,478 | a second Python sweep |
| B2 | `b1002bd0` | 489,879 | −3,269 | DeepSeek's plain draw on the shared sampler; ~710 never-compiled lines removed |
| B1 | `35311604` | 486,846 | −6,302 | `src/kernels` and `src/prefill` split; 5 never-compiled SYCL copies removed |
| B3 | `46a56add` | 486,724 | −6,424 | multi-GPU expert code's duplicates merged |
| D-1 | `4349f4c4f` | 493,302 | +154 | the old DeepSeek engine's code in `ds4::Model` deleted (−8,409) and the kernels only it called (−384); counted after D-2 (+296) and D-4 (+77); a merge of `main` before it had added Strataq's later work |
| D-5 | `dccebeb03` | 493,580 | +432 | the shared CPU-expert lane, both engines on it (+278 in all) |
