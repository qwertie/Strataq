# The code-sharing refactor

> **Current state (Dec 2026):** Phases A, B, and D (D-1 through D-5) are complete. Strataq ships two paged engines
> (`strata-qwen4` for Qwen3.8 / Qwen4-35B / Qwen3.6 and `strata-ds41` for DeepSeek V4.1), built on shared layers
> (`engine/src/base/` → `common/` → `models/common/` → `models/<family>/` → `program/`), one settings reader
> (`strata::settings()`), `gpu::` runtime stand-ins, `CardPipelineModel`, and `CpuExpertLane`. SYCL, Metal, Python
> CLI/server, legacy S2 2-bit format, Pre-AVX2 CPU, and Pascal/Volta (`sm_60/61/70`) paths have been removed.
>
> - Target layout, top engine files, and rules for new code: [ARCHITECTURE.md](ARCHITECTURE.md).
> - Building, Windows HIP gotchas, Docker CUDA compile check, GPU tests, and benchmarking: [DEVELOPING.md](DEVELOPING.md).
> - Carrying upstream Strata changes over: [UPSTREAM_PORTING.md](UPSTREAM_PORTING.md).
> - Completed Phases A–D logs, D-3/D-5 benchmark tables, and historical line counts: [archive/REFACTOR_HISTORY.md](archive/REFACTOR_HISTORY.md).

## D-3: one settings reader

The rules for engine settings are in [ARCHITECTURE.md](ARCHITECTURE.md#rules-for-new-code) ("One settings reader"); the
design behind them:

**The reader.** `strata::Settings` (`engine/include/strata/base/settings.hpp`, layer 0: it knows no setting's name) is
an abstract source of settings, and `strata::settings()` gets the one the process uses: the one a test installed with
`install_settings`, else `EnvironmentSettings`, a copy of the environment taken on first use plus what the engine sets.
It is header-only. Each kind has one meaning: `is_on(name, default)` and `tri` read a switch (`1`/`y`/`Y` on,
`0`/`n`/`N` off); `int_or`, `i64_or` and `double_or` read a number; `text` gets the value (`nullptr` when unset or
empty). Any other value warns once on stderr and returns the default. `set`, `set_default` and `unset` update both the
store and the environment. On Windows, names match without case.

**Live changes:**
- The paged engines' own options (`--rows`, `--expert-skip-hack`, `--route-prior-pct`, ...) are entries of the one list
  marked `live`. `CHANGE_SETTINGS` and `GET_MEMORY_USE` name settings by their primary name (or registered alias).
- One function (`read_paged_settings`) reads every paged setting from a settings source (`strata::settings()` at start;
  `MemorySettings` overlaid on current values for live changes). Accepted changes update `strata::settings()` and apply
  between steps on the engine's own thread.
- Persistence is per change and belongs to the server (`POST /api/memory` with `save` writes `--<name> <value>` into
  the model configuration's `args`).
- Not folded yet: `prefill-chunk` (handled separately by `change_settings`) and server-side pre-validation.

**Declaring a setting.** Primary (`Default`/`OptIn`/live) settings live in `engine/src/common/settings_list.cpp`;
minor (`Rollback`/`Experimental`/`Debug`) settings live in `engine/src/common/settings_list_minor.inc`. Each entry
gives name, kind, owner, status, and a one-line doc; defaults stay where the setting is read. `kAliases` maps older
option/setting names to their primary. `tools/source-rules/settings-list.test.ts` checks the list against all reads,
and `tools/source-rules/settings-reader.test.ts` blocks direct `getenv`/env writes in engine code. Unknown `STRATA_*`
and `DS4_*` variables warn once at startup (`report_unknown_settings`).

## Rules for each step

- One subsystem per commit, so a reviewer can read the work commit by commit.
- A commit that fills a new folder updates that folder's `README.md` and the path map in
  [UPSTREAM_PORTING.md](UPSTREAM_PORTING.md#path-map).
- Upstream's `CONTRIBUTING.md` rules about byte-identical default paths and agreeing a refactor in an issue first do
  not apply to this fork.

## Open issues

Found during the work; each needs a decision or a later step:

- **Remaining `engine/src/core/` files:** `expert_cache`, `expert_source`, `peer_experts`, and `remote_experts` still
  live in `engine/src/core/` waiting for `engine/src/base/gpu/` allocation/device helpers.
- **Two CPU worker pools, not merged.** `ds4::Pool` (`ds4_pool.hpp`) and `ExpertPool` (`engine/src/common/kernels/cpu/pool.cpp`)
  differ in job model, claim layout, parking, NUMA affinity, and stall watchdog; a shared-wait prototype was 8 lines
  longer and could not be measured on a multi-node PC. Left separate.
- **DeepSeek's speculative draft/verify sampler stays in `models/deepseekv41/vendor/sampler.cu`.** DeepSeek's plain draw
  uses shared `sample_tokens`, and both samplers share Philox/penalty-bitmap device helpers via
  `engine/include/strata/common/kernels/sampler_penalties.cuh`. DeepSeek's speculative modes (`SpecList`,
  `sample_draft`, `sample_verify`) use distinct Philox streams from Qwen's ring-based `spec_draft_sample`, so they
  stay separate to preserve DeepSeek's sampled tokens.
- **DeepSeek's quant kernels (`ds4_iq.cu`, `ds4_gguf.cu`, `ds4_tq.cu`) are not copies of the shared ones.** They use
  F32 per-32 activation scales and fused gate/up/down expert blobs, whereas shared kernels use llama.cpp's F16 `q8_1`
  scales. The CPU lane already uses the shared Q8F (`q8f.hpp`) and trellis (`tq_cpu.hpp`) CPU kernels.
- **Ideas to port to per-32 Q8F CPU rows (`q8f.hpp`):** micro-benchmarks on Zen 4 AVX-512 found Q8F slower than the
  deleted Q8_K rows for IQ2_XS (−20% to −25% at 2–4 tokens) and IQ2_XXS (−6% to −13%). Potential future speedups:
  single-pass gate+up activation load on AVX-512, vectorized `pshufb` IQ2_XS sign decode, and delaying float scale
  multiplication across 256-value blocks.
