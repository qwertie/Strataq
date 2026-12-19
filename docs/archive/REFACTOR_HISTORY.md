# Code-sharing refactor history (Phases A–D)

Historical phase tables, D-3/D-5 benchmark measurements, obsolete `B✓` test notes, and line-count records archived
from [REFACTOR_PLAN.md](../REFACTOR_PLAN.md). For the current architecture, open issues, and build/test workflows, see
[ARCHITECTURE.md](../ARCHITECTURE.md), [DEVELOPING.md](../DEVELOPING.md), and [REFACTOR_PLAN.md](../REFACTOR_PLAN.md).

## Measuring

Phases A to D-5 were measured in non-blank lines of Strata's own code, by `tools/loc_report.py`, against the
**baseline** `06fcbe98` (the last commit before this work): **493,148 lines** (C++ 249,138, Python 155,555, CUDA
72,947, other 15,508). The counter left out third-party code, community results and upstream's desktop app. It was
deleted with the Python programs (`313b8c23c`), so the [results](#results) end at D-5.

## Completed phases (A–D)

### Phase A: fully testable on the owner's PC (AMD Strix Halo, Windows)

| Step | Work | Est. | Status |
|---|---|---:|---|
| A0, A1 | The line counter, the baseline, this plan; the new folders, ARCHITECTURE.md, UPSTREAM_PORTING.md, the layering test | — | done |
| A2 | Upstream's Python programs: shared packages, no import cycles, one copy of each helper | 2–5K | done; moot since `app/` replaced them |
| A3 | Move every whole file whose new place is clear, unchanged | 0 | done |
| A4 | DeepSeek's own copies of host code | ~1K | `ds4_os.hpp` done; the sampler done in B2; the pool not merged |
| A5 | `engine/src/base/gpu`, then `engine/src/common/{state,serve,spec}` and the one-GPU parts of `engine/src/common/experts` | 3–7K | done except `ExpertCache`/`expert_source` and Qwen3.8 K/V |
| A6 | SYCL copies shared | ~2.4K | done; moot since `sycl/` was deleted |

### Phase B: changes NVIDIA-only code

| Step | Work | Est. | Status |
|---|---|---:|---|
| B1 | Split `src/kernels/` and `src/prefill/` by what they depend on | small | done |
| B2 | DeepSeek's own quant kernels and sampler replaced by the shared ones | 3–5K | plain draw shared; quant kernels kept |
| B3 | The multi-GPU parts of `engine/src/common/experts` (`peer_experts`, `remote_experts`) | ~0.5K | kept in `engine/src/core`; duplicates merged |

### Phase C: removed

C1 and C2 (share or generate the SYCL copies) became moot when `sycl/` was deleted.

### Phase D: DeepSeek V4.1 shaped like Qwen3.8

| Step | Work | Status |
|---|---|---|
| D-1 | Delete what the old DeepSeek engine `strata-dsv41` alone used from `ds4::Model` | done (`ds4_model.cu` 16,139 → ~9,200 lines) |
| D-2 | Split `ds4_model.cu` by job behind a private header | done (`ds4_model_impl.hpp` and `ds4_{model,load,prefill,verify,cpu_lane,dspark,engram,vision_tower,checkpoints}.cu`) |
| D-3 | One settings reader for every family; CUDA calls through `engine/src/base/gpu` | done (settings + copies/waits/events/streams stand-ins) |
| D-4 | Share per-card execution through `CardStage` and `CardPipelineModel` | done (`engine/include/strata/models/common/card_stage.hpp`) |
| D-5 | A shared CPU-expert service | done (`CpuExpertLane`) |

### D-3 results

- **getenv:** 928 calls before; none after in engine code.
- **Values that read differently:** about 70 switches that any value turned on now read `=0` as off; a switch set to `2`, `yes` or `on`, and a number with text after it, warn and read the default; `STRATA_AMD_COMMUNITY_TUNING` no longer takes `off`, `false` or `no`; negative numbers that some places clamped now count as unset.
- **Answers** (Strix Halo, HIP): `model_parity --exact` bitwise the `b26f591f7` snapshots for Qwen3.8 IQ3_S (7 setups) and DeepSeek V4.1 IST-DAS 2.00 bpw (8).
- **Speed** (paired starts, 3 rounds, medians): Qwen3.8 within noise (decode 66.4 / 40.1 / 43.2 / 36.9 before vs 66.1 / 40.4 / 43.4 / 36.6 after; prompt 1,134 vs 1,141 tok/s).
- **CUDA call stand-ins:** 1,370 calls moved across 60 files; `model_parity --exact` bitwise `137185291` (Qwen3.8) and `2edae7a38` (DeepSeek V4.1); speed within noise across paired starts (2026-11-29).

### D-5: one CPU-expert lane

`CpuExpertLane` (`engine/src/models/common/cpu_lane.cpp`, `engine/src/models/common/kernels/cuda/cpu_lane.cu`). Paired measurements (Strix Halo, 3-run medians, Qwen3.8 IQ3_S `--gpu-mib 40000`, DeepSeek V4.1 IST-DAS 2.00 bpw `--gpu-mib 57000`):

| Variant | Qwen3.8 | DeepSeek |
|---|---|---|
| GPU plans, host sums, own thread | 27.98 / 25.82 | 15.14 / 11.88 / 14.21 / 14.59 |
| the host plans (the GPU waits for it) | 27.53 / 24.98 | 14.94 / 10.75 / 12.49 / 13.46 |
| the GPU sums every row | 28.17 / 25.69 | 14.93 / 12.13 / 14.14 / 14.49 |
| the engine's thread answers (no own thread) | 28.07 / 25.88 | 13.23 / 10.65 / 14.00 / 14.41 |

Kept: GPU plans, own service thread, host sums (preserved all 14 DeepSeek greedy answers).

## B✓ test list (historical)

Written for the deleted original engines (`strata`, `strata-dsv41`) and run against `87d20a5c`. Still untested on the RTX 3060 + 3080 machine (both `sm_86`):
- `sm_90+` paths (`sampler_greedy_cluster_kernel`, NVFP4 on `sm_120`) and Ada (`sm_89`).
- Peer-expert direct path and `p2p_copies_data` (GeForce on Windows lacks P2P).

## Historical notes on deleted engines

- **Qwen3.6 (`strata-q36`, deleted Dec 2026):** old engine did not draft under `presence_penalty: 1.5`; `strata-qwen4` now runs Qwen3.6 and drafts under penalties.
- **DeepSeek (`strata-dsv41`, deleted):** old engine showed non-determinism across runs due to `expert-profile.bin` updates; compare `strata-ds41` tokens with a fixed expert profile.

## Results (baseline `06fcbe98` through D-5)

| Step | Commit | Lines after | Change from baseline | Notes |
|---|---|---:|---:|---|
| baseline | `06fcbe98` | 493,148 | — | |
| A0, A1 | `d757595f` | 493,367 | +219 | the line counter and the layering test |
| A2 | `87d20a5c` | 492,885 | −263 | Python programs: moves, then one copy of each helper |
| A3 | `0bb91482` | 492,909 | −239 | moves only |
| A4 | `874ed84c` | 492,906 | −242 | DeepSeek's OS helpers moved to `base/platform` |
| A6 | `89a96beb` | 491,154 | −1,994 | 8 SYCL copies replaced by shared sources |
| A5 | `62bb0aac` | 490,952 | −2,196 | shared command loop, state descriptor, window planner, expert-store helpers |
| A2b | `043ccf2e` | 490,670 | −2,478 | second Python sweep |
| B2 | `b1002bd0` | 489,879 | −3,269 | DeepSeek's plain draw on shared sampler; ~710 dead lines removed |
| B1 | `35311604` | 486,846 | −6,302 | `src/kernels` and `src/prefill` split; 5 never-compiled SYCL copies removed |
| B3 | `46a56add` | 486,724 | −6,424 | multi-GPU expert code's duplicates merged |
| D-1 | `4349f4c4f` | 493,302 | +154 | old DeepSeek engine code deleted (−8,409) and kernels (−384) |
| D-5 | `dccebeb03` | 493,580 | +432 | shared CPU-expert lane, both engines on it |
