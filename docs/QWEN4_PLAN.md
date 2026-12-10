# Qwen4-35B-A3B in one engine: plan

Status: steps 1 (the new name), 2 (shape templates) and 3 (Qwen4 in the engine and the app's pack) are done.
Qwen4-35B-A3B (Unsloth UD-Q4_K_S) loads in `strata-qwen4` through the app and answers on the Strix Halo (HIP), and
drafts with the MTP block in its GGUF (section 4). It ships no expert profile: the cache ranks its experts evenly until
the engine has saved one from the user's own use (`--expert-profile-save`, docs/ENGINE_NOTES.md). Its answers were
checked against llama.cpp's, and its speed was measured (docs/ENGINE_NOTES.md). Not yet: a layer split across GPUs
(needs that profile; not tried), Qwen4's picture reader, a long-context needle test.

## Goal

One engine program, renamed from `strata-q38` to `strata-qwen4`, runs Qwen3.8-Flash-Next and Qwen4-35B-A3B, and any
other model of the same architecture whose sizes it was compiled for. Presets and other files that name `strata-q38`
keep working.

## What the models are

- Both GGUFs declare the architecture `qwen4exp`. Qwen4-35B-A3B is Flash-Next's design (hyper-connections, QSA
  attention with an indexer, the PLE table, GDN layers, an MTP block) at Qwen3.6-35B-A3B's sizes. Upstream runs its
  GGUF on the Flash-Next engine compiled for the shape `q4_lite` (`docs/QWEN4_35B.md` upstream).
- Qwen says Qwen3.8-Flash-Next previews the architecture of Qwen4. Qwen4-Flash is not out and has no published sizes,
  so whether it fits this engine is unknown.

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

## 1. One program, several compiled shapes

Today the shape is chosen when the engine is configured (`-DSTRATA_GEOMETRY`, `engine/cmake/strata_geometry.cmake`),
and about 60 of the objects that `strata-q38` links depend on it (the header dependencies of the HIP build).

- **The fixed sizes.** Each compiled shape is a type with its sizes as a `static constexpr ModelGeometry g`
  (`FlashNext`, `Qwen4_35B`, in `include/strata/core/geometries/`). One list in `core/geometry.hpp`,
  `CompiledShapes`, names the shapes that are compiled, and `geometry_checks.hpp` checks each of them against what
  the kernels support. Upstream's synthetic shapes `q4_big`, `q4_mid` and `q4_deep` were removed.
- **Choosing at load.** The model's `ModelGeometry` is read from the GGUF as before. `find_kernel_shape` picks the
  compiled shape whose fixed sizes match and `set_kernel_shape` makes it the one that runs. Otherwise the model is
  refused, naming for each shape the first key that differs. The layer count, expert count, vocabulary, context and MTP layers stay
  run-time sizes, so pruned or fine-tuned variants of either model load.
- **Kernels are templates, not copies.** Each kernel and `__device__` helper that used a file-level constant becomes
  `template <class S>` and starts with the names it had (`constexpr int N = S::n_embd, HC = S::hc, ...`). The kernel
  bodies do not change, so upstream hunks inside them still apply. Each launch function picks the instance of the
  loaded model's shape with `with_kernel_shape([&](auto shape) { using Shape = decltype(shape); ... })`. Adding a
  shape means adding one entry to the list and rebuilding.
- **Host code reads the model's geometry.** `kCompiledGeometry` goes away. `model.cpp`, `prefill.cpp` (its buffer
  sizes), `verify.cpp`, `gguf_reader.hpp`, `family_layout.hpp`, `ngram.hpp`, `model.hpp` (the drafter's geometry) and
  `remote_experts.cpp` use the loaded model's geometry, or `get_kernel_geometry()`. The CPU expert code
  (`expert.hpp`, `native_expert.hpp`) uses run-time sizes, and arrays the largest shape's; the prompt path's fused
  expert kernels (`moe_fused.hpp`) are templates.
- **Hand-written Flash-Next sizes** that the Qwen4 sizes would break are made shape-generic. Found so far:
  `prefill/kernels.cu` (`split_q`, `gate_attn`: 24 heads), `qsa_pattn.cu` (12 query heads per KV head),
  `native_flash_attn.cu` (24 × 256); `native_router_top10` is still to be checked. Fast paths that check for Flash-Next's sizes
  and fall back otherwise (`iq_kernels.cu` `n_ff == 640`, `moe_ws_*`, `verify_kernels.cu` `n == 2560`) stay as they
  are; Qwen4 takes the general path until a measurement says otherwise.
- `strata_geometry.cmake` and the `-DSTRATA_GEOMETRY` option are removed, so one mechanism is left. Shared code
  that the DeepSeek and Qwen3.6 engines also link (the expert sources, the CPU experts) still reads the Qwen shape;
  those engines never set one, so they get the first, `FlashNext`, as before.

The cost: the templated kernels compile once per shape, so builds of those files take longer and the program grows.
Flash-Next's instance is the same code as before: on the Strix Halo (HIP, 2026-12-07), `npm run parity -- run iq3_s
--exact` gave bitwise the same numbers as the engine of the commit before, in every setup. An A/B speed run is still
to do.

## 2. Qwen4 on top of it

Upstream's engine fixes for the Qwen4 GGUF, written shape-generically: `89561aaaf`, `3e862df6e`, `8edd10483`,
`c3fefe0ca`, `355b7629c`, `2ac61e992` (the MTP block in the file, `nextn_predict_layers`, `compress_ratios` with
the extra block, `qsa_pattn` with 8 query heads per KV head), `b1d001a2d` (the MTP block's hyper-connection tensors),
`c1b6a2cb8f` (QSA prompt rows). They are logged in [UPSTREAM_PORTING.md](UPSTREAM_PORTING.md) as carried over out
of order; its "last commit" line does not move.

## 3. The new name

- `strata-q38` becomes `strata-qwen4` in the CMake target, `Build-engine.cmd` and `Build-engine.sh`,
  `CMakePresets.json`, the app, the docs and comments. The folder `engine/src/models/qwen38` and the namespace
  `strata::qwen38` keep their names for now: renaming them would touch about 225 files and break the path map for
  upstream ports.
- **Old names, in two places:**
  - `app/src/base/engines.ts`: the engine's entry lists `formerNames: ['strata-q38']`, and the one function that
    matches a program name to an engine uses it. A preset whose `exe` names `strata-q38` therefore runs the newest
    `strata-qwen4` build. `model-sizes.ts` and the parity scripts use that function instead of their own `/q38/`
    tests.
  - `Build-engine.cmd` and `Build-engine.sh` accept `strata-q38` as the old name of `strata-qwen4`.
- A preset's `arch` stays `qwen4exp` for both models, since that is what both GGUFs declare. The app tells the models
  apart by their sizes only for labels and memory estimates.

## 4. Model files

The app makes a model's pack on its first load (`app/src/packs/`, from new-ui), so Qwen4 gets a pack like Qwen3.8's
with no Python and no rewritten copy of the GGUF. The published GGUF (Unsloth UD-Q4_K_XL, from the tensor listing in
upstream's `qwen4_intake_fixtures`) differs from Flash-Next's in two ways:

- **Merged tensors.** In every layer, three tensors hold two of the engine's tensors each, the first part's rows
  before the second's (llama.cpp's `src/models/qwen4exp.cpp`, as upstream's `iq_pack.py` reads it). All are dense
  weights that are read once at start, and each part is a run of whole rows, so it is a run of bytes in the file.

  | In the file | Parts (rows) | Type in UD-Q4_K_XL |
  | --- | --- | --- |
  | `attn_qkv_gate` [2048, 12288] | `attn_qkv` (8192), `attn_gate` (4096) | Q8_0 |
  | `ssm_beta_alpha` [2048, 64] | `ssm_beta` (32), `ssm_alpha` (32) | Q8_0 |
  | `hc_attn_down_inject`, `hc_ffn_down_inject` [8192, 260] | `hc_*_down` (256), `hc_*_inject` (4) | Q8_0 |

  The GGUF readers show each part as a tensor of its own: a view of the merged tensor's rows, with no copying and no
  conversion. There are two readers: the engine's, which reads `attn_qkv` and `attn_gate` from the GGUF, and the
  app's `gguf.ts`, whose pack builder converts the small ones to BF16 for `dense.bin`, as it does for Flash-Next. The
  kernels do not change.
- **The MTP block `blk.40`** is left out of the trunk: the engine's geometry counts it in `n_mtp_layers` (section 2),
  and the pack builder leaves its experts out of `native_experts.txt`.

**The drafter.** The pack builder makes the drafter folder that `--mtp` reads from `blk.40` itself
(`app/src/packs/drafter-pack.ts`), as upstream's `mtp_qwen4_rt.py` did from a separate MTP file: the projections
become Q8_0 and the small tensors BF16, as in Flash-Next's drafter folder, and the routed experts keep the GGUF's
Q5_K rows, which `experts.txt` names, so the engine runs them with the trunk's native expert kernels. On the Strix
Halo, 4 prompts at temperature 0 gave the same answers with and without the drafter, with 301 of 611 drafts kept
(about 1.4 kept a step). The hidden input's norm per stream (`--mtp-hnorm stream`, as llama.cpp's graph does it) kept
fewer (288 of 650), so the default stays.

## 5. The app

The tokenizer accepts `tokenizer.ggml.pre = qwen4` (the `qwen35` rule with `ignore_merges`). Qwen4's chat template
and thinking switch are checked against Qwen3.8's. Model sizes are added only from measured files. The README and a
Qwen4 page are adapted from upstream's `QWEN4_35B.md`, with our own measurements.

## Order of work

1. The rename and the old-name lookup. Small, and it stands alone.
2. The shape templates with `flash_next` as the only listed shape: a pure refactor, checked by `parity --exact` and
   an equal A/B speed. Built for CUDA too, since it touches CUDA files.
3. The `q4_lite` shape, the upstream fixes, the hand-written sizes and the merged-tensor views in both readers; the
   CPU checks; one real Qwen4 run.
4. The app: tokenizer, model detection, labels, docs.
5. Later, only where measured faster: upstream's Qwen4 speed work, the fp8 KV cache, Qwen4 MTP drafting.

## Checks

Tokenizer output against llama.cpp's; Qwen4's answers against llama.cpp's (top-1 and KL) if `../llama.cpp` runs
`qwen4exp`; a long-context needle test; `/health`, `/v1/models` and one real request; the standard benchmark for both
models; the CPU checks and source rules. GPU work follows `C:\AI-models\MACHINE-LEASE.md`.

## Risks

- Step 2 rewrites large kernel files (`fused_gr.cu` alone is over 3,000 lines). Several other branches change the same
  files, so whichever lands second has conflicts to resolve.
- Every upstream measurement of Qwen4 on this engine is on NVIDIA cards. Upstream says its HIP build at this shape
  was measured on no AMD card.
- Upstream's Qwen4 code is two to three days old and still changing.
