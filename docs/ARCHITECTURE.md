# How the code is organized

Strata's code is arranged in layers, from all-purpose code at the bottom to programs at the top. Code may use
the layers below it, never the ones above it. Folder names are intentionally chosen in **alphabetical order by level**
— from low-level `base/` up through `common/` and `models/` to high-level `program/` in `engine/` (and `base/` through
`server/`/`ui/` to `scripts/` in `app/`) — so shared code sorts before the code that calls it. The layout is being
introduced step by step ([REFACTOR_PLAN.md](REFACTOR_PLAN.md)); until it is complete, some code is still in the old
folders listed [at the end](#old-folders).

## Two stacks that meet at run time

- **The engine** is C++ (with CUDA or HIP for the GPU), in `engine/`. Sources are in `engine/src/`, headers in
  `engine/include/strata/`, and the two mirror each other: the headers of `engine/src/common/state/` are in
  `engine/include/strata/common/state/`.
- **The app around it** is TypeScript in `app/` (with a little Rust for the desktop window): the server, the page
  and the desktop window. The server runs on Node.js 24 straight from its `.ts` files (Node turns them into
  JavaScript as it loads them, with `--experimental-transform-types`), so only the page needs a build.
- Neither stack imports the other. The server starts an engine program (built from `engine/src/program/`) and talks to
  it over the engine's standard input and output. What both sides must agree on is in `docs/contracts/`.

## The C++ layers

| Layer | Folder | What belongs here | May use |
|---|---|---|---|
| 0 | `engine/src/base/` | All-purpose code with no inference knowledge | `engine/third_party/` only |
| 0 | `engine/src/base/gpu/` | The device runtime interface (memory, copies, streams, events, graphs), one implementation per backend; GPU hardware traits; the HIP compat headers | `engine/src/base/`'s own files, `engine/src/base/platform/` |
| 0 | `engine/src/base/platform/` | Operating-system services: files read at an offset, mapping, NUMA, thread pinning, free RAM, worker pools | `engine/src/base/`'s own files (the settings reader) |
| 1 | `engine/src/common/` | Inference code that does not depend on a model | layer 0 |
| 1 | `engine/src/common/artifact/` | GGUF reading, quantization block formats, CPU reference dequantizers | |
| 1 | `engine/src/common/experts/` | The expert store: RAM tier, VRAM slots, prefetch, eviction | |
| 1 | `engine/src/common/kernels/` | Device kernels that work for any model | |
| 1 | `engine/src/common/sample/` | The sampler chain, logit bias | |
| 1 | `engine/src/common/serve/` | The engine protocol, request queue, scheduler, streaming, cancel; and the shared paged engine | |
| 1 | `engine/src/common/spec/` | Speculative decoding: drafting, accept/reject, rollback | |
| 1 | `engine/src/common/state/` | Per-conversation state: the state descriptor, page pool, snapshots, swap, conversation files | |
| 2 | `engine/src/models/common/` | Code shared by several model families: model geometry, tensor layout tables, GDN / gated attention / MoE-routing layers and their kernels | layers 0–1 |
| 3 | `engine/src/models/<family>/` | One model family's engine: `deepseekv41`, `glimmer` (Muse Glimmer), `nemochonk` (Mistral 5 Nano), `qwen38` | layers 0–2; never another family |
| 4 | `engine/src/program/` | One thin `main()` per program | layers 0–3 |

Inside `engine/src/common/`, the subfolders may use each other as long as they do not form a cycle.
`tools/source-rules/layering.test.ts` checks each `#include "strata/..."` against these layers.

### The command loop

An engine program is a command loop plus a model. The loop speaks the server's line protocol (`docs/contracts/`).

- **The paged engine** — `engine/src/common/serve/paged_engine.cpp`, with its start in `paged_start.cpp`. Conversations live
  in page pools (GPU, RAM, SSD): several decode in one step, and one that is not decoding is paused down a tier
  instead of dropped. `strata-qwen4` (`engine/src/program/qwen4_main.cpp`) runs it for Qwen3.8, Qwen4-35B and
  Qwen3.6, `strata-ds41` (`engine/src/program/ds41_main.cpp`) for DeepSeek V4.1, `strata-nemochonk`
  (`engine/src/program/nemochonk_main.cpp`) for Mistral 5 Nano, and on one GPU `strata-glimmer`
  (`engine/src/program/glimmer_main.cpp`) for Muse Glimmer, which has no experts: its pools hold conversations only. The `PagedModel` adapters of the first two
  share the layer-2 `CardPipelineModel` base (`engine/include/strata/models/common/card_stage.hpp`): each card
  supplies a `CardStage` for launch, poll and state-write waits. Preparing, finishing and committing a group stay in
  the family adapter. **New engine work goes here.**

The paged engine owns placement and creates conversation state when it is needed. The app's engine client does not
choose an execution slot ([engine protocol](contracts/protocol.md)).

Qwen3.6 had an engine of its own, `strata-q36`, with an older loop that allocated a session for the whole context per
conversation. It was deleted in December 2026. Qwen3.6 differs from Qwen4-35B only in parts that a model either has
or lacks: it has no hyper-connections, no indexer and no per-layer embeddings (PLE), and its GDN layers' output gate
is SiLU instead of sigmoid. So it runs through seams in `strata-qwen4`, on Qwen4-35B's compiled shape: a plain
residual instead of hyper-connections, dense attention over all cells instead of an indexer's selection, and the
gate as a choice. Add a model that differs only in such parts the same way, not as another engine.

**A model's feature choices are compile-time template parameters, picked once at launch, not branches in kernel
loops.** Each GDN kernel that applies the output gate, for example, takes the gate as a template argument, and its
launcher picks the instance from the model's geometry (`ModelGeometry::gdn_out_gate`), so the kernels' loops test
nothing about the model.

## Top engine files

Quick map for jumping straight to the main engine subsystems (in layer order):

| Area | Key files |
|---|---|
| Settings & GPU stand-ins (Layer 0) | `engine/include/strata/base/settings.hpp`, `engine/include/strata/base/gpu/runtime_calls.hpp`, `engine/include/strata/base/platform/memory_manager.hpp` |
| Settings catalog (Layer 1) | `engine/src/common/settings_list.cpp` (`Default`/`OptIn`/live + parser), `engine/src/common/settings_list_minor.inc` (`Rollback`/`Experimental`/`Debug`) |
| Shared paged engine (Layer 1) | `engine/src/common/serve/paged_engine.cpp` (loop & stepping), `paged_engine_sessions.cpp`, `paged_engine_experts.cpp`, `paged_engine_settings.cpp`, `paged_start.cpp` |
| Shared quantized kernels (Layer 1) | `engine/src/common/kernels/cuda/native_mmvq.cu`, `engine/src/common/kernels/cuda/sampler.cu`, `engine/include/strata/common/kernels/sampler_penalties.cuh`, `engine/src/common/kernels/prefill/moe_mmq.cu` |
| Shared multi-family runtime (Layer 2) | `engine/include/strata/models/common/card_stage.hpp`, `engine/src/models/common/cpu_lane.cpp`, `engine/src/models/common/kernels/cuda/native_moe.cu` |
| Qwen3.8 / Qwen4 / Qwen3.6 (Layer 3) | `engine/src/models/qwen38/paged_model.cpp`, `engine/src/models/qwen38/layer.cpp`, `engine/src/models/qwen38/prefill/prefill_run.cpp`, `prefill_layer_major.cpp`, `prefill_stages.cpp`, `gdn_kernels.cu`, `kernels.cu` |
| DeepSeek V4.1 (Layer 3) | `engine/src/models/deepseekv41/paged_model.cpp`, `ds4_model.cu`, `ds4_prefill.cu`, `ds4_verify.cu`, `ds4_kernels.cu`, `ds4_iq.cu`, `ds4_gguf.cu` |
| Mistral 5 Nano (Layer 3) | `engine/src/models/nemochonk/paged_model.cpp`, `model.cpp`, `prompt.cpp`, `weights.cpp`, `cpu_experts.cpp`, `lent_experts.cpp`, `kernels/cuda/` |
| Muse Glimmer (Layer 3) | `engine/src/models/glimmer/paged_model.cpp`, `model.cpp`, `kernels/cuda/layer.cu` |
| Entry points (Layer 4) | `engine/src/program/qwen4_main.cpp` (`strata-qwen4`), `ds41_main.cpp` (`strata-ds41`), `nemochonk_main.cpp` (`strata-nemochonk`), `glimmer_main.cpp` (`strata-glimmer`) |

## The app's layers

Like the engine, `app/src/` folders are intended to sort alphabetically from lowest level (`base/`) to highest level
(`server/`, `ui/`, and `app/scripts/`):

| Layer | Folder | What belongs here | May use |
|---|---|---|---|
| 0 | `app/src/base/` | What the server and the page share: the API and engine-report types, model configurations and their engine arguments, the settings catalog (labels, help, ranges), formatting | nothing |
| 1 | `app/src/chat/` | The model's text side: the tokenizer, chat templates, converting API requests into messages, parsing the model's output (reasoning, tool calls) | `base/` |
| 1 | `app/src/downloads/` | Downloading models, their add-ons and prebuilt engines: the catalog (`data/downloadable-models.json`), resumable transfers and the download queue | `base/` (see note below) |
| 1 | `app/src/engine/` | Starting an engine program, finding builds/libraries, and the line protocol (`docs/contracts/`) | `base/` (see note below) |
| 1 | `app/src/mcp/` | Talking to MCP servers, whose tools the Chat page's model can use: the stdio and HTTP transports, the tool server file | `base/` |
| 1 | `app/src/packs/` | Creating and validating on-disk engine packs (`strataq-packs/`) and drafter/companion files from GGUF models | `base/` (see note below) |
| 2 | `app/src/server/` | The HTTP server: the OpenAI and Anthropic APIs, model configuration files, the loaded model, the API monitor, the Chat page's tool loop | layers 0–1 |
| 2 | `app/src/ui/` | The page (React and Legend-State) | `base/` |
| 3 | `app/scripts/` | Developer tools run with `node` (the A/B speed tool, the answer-parity check) | anything |

*Current Layer 1 note:* `base/`, `chat/`, `mcp/`, `server/`, and `ui/` follow the strict layer order with no upward
edges. Between Layer 1 siblings, two small mutual dependencies remain from the TypeScript port: `downloads/engine-setup.ts`
imports from `engine/{builds,launch}.ts` while `engine/builds.ts` imports from `downloads/gpu-libraries.ts`; and
`engine/launch.ts` imports from `packs/{companions,packs}.ts` while `packs/{packs,drafter-pack}.ts` imports
`STRATAQ_FOLDER` from `engine/builds.ts`. Avoid adding new cross-sibling edges in Layer 1.

Inside `app/src/ui/`: `common/` (widgets that know nothing of Strataq) comes before `data/` (talking to the server),
`parts/` (widgets that know Strataq's settings) and `pages/` (one folder per entry of the navigation
rail). A page is built from those widgets: when two pages need the same kind of thing, it moves down to `parts/` or
`common/`. Widgets take *holders* (anything
with `get` and `set`, Legend-State observables included), and validation messages are found by the holder's field
path (`common/validation.ts`).

`app/desktop/` is the desktop window. It does not include the page: it starts the server (or uses one that is
already running) and shows the server's page, so the browser and the window always show the same thing.
The one difference: the window lets that page open the system's file dialogs (Tauri's dialog plugin, allowed for
`http://127.0.0.1` and `localhost` pages in `app/desktop/capabilities/`), which `app/src/ui/common/desktop.ts`
calls, so path boxes have a **Browse…** button only in the window.

`app/agentic-react-chat/` is the Chat page's library, which has its own repository. Strataq holds a copy of it (a git
subrepo), builds it into its `dist/` folder with the app's TypeScript, and imports the compiled files. The app's code
uses it; it never uses the app.

## Language-neutral

`docs/contracts/` holds what the engine and the app must agree on: the engine protocol and the memory reports. It
depends on nothing.

## Where does new code go?

1. Would a program that is not an inference engine want it? Then `engine/src/base/` or `app/src/base/`.
2. Would every model use it? Then `engine/src/common/` (or, in the app, `app/src/chat/` and `app/src/engine/`).
3. Do two or more model families use it? Then `engine/src/models/common/`.
4. Otherwise, the family's folder in `engine/src/models/`.

## Rules for new code

These replace practices that the old code has, and that new code must not copy:

- **Do not copy a file to make a variant.** Not into another engine's folder. Share it, and put the difference
  behind an interface or a compat header.
- **Code in `engine/src/common/` and `engine/src/models/` does not call the CUDA runtime (`cudaMalloc`, `cudaMemcpyAsync`, …)
  directly.** It uses `engine/src/base/gpu/`, so that it can be built for every backend. Copies, waits, events and streams
  go through the stand-ins in `engine/include/strata/base/gpu/runtime_calls.hpp` (`gpu::copy_async` for `cudaMemcpyAsync`,
  `gpu::synchronize_stream` for `cudaStreamSynchronize`, …), which take the runtime call's arguments and which a tool
  can watch. Other runtime calls (graphs, kernel launches, device queries) are still made directly.
- **No settings in file-wide global variables.** Pass per-session or runtime configuration explicitly in structs instead
  of scattering file-scope globals. (Legacy globals in `engine/src/models/qwen38/layer.cpp` are currently grouped into an
  interim `LayerRuntimeConfig` singleton; new code should pass its config struct rather than adding global state.)
- **One settings reader.** Engines do not each read or parse their own environment variables: they ask
  `strata::settings()` (`engine/include/strata/base/settings.hpp`) for a setting by its name (`gpu-experts-only`,
  never `STRATA_GPU_EXPERTS_ONLY`), and they set a value with `settings().set` or `set_default`, never with the C
  library. Every setting is listed once, by hand, in `engine/src/common/settings_list.cpp` (`Default`/`OptIn`/live) or
  `engine/src/common/settings_list_minor.inc` (`Rollback`/`Experimental`/`Debug`) with its kind, owner, status
  and what it does; the command-line option `--gpu-experts-only` and the variable `STRATA_GPU_EXPERTS_ONLY` come from
  the name, and the command line wins. An option that is only a setting is not parsed by the engine itself. Older
  names of settings and engine options are aliases in the same file, which the start resolves to the primary name
  (`get_primary_option` for an engine's own options) ([REFACTOR_PLAN.md](REFACTOR_PLAN.md#d-3-one-settings-reader)).
  The source rules in `tools/source-rules/` check these two rules:
  `npm run ts -- --test "../tools/source-rules/*.test.ts"` in `app/`, which `ctest --preset cpu-check` also runs where
  Node.js 24 is installed. Each rule file lists its exemptions.
- **Model-specific code does not go in a folder called `core` or `common`.**
- **`main()` calls a library.** It is not the engine itself: `strata-qwen4`'s `main()` is one call to
  `strata::qwen38::run_paged_engine`, which parses the options with `parse_options` (`engine/src/models/qwen38/`).
- **No import or include cycles,** and no reaching up a layer.
- **Change the engine's settings, protocol or program names → bump the app contract number** (`APP_CONTRACT` in
  `app/src/base/engines.ts`), so that an app never takes engine packages that do not fit it
  ([ci/installer-packaging/README.md](../ci/installer-packaging/README.md#the-app-contract-number)).

## Old folders

These are emptied by the refactor and then deleted. Until then, code in the new folders may still use them. Where
each file goes is listed in [UPSTREAM_PORTING.md](UPSTREAM_PORTING.md#path-map).

| Old folder | Goes to |
|---|---|
| `engine/src/core/` | split. Done (A3): `engine/src/base/gpu/`, `engine/src/common/state/`, `engine/src/common/sample/`, `engine/src/models/common/`, `engine/src/models/qwen38/`, `engine/src/program/`. Done (A5): the expert store's host-only parts, to `engine/src/common/experts/`. Left: the expert store's parts that call the CUDA runtime directly (`expert_cache`, `expert_source`), for `engine/src/common/experts/` once `engine/src/base/gpu/` offers those calls; its multi-GPU parts (`peer_experts`, `remote_experts`), which use the shared native GGUF expert backend in `engine/src/models/common/kernels/`; and the files that must be split first (A5) |
| `src/kernels/` | split. Done (B1): `engine/src/common/kernels/`, `engine/src/models/common/kernels/`, `engine/src/models/qwen38/kernels/`; the folder is gone |
| `src/prefill/` | split. Done (B1): `engine/src/common/kernels/prefill/`, `engine/src/models/qwen38/prefill/`; the folder is gone |
