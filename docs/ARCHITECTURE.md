# How the code is organized

Strata's code is arranged in layers, from all-purpose code at the bottom to programs at the top. Code may use
the layers below it, never the ones above it. The layout is being introduced step by step
([REFACTOR_PLAN.md](REFACTOR_PLAN.md)); until it is complete, some code is still in the old folders listed
[at the end](#old-folders).

Folder names are chosen so that, in alphabetical order, shared code comes before the code that uses it.

## Two stacks that meet at run time

- **The engine** is C++ (with CUDA or HIP for the GPU). Sources are in `engine/src/`, headers in `engine/include/strata/`, and the
  two mirror each other: the headers of `engine/src/common/state/` are in `engine/include/strata/common/state/`.
- **The programs around it** are Python packages at the top of the repository: the server, the `strata` command
  (the Terminal) and setup. They are at the top because they are import roots, and the release packages ship them
  under these names.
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
| 3 | `engine/src/models/<family>/` | One model family's engine: `deepseekv41`, `qwen36`, `qwen38` | layers 0–2; never another family |
| 4 | `engine/src/program/` | One thin `main()` per program | layers 0–3 |

Inside `engine/src/common/`, the subfolders may use each other as long as they do not form a cycle.

### The command loops

An engine program is a command loop plus a model. Both loops speak the server's line protocol (`docs/contracts/`), so the
server does not have to know which one it started.

- **The paged engine** — `engine/src/common/serve/paged_engine.cpp`, with its start in `paged_start.cpp`. Conversations live
  in page pools (GPU, RAM, SSD): several decode in one step, and one that is not decoding is paused down a tier
  instead of dropped. `strata-q38` (`engine/src/program/q38_main.cpp`) runs it for Qwen3.8 and `strata-ds41`
  (`engine/src/program/ds41_main.cpp`) for DeepSeek V4.1. Their `PagedModel` adapters share the layer-2
  `CardPipelineModel` base (`engine/include/strata/models/common/card_stage.hpp`): each card supplies a `CardStage` for
  launch, poll and state-write waits. Preparing, finishing and committing a group stay in the family adapter.
  **New engine work goes here.**
- **Qwen3.6's `Serve`** (`engine/src/models/qwen36/q36_engine.cu`, run by `strata-q36`) still has the older per-session
  loop. Each conversation holds a session allocated for the whole context, so conversations at once counts sessions
  (`--batch`); the paged engine counts rows instead, and its `slots` is that capacity, not an allocation.

Both expose the same [request-ID protocol](contracts/requests.md). The paged engine owns placement and creates
conversation state when it is needed. Qwen3.6's loop keeps its execution structures behind a shared adapter.
The Python client does not choose a solo path or an execution slot for an updated engine.

`engine/src/common/serve/README.md` lists which parts each one uses. When code says "session", "slot" or "`--batch`",
check which loop it means.

## The Python layers

| Layer | Package | What belongs here | May import |
|---|---|---|---|
| 0 | `terminal/strata_base/` | All-purpose code: processes, files, HTTP, hashing, downloads | nothing of Strata's |
| 1 | `terminal/strata_common/` | Strata-wide code: GPU detection, installing and finding engines, the model family catalog (`catalog.py`: the families, sizes, contexts and file pins), the GGUF reader, the engine protocol client, the client of the server's status API | `strata_base` |
| 2 | `terminal/strata_server/` | The API server (OpenAI and Anthropic compatible) and its web page | layers 0–1 |
| 2 | `terminal/strata_control/` | The Terminal's library: launch, status, connect, benchmarks | layers 0–1 |
| 3 | `terminal/strata_cli/` | The `strata` command's interface | layers 0–2 |
| 4 | `setup.py`, `terminal/tools/` | Setup from a source checkout, developer scripts | any |

Packages in the same layer do not import each other: what they share moves down a layer.

## Language-neutral

`docs/contracts/` holds what the C++ and Python sides must agree on: the engine protocol and the model
family catalog. It depends on nothing.

## Where does new code go?

1. Would a program that is not an inference engine want it? Then `engine/src/base/` or `terminal/strata_base/`.
2. Would every model use it? Then `engine/src/common/` or `terminal/strata_common/`.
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
  can watch; `tests/architecture/test_gpu_calls.py` checks it. Other runtime calls (graphs, kernel launches, device
  queries) are still made directly.
- **No settings in file-wide global variables** (as `g_kv_int8` and the other `qsa_set_*` switches in
  `engine/src/models/qwen38/layer.cpp`). Pass settings in a struct.
- **One settings reader.** Engines do not each read or parse their own environment variables: they ask
  `strata::settings()` (`engine/include/strata/base/settings.hpp`) for a setting by its name (`kv-grow`, never
  `STRATA_KV_GROW`), and they set a value with `settings().set` or `set_default`, never with the C library. Every
  setting is listed once, by hand, in `engine/src/common/settings_list.cpp` with its kind, owner, status and what it does;
  the command-line option `--kv-grow` and the variable `STRATA_KV_GROW` come from the name, and the command line
  wins ([SETTINGS.md](SETTINGS.md)). An option that is only a setting is not parsed by the engine itself. Older
  names of settings and engine options are aliases in the same file, which the start resolves to the primary name
  (`get_primary_option` for an engine's own options).
  `tests/architecture/test_settings_reader.py` and `test_settings_list.py` check it
  ([REFACTOR_PLAN.md](REFACTOR_PLAN.md#d-3-one-settings-reader)).
- **Model-specific code does not go in a folder called `core` or `common`.**
- **`main()` calls a library.** It is not the engine itself: `strata-q38`'s `main()` is one call to
  `strata::qwen38::run_paged_engine`, which parses the options with `parse_options` (`engine/src/models/qwen38/`).
- **No import or include cycles,** and no reaching up a layer, also not at run time (loading `setup.py` or a
  `terminal/tools/` script through `importlib` or `sys.path`). `tools/test_layering.py` checks the new folders;
  its `KNOWN_UPWARD_LOADS` lists the files that still do it.

## Old folders

These are emptied by the refactor and then deleted. Until then, code in the new folders may still use them. Where
each file goes is listed in [UPSTREAM_PORTING.md](UPSTREAM_PORTING.md#path-map).

| Old folder | Goes to |
|---|---|
| `engine/src/core/` | split. Done (A3): `engine/src/base/gpu/`, `engine/src/common/state/`, `engine/src/common/sample/`, `engine/src/models/common/`, `engine/src/models/qwen38/`, `engine/src/program/`. Done (A5): the expert store's host-only parts, to `engine/src/common/experts/`. Left: the expert store's parts that call the CUDA runtime directly (`expert_cache`, `expert_source`), for `engine/src/common/experts/` once `engine/src/base/gpu/` offers those calls; its multi-GPU parts (`peer_experts`, `remote_experts`, `remote_expert_opt`), which use the shared S2 expert backend in `engine/src/models/common/kernels/` (B3 kept them); and the files that must be split first (A5) |
| `src/kernels/` | split. Done (B1): `engine/src/common/kernels/`, `engine/src/models/common/kernels/`, `engine/src/models/qwen38/kernels/`; the folder is gone |
| `src/prefill/` | split. Done (B1): `engine/src/common/kernels/prefill/`, `engine/src/models/qwen38/prefill/`; the folder is gone |
| `serve/` | `terminal/strata_server/`; its all-purpose modules to `terminal/strata_base/` |
| parts of `terminal/strata_control/`, `setup.py`, `terminal/tools/` | `terminal/strata_base/`, `terminal/strata_common/` |
