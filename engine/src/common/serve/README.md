# src/common/serve/

The engine side of the [request-ID protocol](../../../../docs/contracts/requests.md), and the shared paged engine.
The app's side is `app/src/engine/engine.ts`. Headers: `engine/include/strata/common/serve/`. Libraries:
`strata_serve` (no GPU) and `strata_paged` (the paged engine).

- `loop.hpp`: `Input` reads the server's lines on a thread of its own (STOP raises a flag that a running request
  checks; other lines wait in a queue). `Loop` hands the engine its own commands and meanwhile answers the shared
  ones. An engine says what it does through `EngineHooks`.
- `paged_engine.hpp`: the paged engine that `strata-qwen4` and `strata-ds41` run
  ([MEMORY_MANAGER_PLAN.md](../../../../docs/MEMORY_MANAGER_PLAN.md#one-shared-paged-engine)). A family plugs in
  through `PagedModel` (`paged_model.hpp`), which also writes the `INFO` and `DONE` lines, so their fields differ by
  family. `paged_start.cpp` does the start that comes before it. The pools open empty: the engine says `READY` and
  fills them while it serves, the GPUs' first.
- `gpu_fatal.hpp`: after a fatal GPU error the device cannot be used again, so the engine prints
  `ERR fatal GPU error: <reason>` and exits at once with code 3. The app's server then unloads the model and shows
  why the engine stopped (`app/src/server/app.ts`).
- `chunk_pieces.hpp`: on an integrated GPU under Windows, a pool chunk that lands in shared memory as one piece is
  taken again in 16 MiB pieces, which fill more of the dedicated memory.
- `decode_selection.hpp`, `token_budget.hpp`, `conversation_residency.hpp`: which conversations decode in a step and
  which stay in VRAM. `concurrent` limits the conversations that decode together, not those admitted or kept in VRAM.
  `tokens-max` caps the tokens of all GPU-resident conversations, each counted once however its pages are laid out.
  `max-context-live` may not exceed it or the loaded capacity, and `vram-conversations` may not fall below
  `concurrent`; the engine refuses a settings change that breaks these.

## Which engine uses it

Both command loops ([ARCHITECTURE.md](../../../../docs/ARCHITECTURE.md#the-command-loops)) use `Input`, `Loop`,
`request.hpp`, `request_output.hpp` and `memory_report.hpp`.

- **The paged engine** queues and places requests itself, and its command loop keeps answering between decode
  steps. A request may be preempted by one of higher priority; the app's client then sends it again
  (`app/src/engine/engine.ts`).
- **Qwen3.6** (`Serve` in `engine/src/models/qwen36/q36_engine.cu`) cannot queue requests, so the app's client
  limits the generations in flight to its `request_capacity`. It skips empty lines. QUIT is not a command there (it
  gets an `ERR`); it ends when its standard input closes.

The app refuses an engine without the `requests` capability. `Input`'s `quit_ends_request` and
`parse_request_line`'s `keys_after_file` were the old DeepSeek engine's habits; no engine passes them now.
