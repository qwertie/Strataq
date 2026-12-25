# src/common/serve/

The engine side of the [engine protocol](../../../../docs/contracts/protocol.md), and the shared paged engine.
The app's side is `app/src/engine/engine.ts`. Headers: `engine/include/strata/common/serve/`. Libraries:
`strata_serve` (no GPU) and `strata_paged` (the paged engine).

- `protocol.hpp`: `Protocol` reads the server's commands on a thread of its own and hands them to the engine
  between two steps. A second thread writes the `status` line every 500 ms, and answers the queries that the model
  thread cannot get to in time from what it published last. The engine says how far it is through `set_doing`,
  `set_reading` and `set_generating`, and asks `should_stop` whether a request was cancelled.
- `paged_engine.hpp`: the paged engine that `strata-qwen4`, `strata-ds41`, `strata-nemochonk` and `strata-glimmer` run
  ([MEMORY_MANAGER_PLAN.md](../../../../docs/MEMORY_MANAGER_PLAN.md#one-shared-paged-engine)). A family plugs in
  through `PagedModel` (`paged_model.hpp`), which also adds the family's facts to the `ready` line's `info`.
  `paged_start.cpp` does the start that comes before it. The pools open empty: the engine says `ready` and fills them
  while it serves, the GPUs' first.
- `gpu_fatal.hpp`: after a fatal GPU error the device cannot be used again, so the engine prints
  `error: fatal GPU error: <reason>` on standard error and exits at once with code 3. The app's server then unloads the
  model and shows why the engine stopped (`app/src/server/app.ts`).
- `chunk_pieces.hpp`: on an integrated GPU under Windows, a pool chunk that lands in shared memory as one piece is
  taken again in 16 MiB pieces, which fill more of the dedicated memory.
- `decode_selection.hpp`, `token_budget.hpp`, `conversation_residency.hpp`: which conversations decode in a step and
  which stay in VRAM. `concurrent` limits the conversations that decode together, not those admitted or kept in VRAM.
  `tokens-max` caps the tokens of all GPU-resident conversations, each counted once however its pages are laid out.
  `max-context-live` may not exceed it or the loaded capacity, and `vram-conversations` may not fall below
  `concurrent`; the engine refuses a settings change that breaks these.

## Which engine uses it

The paged engine ([ARCHITECTURE.md](../../../../docs/ARCHITECTURE.md#the-command-loop)) uses `protocol.hpp`,
`request.hpp` and `memory_report.hpp`. It queues and places requests itself, and its command
loop keeps answering between decode steps. A request may be preempted by one of higher priority; the app's client
then sends it again (`app/src/engine/engine.ts`).

The app refuses an engine that speaks an older protocol.
