# Closing: what ends the engine, and when

The server stops its engine when it unloads a model or shuts down cleanly. A server that crashes or is killed
closes the engine's input pipe, and the engine then ends as it does after `QUIT`, even in the middle of an answer.

## The clean path

The server stops on Ctrl+C or SIGTERM (`app/src/server/main.ts`), and unloads a model when another is loaded. Either
way `AppServer.close()` or `unload()` (`app/src/server/app.ts`) stops what the model started:

- **The engine** (`Engine.stop()`, `app/src/engine/engine.ts`): writes `STOP` (running answers end at their next step)
  and `QUIT`, closes the engine's input, and kills it if it has not ended after 20 s, or 140 s when it saves
  conversations on shutdown (`save-on-shutdown`).
- **The picture reader** (`app/src/engine/picture-reader.ts`): `QUIT`, then killed after 10 s.
- **MCP servers** (`app/src/mcp/transports.ts`): their input is closed; after 2 s their process tree gets SIGTERM,
  after 4 s SIGKILL.

The desktop window (`app/desktop/src/main.rs`) kills the server it started when the window closes. The server's
clean path does not run then; the engine's input closes, as below.

## End of input

The end of the engine's input means the server has stopped, or is gone and reads no more answers. Both engine
loops use `Input` (`engine/src/common/serve/loop.cpp`), which then raises the stop flag for every request, so a
prompt read stops at its next chunk. After taking any queued command lines, `Loop::next` ends the loop without
waiting for running answers to finish (`app/tests/engine.test.ts` checks this with the protocol driver).
Closing input also cancels work when commands come from a file or pipe; keep input open to receive the answers.

- The paged engines (`strata-qwen4`, `strata-ds41`) then save conversations when `save-on-shutdown` is on
  (`PagedEngine::serve`), as after `QUIT`.
- Qwen3.6's loop (`strata-q36`) takes no `QUIT` command; end of input ends it.
- The picture reader (`strata-vision`) ends at `QUIT` or at the end of its input.

On Linux, a program that writes to a pipe no one reads gets SIGPIPE, which ends it at once. The engine writes a
`STATS` line every second, so after a server crash it would end before it could save. `Input` ignores SIGPIPE, so
such a write fails instead (read from the code, not tested on Linux). Windows has no SIGPIPE; the write fails.

The engine's input thread uses `read()` on the descriptor, not `std::cin`, so an engine ending on an error cannot
hang in `exit()` on Linux while the input thread holds stdin's lock.

Ctrl+C in the server's console reaches only the server, which stops the engine on the clean path. The engine does
not handle SIGINT, so a Ctrl+C that reached it would end it at once, without saving conversations. On Windows, the
engine (started with `windowsHide` and piped input and output) has a console of its own: a test child started that
way listed only itself on its console, while one started without `windowsHide` shared the server's. On Linux, the
engine is started `detached`, in a process group of its own, so the terminal's SIGINT does not reach it (read from
the code, not tested on Linux).

Strataq keeps no record of the processes it started, so it does not look for leftovers from an earlier run.

## Tests

`app/tests/lifecycle.test.ts` checks `Engine` with a fake child process: start failures, the startup log kept for an
early exit, `QUIT` to an engine too old for the request protocol, and refusing work after the engine has ended. No
test kills a real server and checks that its engine ended or that the GPU memory came back.
