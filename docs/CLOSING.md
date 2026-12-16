# Closing: what ends the engine, and when

The server stops its engine when it unloads a model or shuts down cleanly. A server that crashes or is killed
closes the engine's input pipe, but that alone does not cancel busy work. Immediate engine shutdown after a server
crash is not guaranteed.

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
clean path does not run then; the engine's input closes, with the limits below.

## End of input

Read from the code, not confirmed by a server-kill test: both engine loops use `Input` with its default
`quit_ends_request=false` (`engine/src/common/serve/loop.cpp`). End of input does not raise the stop flag. While
busy, `Loop::next` keeps stepping; it sees end of input only after the busy work finishes.

- The paged engines (`strata-qwen4`, `strata-ds41`) may keep decoding or filling experts before the loop ends.
  `PagedEngine::serve` then saves conversations when `save-on-shutdown` is on.
- Qwen3.6's loop (`strata-q36`) takes no `QUIT` command; after its requests finish, end of input ends the loop.
- The picture reader (`strata-vision`) ends at `QUIT` or at the end of its input.

The engine's input thread uses `read()` on the descriptor, not `std::cin`, so an engine ending on an error cannot
hang in `exit()` on Linux while the input thread holds stdin's lock.

Ctrl+C in the server's console reaches only the server, which stops the engine on the clean path. The engine has
no signal handler, so a Ctrl+C that reached it would end it at once, without saving conversations. On Windows, the
engine (started with `windowsHide` and piped input and output) has a console of its own: a test child started that
way listed only itself on its console, while one started without `windowsHide` shared the server's. On Linux, the
engine is started `detached`, in a process group of its own, so the terminal's SIGINT does not reach it (read from
the code, not tested on Linux).

Strataq keeps no record of the processes it started, so it does not look for leftovers from an earlier run.

## Tests

`app/tests/lifecycle.test.ts` checks `Engine` with a fake child process: start failures, the startup log kept for an
early exit, `QUIT` to an engine too old for the request protocol, and refusing work after the engine has ended. No
test kills a real server and checks that its engine ended or that the GPU memory came back.
