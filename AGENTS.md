# AGENTS.md

Strataq is a fork of [Strata](https://github.com/Niko1221/Strata); [README.md](README.md) is the user guide: what the
fork adds, the models and their sizes, building from source and using the server. Strataq supports NVIDIA (CUDA) and
AMD (HIP) GPUs on x86-64 Windows and Linux. The model families are Qwen3.8-Flash-Next, Qwen4-35B-A3B and DeepSeek
V4.1-Flash, which run on the paged engines `strata-qwen4` (both Qwen models) and `strata-ds41`, and Qwen3.6-35B-A3B,
which runs on `strata-q36`.

For recommendations and agent-assisted setup, prefer **ISTA-DASLab → Unsloth → Gyro → others**, using only a
compatible pack that fits the selected model and hardware. ISTA-DASLab is the default recommendation; Gyro is a
memory-saving fallback and is currently slower. Honor an explicit user choice. This is recommendation policy;
existing executable defaults may differ, so inspect the plan and choose the family explicitly.

Strataq has two parts, which meet only at run time:

- **The engine** (`engine/`): the C++/CUDA/HIP engine programs. `engine/tools/` holds C++ tools built with it (the
  picture reader `strata-vision`, AMD tuning tables and tools, the trellis encoder).
- **The app** (`app/`, TypeScript and a little Rust; no Python): the server with an OpenAI- and Anthropic-compatible
  API, the page (React), and the desktop window (`app/desktop`, Tauri), which shows the same page. The server starts an
  engine program and talks to it over its standard input and output (`docs/contracts/`).

Other top-level folders: `ci/` (CI helpers, the release script and installer/engine packaging), `data/` (data files
that model configurations pass to the engine, such as expert profiles), `docs/` and `tools/`. Strata's Python programs (setup, downloads, the `strata` command, release packaging) were removed;
take anything you need from them out of the history (the last commit that has them is the parent of the one that deleted
`terminal/`).

## Running Strataq for a user

The user needs an engine program for their card and the model's GGUF files. The Models tab downloads the models in
`data/downloadable-models.json` (pinned Hugging Face files, with their picture reader and drafter as add-ons) and
the prebuilt engines of Strataq's GitHub releases (`ci/README.md`, `ci/installer-packaging/README.md`). It finds engines among the
downloaded ones and, when started from a checkout (`--checkout`), among the checkout's builds, and offers to build a
missing one
with `Build-engine.cmd` or `Build-engine.sh` ([docs/DEVELOPING.md](docs/DEVELOPING.md#building-by-hand)).

1. Start it: `Run-on-Windows.cmd` (Windows) or `./Run-on-Linux.sh` (Linux) in the checkout for the desktop window
   (it builds it with Rust's `cargo`), `Run-WebUI-on-Windows.cmd` or `./Run-WebUI-on-Linux.sh` for the page in a
   browser, or `npm start` in `app/`. The first start needs `npm ci` and `npm run build` in `app/`, which the
   launchers do.
2. A model configuration (`<name>.json` in the checkout's `user-data` folder, or `--user-data DIR`) names the model's
   GGUF file or folder (`model`) and the engine's arguments. The Models tab sets the model family (`arch`) from the
   file; without an `exe`, the newest build of the family's engine runs (`app/src/base/model-configs.ts`,
   `app/src/base/engines.ts`). Create one there, or write the file. On the first load the server makes the engine's pack
   in `strataq-packs/` beside the model (`app/src/packs/`); the pack is internal and never named in the model
   configuration.
3. Load it on the Models tab, or start the server with `node app/src/server/main.ts --checkout . --load <name>` in
   the checkout (`--checkout` names the checkout that holds the engine builds and `user-data` folder).

Check the result before you report success: `/health` and `/v1/models` at the printed address, then one real
request. Keep the server on `127.0.0.1` unless the user asks for more; beyond it, start it with `--api-key`.

Facts you must not invent:

- A value that no doc, plan or command output states is unknown: not zero and not unsupported. Never invent
  measurements, test results or download links.
- Do not carry one model family's quantization names, sizes or speeds over to another (Qwen3.8's to DeepSeek, say).
  RAM, graphics memory, unified memory (count it once), download size and disk space are different quantities.
- The server's default address is `http://127.0.0.1:8080`. OpenAI clients use `/v1` (`/v1/chat/completions`);
  Anthropic clients use the root and add `/v1/messages` themselves. Codex uses `/v1/responses` (OpenAI Responses,
  stateless: the client sends the whole conversation).

## Working on the code

- This fork is being reorganized into layers so that code is shared instead of copied. Read
  [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) before adding code: it says where new code goes and which old
  practices not to copy. The steps are in [docs/REFACTOR_PLAN.md](docs/REFACTOR_PLAN.md); how to carry an upstream
  change over is in [docs/UPSTREAM_PORTING.md](docs/UPSTREAM_PORTING.md). The memory manager's design and
  measurements: [docs/MEMORY_MANAGER_PLAN.md](docs/MEMORY_MANAGER_PLAN.md).
- The paged engines' settings, monitor and measurements: [docs/ENGINE_NOTES.md](docs/ENGINE_NOTES.md). Every engine
  setting, with its status and what it does, is listed in `engine/src/common/settings_list.cpp`; how settings are
  named and read: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#rules-for-new-code).
- Tests: in `app/`, `npm test` (vitest; the tokenizer, template and engine tests use a model pack and the engine's
  `request_protocol_driver` where they find them, and are skipped otherwise), `npm run typecheck`. The engine's CPU
  checks: `cmake --preset cpu-check && cmake --build --preset cpu-check && ctest --preset cpu-check` in `engine/`.
  The source rules, lint-like checks of the engine's code (`gpu::` stand-ins, settings reader, settings list) and of
  `data/` (every file in it is named outside it), which ctest also runs: `node --test "tools/source-rules/*.test.ts"`
  in the checkout (`npm run typecheck` checks their types).
  Engine speed A/B: `npm run ab -- <config> A:exe=... B:exe=...` in `app/`; it also measures prompt speed at
  several sizes and compares the arms' answers in the same starts. Use it rather than a script of your own. Whether
  a change moved the paged engines' answers: `npm run parity -- run <config> --out <dir> [--exact]` in `app/`
  ([engine/tests/model_parity/README.md](engine/tests/model_parity/README.md)).
  The standard benchmark, whose results `benchmarks.html` shows: `Run-benchmark.cmd <config> --standard` (or
  `./Run-benchmark.sh`) in the checkout. It starts the engine, so run it while nothing else uses the GPU.
  On Windows with HIP, put the SDK's `bin` folder (pip SDK: `_rocm_sdk_devel\bin`) on `PATH` before `ctest`.
  Without its `rocblas.dll` and `libhipblaslt.dll`, each test that needs them opens a "System Error" window and waits
  for its timeout.
- Building by hand, AMD tuning tables, GPU tests, how to measure speed and how to report what you checked:
  [docs/DEVELOPING.md](docs/DEVELOPING.md). The Qwen3.8 prompt path's GDN contract, which its harness checks:
  [docs/GDN_CONTRACT.md](docs/GDN_CONTRACT.md). When a server and its engine end, and how that is tested:
  [docs/CLOSING.md](docs/CLOSING.md).
- Keep the docs' style: plain words, short sentences, written for non-technical users first. Give measured numbers
  with what they were measured on. Make no claim without a measurement.

## The Programming Process (TPP)

Follow the skill `the-programming-process`
([SKILL.md](.agents/skills/the-programming-process/SKILL.md)) on every task that writes code, unless asked to
"bypass" it or to "prototype". It covers planning, tests, the second
pass (a subagent reviews the code; `SKILL.second-pass.md` tells it how) and commit messages. If your tool does not list
it, find it with a Grep for `^description:` in `.agents/skills`.

## Explaining things

Assume the user is not familiar with the area of the code you are working in. Define a term or feature before using it,
give one example rather than a formula, and keep sentences short. Put the plain answer first; add detail only if it
helps.

## Directives

### Prime directives

- Concise, elegant, reuseable and reused code are crucial to maximize agents' productivity. Concise does NOT mean minimizing newlines. Instead, follow the generalized DRY principle: factor code to avoid repeating patterns of any kind. When adding features, actively seek out similar functionality to find opportunities for code re-use. Make the code concise via in-function refactoring during the Second Pass. Do not without approval add large ancillary code blocks to handle special cases.
- Care about Separation of Concerns and Information Hiding
- To give reviewers a simpler diff, avoid unnecessary changes during tasks (but you can ignore added/removed BOMs)
- In TypeScript, NEVER USE `as any`. DO NOT USE `: any`. AVOID `as unknown as`.

### Style directives

- Put high-level code first and callers before callees (helper functions at bottom).
  - Put nested functions at the bottom of the outer function or of the block it is called from.
- Renaming something? If the file has that name, rename it too.
- Wrap code and comments before column 120
- Naming:
  - Use verb phrases for names of new functions: find_foo(), not foo_lookup()
  - Affixes: x_if_y() = do X in case of Y, try_x() = "do X if possible" or "does not throw on failure", maybe_x() = do X if a condition to complex to describe in an _if_y suffix holds; x_core() = x_core is the "core" of x() which does ancillary tasks like checking permissions
  - Use is_/are_/get_ prefix on getter functions, but React Components and fast property-like queries can use a noun: `double minimum_at(time_index)`
  - Indicate whether transforms are in-place or not (`reverse()` vs `get_reversed()`)
  - Very long names are OK on rarely-used symbols; very oft-used words/symbols can be abbreviated
- Avoid one-liner loops/flow: spread `if (x) continue` and `for (let x of list) write(x)` over two lines

### Other

- Use subagents more often when your task is large and context exceeds 100K tokens
- When debugging via console logs, prefix logs with `???` to mark them temporary in case they are accidentally committed
- Unless you're on a dedicated temporary worktree, other agents may be working in the same tree so prefer not to stash and never switch branches when the user didn't explicitly ask for it
- By default, create a commit after completing a feature or bug fix, and offer to push it.
- When you start another agent on a task, give it the exact git commit to start from (`main @ <SHA>`), and have it
  check `git merge-base` before it builds.

## Contributing a change

- Lead a pull request with the problem and the result, then the approach, then the validation (passed, failed and
  not run, kept apart) and the limits. One problem per pull request.
- Build every backend a file touches (CUDA, HIP) before asking for review.
- Change a default only where you measured it faster, and show the numbers with what they were measured on.
- Never submit measurements, logs or reproduction steps you did not produce. Mark a finding from reading code as
  unconfirmed static analysis.
- Check an agent's claims (yours included) against the source, real command output or a primary reference before you
  submit them. An agent's confidence, or another model's approval, is not validation.
- Keep unrelated formatting, cleanup and speculative abstractions out of the change. Read the whole diff before you
  submit it, and remove debugging output, secrets, private paths and stray files.
- A bug report gives the smallest command that shows the problem, what was expected and what happened, the commit, OS,
  GPU and its memory, the model and settings, the exact error with the log (credentials removed), and whether you
  reproduced it yourself.
- More rules for validation and measurements: [docs/DEVELOPING.md](docs/DEVELOPING.md#reporting-what-you-did).
