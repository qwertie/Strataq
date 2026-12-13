---
name: engine-work
description: Read before changing, building, testing or measuring the engine in `engine/` (C++, CUDA, HIP) or its tools
---

# Working on the engine

The engine is the C++ programs in `engine/` (CUDA for NVIDIA cards, HIP for AMD cards). `engine/tools/` holds the C++
tools built with it. Where new code goes, and which old practices not to copy:
[ARCHITECTURE.md](../../../docs/ARCHITECTURE.md), "The C++ layers" and "Rules for new code".

## Before you change code

- The engine is being moved into layers step by step: [REFACTOR_PLAN.md](../../../docs/REFACTOR_PLAN.md). Carrying an
  upstream change over: [UPSTREAM_PORTING.md](../../../docs/UPSTREAM_PORTING.md). The memory manager's design and
  measurements: [MEMORY_MANAGER_PLAN.md](../../../docs/MEMORY_MANAGER_PLAN.md).
- Every engine setting, with its status and what it does, is listed in `engine/src/common/settings_list.cpp`. How
  settings are named and read: ARCHITECTURE.md, "Rules for new code". The paged engines' settings, monitor and
  measurements: [ENGINE_NOTES.md](../../../docs/ENGINE_NOTES.md).
- The Qwen3.8 prompt path's GDN contract, which its harness checks: [GDN_CONTRACT.md](../../../docs/GDN_CONTRACT.md).
- A change to the engine's protocol (`docs/contracts/`), settings or program names reaches the app too: read the
  [app-work](../app-work/SKILL.md) skill as well. When a server and its engine end, and how that is tested:
  [CLOSING.md](../../../docs/CLOSING.md).

## Check a change

- The CPU checks, in `engine/`:
  `cmake --preset cpu-check && cmake --build --preset cpu-check && ctest --preset cpu-check`.
- The source rules, lint-like checks of the engine's code (`gpu::` stand-ins, settings reader, settings list) and of
  `data/` (every file in it is named outside it): `node --test "tools/source-rules/*.test.ts"` in the checkout. ctest
  runs them too, and `npm run typecheck` in `app/` checks their types.
- Building by hand, AMD tuning tables and GPU tests: [DEVELOPING.md](../../../docs/DEVELOPING.md). On Windows with
  HIP, read its "GPU tests" before the first `ctest`: a missing `PATH` entry makes tests hang on error windows.
- Build every backend a file touches (CUDA, HIP) before asking for review.
- Whether a change moved the paged engines' answers: `npm run parity -- run <config> --out <dir> [--exact]` in `app/`
  ([engine/tests/model_parity/README.md](../../../engine/tests/model_parity/README.md)).

## Measure speed

- Engine speed A/B: `npm run ab -- <config> A:exe=... B:exe=...` in `app/`. It also measures prompt speed at several
  sizes and compares the arms' answers in the same starts. Use it rather than a script of your own.
- The standard benchmark, whose results `benchmarks.html` shows: `Run-benchmark.cmd <config> --standard` (or
  `./Run-benchmark.sh`) in the checkout. It starts the engine, so run it while nothing else uses the GPU.
- How to measure honestly and how to report what you checked: DEVELOPING.md, "Measuring" and "Reporting what you did".
