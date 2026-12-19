---
name: engine-work
description: Read before changing, building, testing or measuring the engine in `engine/` (C++, CUDA, HIP) or its tools
---

# Working on the engine

The engine is the C++ programs in `engine/` (CUDA for NVIDIA cards, HIP for AMD cards). `engine/tools/` holds the C++
tools built with it. Where new code goes, and which old practices not to copy:
[ARCHITECTURE.md](../../../docs/ARCHITECTURE.md), "The C++ layers" and "Rules for new code".

## Before you change code

- Read the `README.md` of each `engine/src/` folder you change: what belongs there and what is still to be moved.
- The engine is being moved into layers step by step: [REFACTOR_PLAN.md](../../../docs/REFACTOR_PLAN.md). Carrying an
  upstream change over: [UPSTREAM_PORTING.md](../../../docs/UPSTREAM_PORTING.md). The memory manager's design and
  measurements: [MEMORY_MANAGER_PLAN.md](../../../docs/MEMORY_MANAGER_PLAN.md).
- Every engine setting, with its status and what it does, is listed in `engine/src/common/settings_list.cpp`
  (`Default`/`OptIn`/live) and `engine/src/common/settings_list_minor.inc` (`Rollback`/`Experimental`/`Debug`). How
  settings are named and read: ARCHITECTURE.md, "Rules for new code".
- The Qwen3.8 prompt path's GDN contract, which its harness checks: [GDN_CONTRACT.md](../../../docs/GDN_CONTRACT.md).
- A change to the engine's protocol (`docs/contracts/`), settings or program names reaches the app too: read the
  [app-work](../app-work/SKILL.md) skill as well. When a server and its engine end, and how that is tested:
  [CLOSING.md](../../../docs/CLOSING.md).

## Rules for engine code

- Arithmetic follows the model maker's reference implementation (DeepSeek's `inference/model.py`, say): its roundings,
  activation quantization, block sizes and scale types. Making the CPU path agree with the GPU path is right only when
  the GPU path matches the reference. Compare a numerics change with the reference first, and give its speed and
  memory cost.
- A fused kernel (normalize then quantize, SwiGLU then quantize, a residual folded into the next read) is built from
  shared templates or device functions that every engine can use, not a hand-merged copy of another kernel's body.
  Keep the order of operations and rounding in the helpers so that the fused results stay bit-identical.
- A GPU wait loop pauses with `strata_spin_pause()` (`engine/include/strata/common/kernels/dp4a.hpp`). A pause under
  `#if __CUDA_ARCH__ >= 700` is compiled out on HIP, where `__CUDA_ARCH__` is undefined, and the loop spins.

## Choosing a setting's default

Gather observations per setting: on which cards, with which models, it was faster and where it was slower. A card
nobody measured gets the default that the nearest measurements suggest: the same card family first, then the same
brand, then the other brand. A setting measured faster on AMD cards and never on NVIDIA cards is on for NVIDIA too,
because NVIDIA's numbers are unknown. Name the cards that nobody measured in your report.

## Check a change

- The CPU checks, in `engine/`:
  `cmake --preset cpu-check && cmake --build --preset cpu-check && ctest --preset cpu-check`.
- The source rules, lint-like checks of the engine's code (`gpu::` stand-ins, settings reader, settings list) and of
  `data/` (every file in it is named outside it): `npm run ts -- --test "../tools/source-rules/*.test.ts"` in `app/`.
  ctest runs them too, and `npm run typecheck` in `app/` checks their types.
- Building by hand, AMD tuning tables, Windows HIP DLL/`vcvars64.bat` gotchas, GPU tests, and the Docker CUDA compile
  command (`strata-cuda-dev`): all in [DEVELOPING.md](../../../docs/DEVELOPING.md). On Windows with HIP, read its
  "GPU tests" section before the first `ctest`: a missing `PATH` entry makes tests hang on error windows.
- Build every backend a file touches (CUDA, HIP) before asking for review.
- Whether a change moved the paged engines' answers: `npm run parity -- run <config> --out <dir> [--exact]` in `app/`
  ([engine/tests/model_parity/README.md](../../../engine/tests/model_parity/README.md)).

## Measure speed

- Before you try to make something faster, read what was already measured, so that you do not repeat a dropped idea:
  the notes of your model family and your card, listed in [ENGINE_NOTES.md](../../../docs/ENGINE_NOTES.md) (the
  card notes are in `docs/gpu/`), and DEVELOPING.md's "Switches that were measured and left off".
- Engine speed A/B: `npm run ab -- <config> A:exe=... B:exe=...` in `app/`. It also measures prompt speed at several
  sizes and compares the arms' answers in the same starts. Use it rather than a script of your own.
- The standard benchmark, whose results `benchmarks.html` shows: `Run-benchmark.cmd <config> --standard` (or
  `./Run-benchmark.sh`) in the checkout. It starts the engine, so run it while nothing else uses the GPU. It writes
  its results to `benchmarks/<YYYY-MM>/`; a run made by hand or by a script of its own goes in
  `benchmarks/bespoke/<date>-<name>/` ([its README](../../../benchmarks/bespoke/README.md)).
- How to measure honestly and how to report what you checked: DEVELOPING.md, "Measuring" and "Reporting what you did".
