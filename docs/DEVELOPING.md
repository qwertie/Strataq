# Building, testing and measuring

How to build the engines by hand, check a change, measure it and report what you did. It is written for agents and
contributors; the README covers building for everyday use. The Python test commands and the CUDA compile check that
every change runs are in [REFACTOR_PLAN.md](REFACTOR_PLAN.md#checks-for-every-step).

## Building by hand

`./setup.sh --build` and `START-HERE.bat --build` compile the engine of the chosen model (`strata-q38` and `strata-q36`
for Qwen, `strata-ds41` for DeepSeek) the way a release does. On Windows with an AMD card, ROCm comes from AMD's
TheRock wheels (about 10 GB, installed into the checkout's `.venv`), or from a TheRock folder you already have: set
`ROCM_PATH` to it (`rocm-sdk path --root`). The release packages are built as [RELEASING.md](RELEASING.md) says.

With CMake on Linux, for AMD (HIP):

```sh
cmake -S . -B build-hip -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
  -DSTRATA_BUILD_DSV41=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100
cmake --build build-hip --target strata-q38 strata-ds41 strata-q36 -j 8
```

- `CMAKE_HIP_ARCHITECTURES` is one architecture or a list (`"gfx1100;gfx1201"`). At start the engine and
  `strata-device` compare each card with the list the program was built for, and stop with the card's name when it is
  not on it.
- Without `-DSTRATA_BUILD_DSV41=ON` there is no `strata-ds41` target. Copy it too when you copy a build folder's
  options to a new one.
- Use the HIP compiler and libraries of one ROCm installation. If CMake cannot find the compiler, add
  `-DCMAKE_HIP_COMPILER=/path/to/rocm/llvm/bin/clang++`.
- Do not turn on both GPU backends in one build.
- ggml comes from `third_party/strata-ggml`; `-DSTRATA_GGML_DIR=<llama.cpp checkout>` takes it from elsewhere.

### A hand-built AMD engine has no tuning table

The packaged engines carry `tuning/<arch>-hipblaslt-<version>.txt` beside the program. A build made with plain CMake
and started with `strata_server/server.py` has none, and the prompt's matrix products fall back to plain hipBLAS. On
Strix Halo (gfx1151) that read prompts 20-25% slower in one upstream report (1,043 against 826 tokens/s at 8K tokens,
hipBLASLt 1.4.1, one run per arm, not a paired comparison). Point `STRATA_HIPBLASLT_TUNING` at the matching file in
`tools/hip/`, or copy it into a `tuning/` folder next to the program. The start log then says
`prefill gemm: hipBLASLt tuning enabled (N rows, <arch>, version V)`; without that line no table was taken.

A hipBLASLt table holds solution ids that are valid for one GPU architecture and one hipBLASLt version, so make it on
the card, with the ROCm the engine runs with (a few minutes):

```sh
cmake --build build-hip --target tune_hipblaslt
CASES=$(awk 'NR>2 {printf " --case %s,%s,%s,%s,%s", $1, $5, $2, $3, $4}' tools/hip/gfx1100-hipblaslt-100200.txt)
./build-hip/tune_hipblaslt $CASES --tuning-out table.txt
```

The file's second line names the architecture and the version; save it as `tools/hip/<arch>-hipblaslt-<version>.txt`.
Compare the prompt speed with and without it before you keep it. `STRATA_HIPBLASLT_VERBOSE=1` reports fallbacks (look
for `fallbacks=0`). The test `hip_prefill_hipblaslt_gemm` checks 2 rows only: it does not prove that every solution id
is valid. Time a heavy case first: the first case of a fresh `tune_hipblaslt` process times its baseline while the
clocks are still ramping up.

On RDNA2 (gfx103x) the prompt runs through rocBLAS instead. `tune_rocblas --tuning-out table.txt` makes its table for
one rocBLAS build (about 5 minutes); save it as `tools/hip/<arch>-rocblas-<version>.txt` or name it with
`STRATA_ROCBLAS_TUNING`. `STRATA_ROCBLAS_VERBOSE=1` prints what was picked.

### More about AMD cards

Most of Strataq's AMD guidance comes from upstream Strata. Upstream's
[AMD_HIP.md](https://github.com/Niko1221/Strata/blob/bbbf28a901b1ec9a18f0e68bcc006655d412a0d2/docs/AMD_HIP.md)
(as of 25 November 2026) says much more about cards, drivers, settings and known problems. It describes upstream's
engines, so parts of it may not match Strataq.

Two things to know on Windows:

- With an integrated Radeon in the PC, a discrete card is HIP device 1, not 0. `--gpu N` and the run config's `"gpu"`
  use HIP's numbers; `strata-device --list-devices` prints them.
- `hipMemGetInfo` does not subtract what the desktop and other programs hold on the card. The engine lowers its free
  figure by what Windows' video memory budget for the process holds back, and logs the budget once
  (`strata: Windows budgets ... MiB for this process`). `STRATA_WDDM_BUDGET=0` turns that off.

## GPU tests

```sh
cmake --build build-hip -j 8
ctest --test-dir build-hip --output-on-failure --timeout 60 -E '^(ple_parity|platform_memory_test)$'
```

`ple_parity` needs a model fixture from outside the checkout; `platform_memory_test` needs a higher memlock limit than
a shell has by default. `-R <names>` runs only the tests a change touches. On Windows, put the HIP SDK's `bin` folder
on `PATH` first (AGENTS.md), and run an engine or a GPU test from a folder that holds the engine's DLLs:
[REFACTOR_PLAN.md](REFACTOR_PLAN.md#running-engines-and-gpu-tests-on-this-pc) says why.

## Measuring

Every speed claim needs a measurement, with what it was measured on. These rules keep a measurement honest:

- Compare two builds or settings on the same machine, the same day, with the same workload, and list every setting
  that differs. Alternate the two arms over several engine starts and compare medians: one fast run is not a result.
- Keep prompt speed, decode speed, time to first token and total time apart. Take speeds from the engine's own
  timings (`prompt_per_second`, `predicted_per_second`). Dividing generated tokens by the request's total time also
  counts the prompt.
- Say whether a prompt was read fresh or partly reused from the conversation cache, with both token counts. A reused
  prefix and warm experts are different conditions, and no reuse is still not a cold file cache.
- The first request after a model loads is not a measurement. Warm up once and leave that run out.
- Compare the tokens too. The output text and how many drafts are accepted change the speed even when the prompt is
  the same; say which identity check you ran.
- A micro-benchmark win is not enough on its own: confirm it with paired engine starts.
- Other programs on the GPU or the CPU change the numbers. Close them, or say what ran.
- Keep every run, failures and slow ones included, and report the number of runs, the median and the range.

| Tool | What it does |
| --- | --- |
| `strata bench run --profile NAME` (or `--url ADDRESS`) | The standard benchmark (draft protocol `strata-qwen38-thinking-v1-draft.1`, Qwen3.8 only): the fixed prompts in `bench/prompts/standard-v1`, thinking on with the model card's sampling, a short, a 4K and a 16K prompt three times each and 12 sanity checks; about 2 to 4 minutes after the model has loaded on a fast card. It refuses a changed prompt file and marks a run `nonconforming` when, for example, the engine had already answered requests. Writes `results.json` with the hardware, the versions and every request. The rules it follows and the result format: [BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md). |
| `BENCH.bat`, `./bench.sh`, `tools/strata_bench.py` | A quick speed check of the settings you have (3 to 10 minutes): short chats, 4K and 16K prompts and an agent session, three runs each. `--compare OLD_FOLDER` puts an earlier run beside it. It is not the standard benchmark; do not label it as one. |
| `tools/ab_engine.py` | Two engine builds or environments on one run config, alternating the arms over rounds. |
| `tools/measure_rows.py` | strata-q38's decode speed by conversations at once and rows per step ([ENGINE_NOTES.md](ENGINE_NOTES.md#rows-per-step-lookahead-and-conversations-at-once-strata-q38)). |

### Switches that were measured and left off

Read this table before you try one of these opt-in switches again. Upstream Strata measured them, mostly on engine
0.1.41 and later, and left them off. The numbers are upstream's, most of them from its old Qwen engine on NVIDIA cards,
not from Strataq's paged engines (`strata-q38`, `strata-ds41`, `strata-q36`), so a result may not hold here. The code
still reads every switch in the table. Numbers such as #906 are [upstream's issues and pull
requests](https://github.com/Niko1221/Strata/issues).

| Switch | Measured on | Result |
| --- | --- | --- |
| `STRATA_GDN_CHUNKED=1` | RTX 3060 (28 SMs), RTX 5070 (48 SMs) | Recurrence 0.73x and 0.87x of the default at 2K-32K; prompt time RTX 5070 2K 1.01x, 8K 1.00x; RTX 3060 no pair faster. HIP Radeon 8060S (gfx1151): recurrence 1.6x faster, 4K-128K prompt 1.4-2.1% |
| `STRATA_FS_SLOTS=N` | 4 slots, 6 pairs | Decode B/A: RTX 3060 0.95 (0/6) misses only, 0.91 (0/6) with look-ahead; Tesla P100 0.97 (2/6) and 1.00 (4/6); 16 slots on the P100 0.96 (0/6); RTX 5070 0.98 (1/6); 2x RTX 3090 the same |
| `STRATA_STAGE_PIN=1` | 6 pairs | Tesla P100 with RAM capped at 24 GB: 13.9 -> 15.0 tok/s (+8%, 6/6); RTX 5070 `--mmap-experts` +1.2% (5/6); RTX 3060 -0.1% (5/6) |
| `STRATA_MMQ_DIRECT=1` | 4x RTX 3090, UD-IQ4_XS, split `12,24,36`, `--trim-stage-weights`, `--batch 16`, medians of 8 | "Read in" time of a 170-token prompt 331 -> 251 ms (-24%) and 369 -> 290 ms (-21%); a 1,217-token prompt 773 -> 634 ms (-18%) and 838 -> 675 ms (-19%). One RTX 3090 with most experts streamed from RAM: within 1.5%. Greedy tokens identical to a build without it |
| `--prefill-head-alias` | 8 GB RTX PRO 2000 Laptop, Windows, IQ3_XXS, 590 MiB reserve, 29,854-token prompt | Prefill 292.5 -> 667.1 tok/s (2,048-token chunks instead of 512); reads of up to 512 fresh tokens cost 0.6-0.75 s more; 0 MiB free while decoding |
| `STRATA_EMB_REUSE_ACCOUNT=1` | RTX 3060, IQ3_XXS | Chunk 6400 -> 6656 tokens, 1652 -> 1670 borrowed slots, prompt about +3.9% |
| `STRATA_SPEC_COUPLED` / `STRATA_SPEC_GUMBEL` | Ryzen AI Max+ 395 (Radeon 8060S, Linux, ROCm 7.14.1), UD-Q4_K_XL, `--spec 4 --mtp`, temperature 1.0, 12-13 requests per arm | Drafts accepted 52.8% -> 59.9%, output 41.1 -> 44.9 tok/s (+9%). RTX 3060 IQ3_XXS, 12 interleaved pairs: 62.1% -> 66.9% -> 68.0% accepted, decode 43.3 vs 42.8 tok/s, inside the run-to-run spread |
| `STRATA_SPEC_COUPLED` / `STRATA_SPEC_PROB` (0.1.40.2) | RTX 3060 IQ3_XXS, 200-token answers, 10 pairs | Median tok/s at temperature 0.3 / 0.7 / 1.0: default 42.4 / 43.2 / 43.3, coupled 40.6 / 42.4 / 43.3, rejection sampling 41.0 / 42.6 / 42.6 |
| `STRATA_STAGER_SLEEP=1` | Ryzen 9 7940HS laptop, RTX 4070, IQ3_S, 64K (issue #1101) | Prompts of 5,914 and 22,305 tokens read 5-6% slower; whole-machine CPU use 77-90% -> 21-25%. An RTX 5070 read an 8K Q2_0 prompt 1.2% faster with spinning |
| Stager threads for a GGUF read in place | Big-RAM box, 124K-token Q8 prompt | 57 -> 350-410 tok/s with the 4-thread RAM profile instead of the 32-thread SSD profile (#1353) |
| `STRATA_VRAM_FREE=device` (Windows, NVIDIA, #1911) | RTX 5090 (WDDM), Core i7-13700K, 64 GB, 128K context, image encoder loaded, `--expert-cache auto` | The switch reads the free VRAM of the whole card through NVML: with 6 GiB held by another process CUDA still read 30,994 MiB free where NVML read 24,348. Default starts ended with 336 to 602 MiB free (0.1.42, three starts) and 93 MiB to 10 GiB (0.1.40.3 and 0.1.41, six starts); with the switch and `--vram-reserve-mib 1500` 973 to 1,392 MiB free over seven starts and 1,107 to 1,288 over three on 0.1.42. A run that filled the card to 0 MiB free decoded 80-115 tok/s where the same text ran at 205-230 with 900 MiB or more free. The cache can only get smaller. Not measured: AMD cards and Linux (the switch is compiled for Windows CUDA builds only). |

Since then the engine turns `STRATA_GDN_CHUNKED` on by itself on RDNA4 (gfx12) cards for prompt chunks of 30,000
tokens or more; `STRATA_GDN_CHUNKED=0` turns it off.

## Reporting what you did

- Keep passed, failed and not run apart, each with the exact command, the revision and the machine. A command you
  suggest running is not evidence that it passed, and a CI run on another revision does not validate yours.
- A build, a mock or a static check does not show that code is correct on a GPU. Report a run on a card apart from
  the compile, and say which backends you built and which you could not.
- Label a finding from reading code as unconfirmed static analysis.
- Say what you did not test: other cards, the other backend, several GPUs, long contexts.
- With a measurement, give the GPU and its memory, the CPU, the RAM, the OS, the driver and CUDA or ROCm version, the
  commit, the model file, the run config's settings that matter (context, memory sizes, drafting, rows), the workload,
  the number of runs and what else ran on the machine. Write "not measured" for what you do not know; never guess.
