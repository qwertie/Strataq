# Building, testing and measuring

How to build the engines by hand, check a change, measure it and report what you did. It is written for agents and
contributors; the README covers everyday use. The app's tests are in the
[app-work](../.agents/skills/app-work/SKILL.md) skill.

## Building by hand

`Build-engine.cmd` (Windows) and `Build-engine.sh` (Linux) in the checkout build an engine for the card they find
(`Build-engine.cmd strata-qwen4`; without a name, the engines `strata-qwen4`, `strata-ds41`,
`strata-nemochonk` and `strata-glimmer` plus the picture reader) into `engine/build/cuda-release` or
`engine/build/hip-release`. The Models page's **Build it** button runs them. For an AMD card they detect the chip
(`STRATAQ_HIP_ARCH=gfx1100` sets it) and take ROCm from `ROCM_PATH`, else on Windows from `HIP_PATH`, the checkout's
`.rocm-win` or the `rocm-sdk` command, and on Linux from `/opt/rocm`. They copy the tuning tables of
`engine/tools/hip/` into a `tuning` folder beside the engine (see below), and on Windows the HIP runtime's DLLs too.

The app runs the newest copy of the model's engine it finds, unless the model configuration names its own `exe`. With `--checkout`, it searches `build*` folders of the checkout and `engine/`, and folders of `engine/build/`,
including their `Release` and `bin` folders. It also searches downloaded packages in `<app-data>/engines/`, one folder
per package. The checkout's launchers and `npm start` pass `--checkout`; running the server directly requires that
option to use local builds. For a HIP build it adds the ROCm folder of the build's HIP compiler to the engine's `PATH`
(Windows) or `LD_LIBRARY_PATH` (Linux).

Build the engine of your model (`strata-qwen4` for Qwen, `strata-ds41` for DeepSeek, `strata-nemochonk` for
Mistral 5 Nano, `strata-glimmer` for Muse Glimmer) with CMake. On
Windows with an AMD card, use the HIP SDK or a TheRock ROCm folder: set `ROCM_PATH` to it (`rocm-sdk path --root`).
The engine's vendored ggml and the picture reader share the llama.cpp pin in `engine/third_party/llama.cpp.commit`.
The MMQ prompt kernels (`ggml-cuda`) are the exception: the vendored tree keeps them at an older commit
(`engine/third_party/strata-ggml/UPSTREAM.md` says why).

With CMake on Linux, for AMD (HIP):

```sh
cmake -S engine -B build-hip -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
  -DSTRATA_BUILD_DSV41=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100
cmake --build build-hip --target strata-qwen4 strata-ds41 strata-nemochonk strata-glimmer -j 8
```

- `CMAKE_HIP_ARCHITECTURES` is one architecture or a list (`"gfx1100;gfx1201"`). At start the engine and
  `strataq-util` compare each card with the list the program was built for, and stop with the card's name when it is
  not on it.
- Without `-DSTRATA_BUILD_DSV41=ON` there is no `strata-ds41` target. Copy it too when you copy a build folder's
  options to a new one.
- Use the HIP compiler and libraries of one ROCm installation. If CMake cannot find the compiler, add
  `-DCMAKE_HIP_COMPILER=/path/to/rocm/llvm/bin/clang++`.
- Do not turn on both GPU backends in one build.
- ggml comes from `engine/third_party/strata-ggml`; `-DSTRATA_GGML_DIR=<llama.cpp checkout>` takes it from elsewhere.
  A CUDA build then compiles that checkout's MMQ kernels too, which works only with llama.cpp `3cf03257`.

### Checking a CUDA build via Docker (on a non-NVIDIA PC)

To verify that a change still compiles for CUDA (both NVIDIA code families `sm_75`/`sm_120` and `sm_86`, plus
`strata-ds41`) without an NVIDIA card, use the local `strata-cuda-dev` Docker image
(`nvidia/cuda:13.0.0-devel-ubuntu24.04` + `build-essential`, `git`, `python3-venv`, `cmake`, `ninja`). It builds into
a named Docker volume so nothing is written to the checkout. From Git Bash (about 3 minutes after the first build):

```sh
MSYS_NO_PATHCONV=1 docker run --rm -v "$(pwd -W):/work/Strata" -v strata-cuda-build:/build strata-cuda-dev bash -c '
  cd /work/Strata && ( [ -f /build/build.ninja ] || cmake -G Ninja -S engine -B /build -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_DSV41=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON \
    -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_MMQ_KQUANTS=ON "-DCMAKE_CUDA_ARCHITECTURES=75-real;86-real;120-real;120-virtual" \
  ) && cmake --build /build -j 32 && cmake --build /build --target strata_kq'
```

If a change moves or renames CMake source paths and leaves stale Ninja state in the volume, clear it with
`docker volume rm strata-cuda-build` (or use a fresh volume name) and build again.

### The picture reader

Qwen and Mistral models read pictures through `strata-vision` (llama.cpp's mtmd library and the model's mmproj file), a
separate CMake project in `engine/tools/vision`. `Build-engine` builds it after the engines
(`Build-engine strata-vision` builds only it): it downloads llama.cpp's source at the shared pin into
`engine/third_party/llama.cpp` with curl and tar, builds the readers in revision-specific `engine/build/vision-*`
folders and copies them beside the engines.
By hand, the top of its `CMakeLists.txt` gives the commands (`-DLLAMA_DIR=` names the llama.cpp checkout).
With `-DSTRATA_VISION_HIP=ON` it is the AMD GPU reader, `strata-vision-hip`; with `-DSTRATA_VISION_CUDA=ON`,
`strata-vision` reads on an NVIDIA card; otherwise it reads on the CPU. The app looks for it beside the engine
program, then in the `build*` folders like an engine (their `bin` folders too). For an AMD card it starts `strata-vision-hip` and falls back to `strata-vision` on the CPU if that does not
start; elsewhere it starts `strata-vision --gpu`, then `strata-vision` on the CPU.

### A hand-built AMD engine has no tuning table

The packaged engines carry `tuning/<arch>-hipblaslt-<version>.txt` beside the program. A build made with plain CMake
has none, and the prompt's matrix products fall back to plain hipBLAS. On
Strix Halo (gfx1151) that read prompts 20-25% slower in one upstream report (1,043 against 826 tokens/s at 8K tokens,
hipBLASLt 1.4.1, one run per arm, not a paired comparison). Point `STRATA_HIPBLASLT_TUNING` at the matching file in
`engine/tools/hip/`, or copy it into a `tuning/` folder next to the program. The start log then says
`prefill gemm: hipBLASLt tuning enabled (N rows, <arch>, version V)`; without that line no table was taken.

A hipBLASLt table holds solution ids that are valid for one GPU architecture and one hipBLASLt version, so make it on
the card, with the ROCm the engine runs with (a few minutes):

```sh
cmake --build build-hip --target tune_hipblaslt
CASES=$(awk 'NR>2 {printf " --case %s,%s,%s,%s,%s", $1, $5, $2, $3, $4}' engine/tools/hip/gfx1100-hipblaslt-100200.txt)
./build-hip/tune_hipblaslt $CASES --tuning-out table.txt
```

The file's second line names the architecture and the version; save it as `engine/tools/hip/<arch>-hipblaslt-<version>.txt`.
Compare the prompt speed with and without it before you keep it. `STRATA_HIPBLASLT_VERBOSE=1` reports fallbacks (look
for `fallbacks=0`). The test `hip_prefill_hipblaslt_gemm` checks 2 rows only: it does not prove that every solution id
is valid. Time a heavy case first: the first case of a fresh `tune_hipblaslt` process times its baseline while the
clocks are still ramping up.

On RDNA2 (gfx103x) the prompt runs through rocBLAS instead. `tune_rocblas --tuning-out table.txt` makes its table for
one rocBLAS build (about 5 minutes); save it as `engine/tools/hip/<arch>-rocblas-<version>.txt` or name it with
`STRATA_ROCBLAS_TUNING`. `STRATA_ROCBLAS_VERBOSE=1` prints what was picked.

### More about AMD cards

Most of Strataq's AMD guidance comes from upstream Strata. Upstream's
[AMD_HIP.md](https://github.com/Niko1221/Strata/blob/bbbf28a901b1ec9a18f0e68bcc006655d412a0d2/docs/AMD_HIP.md)
(as of 25 November 2026) says much more about cards, drivers, settings and known problems. It describes upstream's
engines, so parts of it may not match Strataq.

Two things to know on Windows:

- With an integrated Radeon in the PC, a discrete card is HIP device 1, not 0. `--gpu N` and the run config's `"gpu"`
  use HIP's numbers; `strataq-util --list-devices` prints them.
- `hipMemGetInfo` does not subtract what the desktop and other programs hold on the card. The engine lowers its free
  figure by what Windows' video memory budget for the process holds back, and logs the budget once
  (`strata: Windows budgets ... MiB for this process`). `STRATA_WDDM_BUDGET=0` turns that off.

The settings below are named by their environment variables. Each is also an engine flag: `STRATA_HIP_WMMA=1` is
`--hip-wmma 1`, which a run config gives in its `"args"`. Only strata-qwen4 (Qwen-3.8-Flash-Next) reads them;
strata-ds41 ignores them.

#### Qwen-3.8-Flash-Next: Integrated Radeons

On a Radeon that shares the PC's memory, strata-qwen4 can read the prompt on the matrix cores with five switches:
`STRATA_HIP_WMMA`, `STRATA_PF_GEMM`, `STRATA_PA_FAST`, `STRATA_SELECT_WMMA` and `STRATA_HC_UPMIX` (Strix Halo on
Windows gets three more). The set is on by default on a Radeon 780M (gfx1103) on Linux and on Strix Halo (gfx1151) on
Windows, and opt-in on the 890M / 880M (gfx1150) and on Strix Halo on Linux. It is off when a discrete card is among
the visible GPUs. `STRATA_IGPU_PROMPT_SET=1` turns it on for these three, `=0` turns it off; `STRATA_IGPU_DEFAULTS=0`
turns it off whatever else is set, and each switch takes `=0`. The answers change in the last bits. Upstream measured
prompts 1.6x (1K tokens) and 2.0x (4K) faster on a Radeon 780M (Ryzen 7 255, Q2_0, six pairs), decode unchanged. The
start log names what it set.

#### Qwen-3.8-Flash-Next: 8-bit hyper-connection weights

`STRATA_HC_Q8` makes strata-qwen4 read the hyper-connection down and up projections as 8-bit (Q8_0) weights instead of
bf16: the file's own Q8_0 bytes, or a copy made when a bf16 pack loads. Unset or `auto`, it is on for Strix Halo
(gfx1151) and RDNA4 (gfx12) cards; `STRATA_GFX12_DEFAULTS=0` keeps it off on gfx12. On NVIDIA cards it is on for a file
that stores these weights as Q8_0. That was measured with Qwen4-35B-A3B on an RTX 3080 only
([sm_86.md](gpu/sm_86.md)), not on other cards or with Qwen3.8 files. `1` turns it on, any other value off. The answers
are not the same: a greedy answer can take another token at a near tie. Upstream measured decode about 9% faster on
Strix Halo, and on an RTX A4000 (IQ3_XXS, five texts of 1,000
tokens) the same top token as bf16 at 95.4% of positions, KL 0.025.

#### Qwen-3.8-Flash-Next: Community AMD changes

Three changes come from contributors whose cards nobody here has. They are on by default under
`STRATA_AMD_COMMUNITY_TUNING`; `0` or `n`/`N` turns them off (all switches use the single settings reader's `1`/`y`/`Y`
and `0`/`n`/`N` grammar). Each acts on one kind of card only:

- gfx1010 (RX 5700 / 5700 XT): a faster integer dot product. It is GPU code, so the variable cannot turn it off; a
  build with `-DSTRATA_AMD_COMMUNITY_TUNING=OFF` leaves it out.
- gfx1030 (RX 6800 / 6900): two rocBLAS tables in `engine/tools/hip/`, each for one exact rocBLAS build.
  strata-qwen4 loads one only with `STRATA_HIP_PROMPT_F16=1` and `STRATA_ROCBLAS_TUNING` pointing at it.
- gfx103x (RX 6000): strata-qwen4's simt2 block scorer for prompts past 28,672 tokens. A `STRATA_SELECT_SIMT` you set
  wins.

strata-qwen4 logs one line on these cards that says what is on. The speed numbers in upstream's guide are the
contributors' own; nobody has repeated them.

#### Qwen-3.8-Flash-Next: Linux "verify: timed out at layer N"

Upstream found that this can happen while Linux takes back host memory the GPU has pinned. Two users found a fix, one
machine each, for upstream's engine. Neither is a default, and neither was reported for Strataq's engines or Windows:

- Two R9700, ROCm 7.2: `"HSA_USERPTR_FOR_PAGED_MEM": "0"` in the run config's `"env"`.
- RX 6800, ROCm 7.2.4, 31 GiB RAM, `--mmap-experts`: `"GPU_PINNED_MIN_XFER_SIZE": "1048576"`.

## GPU tests

`Build-engine.cmd --tests` (or `./Build-engine.sh --tests`) builds the engines and the test programs into the
same folder as the engines (`engine/build/hip-release` or `cuda-release`). Then:

```sh
ctest --test-dir engine/build/hip-release --output-on-failure --timeout 60 -E '^platform_memory_test$'
```

`platform_memory_test` needs a higher memlock limit than a shell has by default. `-R <names>` runs only the tests a
change touches.

**Windows HIP gotchas (DLLs and `vcvars64.bat`):**
- Windows loads DLLs from the executable's folder and `System32` before `PATH`, and `System32` holds the AMD driver's
  `amdhip64_7.dll`, which lacks entry points the engines need. Running an engine or GPU test without the HIP runtime
  DLLs beside it exits with `0xC0000139` or hangs. `Build-engine.cmd` copies `amdhip64_*.dll`, `amd_comgr*.dll` and
  `rocm_kpack.dll` beside the engines (and with `--tests` builds tests into that same folder).
- Always put the HIP SDK's `bin` folder (for the checkout's pip SDK: `.rocm-win\Lib\site-packages\_rocm_sdk_devel\bin`)
  on `PATH` before running `ctest`: without `rocblas.dll` and `libhipblaslt.dll`, tests that need them open a modal
  "System Error" dialog and hang until timeout.
- When invoking `cmake --build` directly from a plain shell (outside `Build-engine.cmd`), load Visual Studio's
  `vcvars64.bat` first so standard C++ headers like `<cstddef>` are on `INCLUDE`.
- Common local model configs in `user-data/` for parity and A/B runs: `iq3_s.json` (Qwen3.8 IQ3_S),
  `deepseek-v4.1-flash-ist-das-2.00bpw.json` (DeepSeek V4.1), and `Qwen4-35B-A3B-UD-Q4_K_S.json` (Qwen4-35B-A3B).

### Checking every pack of a model without downloading it

A model's packs can be hundreds of GB each. `npm run hollow` in `app/` makes "hollow" copies of a model's downloads:
each file has its real name, size and header, and zeros instead of the weights, in a sparse file that takes only a few
MB of disk space. With `--exe`, it loads each pack in that engine, asks for 8 tokens, and prints PASS or FAIL per
pack. The answers are nonsense (the weights are zeros), but a pass shows that the pack builder and the engine take
every tensor type and layout in the pack. For example, in `app/`:

```sh
npm run hollow -- DeepSeek-V4.1-Flash-1214 --all --to C:/AI-models/hollow --exe <build>/strata-ds41.exe
```

The script's first comment lists its options.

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
| `npm run ab` in `app/` (`app/scripts/ab-engine.ts`) | Two engine builds or environments on one model configuration (or one alone), alternating the arms over rounds; decode and prompt speeds from the engine's own statistics. In each engine start it reads a long prompt of each size `--prompt-tokens 2048,14336` gives, and compares the arms' greedy answers by a hash and their beginning, so an output check needs no extra start. It prints each round's summary, then all rounds and rounds 2..N, and saves the numbers and whole answers to `ab-logs/`. Use it, or extend it, before you write a measuring script of your own. |
| `Run-benchmark.cmd` / `Run-benchmark.sh` in the checkout (`app/scripts/benchmark.ts`) | The standard benchmark of one or more model configurations: after the experts load and a warm-up, two or three trials of prompt reading (a prompt of about 14,336 tokens, more than one 8,192-token chunk; it stops at the end of a chunk after 30 s) and of generation (as many conversations as the engine runs at once, on the standard prompts). It adds the results to `benchmarks/<month>/benchmark-results-<model>.json`, which `benchmarks.html` shows, with each start's greedy answers to the standard prompts (their beginning and a hash), which show whether a change moved the model's output. It asks which model configurations and settings to use; `Run-benchmark p1.json --standard` does not ask. `--tests 1+0,2+6@temperature=0` (or `--tests-file`) runs other tests, which may change settings; `--unload-between` starts the engine anew for each test, which a setting that cannot change while the engine runs needs. `--trials 1` measures each test once instead of two or three times, which is faster but noisier, and `--cool-seconds N` waits N seconds before each trial, prompt reading's trials included, so that a GPU that throttles as it grows hot does not make the later tests look worse. It keeps the computer awake while it runs, so that a long battery is not cut short by the idle timer; `--no-stay-awake` leaves the timer alone. `--help` lists the options. |

### Switches that were measured and left off

Read this table before you try one of these opt-in switches again. Upstream Strata measured them, mostly on engine
0.1.41 and later, and left them off. The numbers are upstream's, most of them from its old Qwen engine on NVIDIA cards,
not from Strataq's paged engines (`strata-qwen4`, `strata-ds41`), so a result may not hold here. Several of the
unproductive switches (`STRATA_FS_SLOTS`, `STRATA_STAGE_PIN`, `--prefill-head-alias`, `STRATA_EMB_REUSE_ACCOUNT`,
`STRATA_STAGER_SLEEP`) have since been removed; check `engine/src/common/settings_list.cpp` (and
`settings_list_minor.inc`) for live switches. Numbers such as
#906 are [upstream's issues and pull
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
