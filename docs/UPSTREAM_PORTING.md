# Carrying upstream changes over to this fork

> Parts of this page describe the Python programs (`terminal/`), which Strataq has replaced with the TypeScript app
> in `app/`. The engine parts still apply.

This fork is reorganized ([REFACTOR_PLAN.md](REFACTOR_PLAN.md), [ARCHITECTURE.md](ARCHITECTURE.md)), so a change
accepted upstream ([Niko1221/Strata](https://github.com/Niko1221/Strata)) often touches files that have moved,
been merged with a copy, or been split here. This page says where each upstream path lives now, and how to carry
a change over.

## Where we are

- The checkout has no `upstream` remote. Add it when you start a batch:
  `git remote add upstream https://github.com/Niko1221/Strata.git`.
- **Last upstream commit carried over: `504b1433`** (2026-11-09, "test: the old-launcher test reads the Terminal
  version from strata_cli …", version 0.2.13.1). Update this line whenever you finish a batch.

## Steps

1. `git fetch upstream`, then list what is new: `git log --oneline --reverse 4b9e05a2..upstream/main` (use the
   commit from the line above). Work through it one upstream pull request at a time.
2. Decide: **carry over**, **skip** (with a reason), or **already done** (the fork has its own version). Record the
   decision in the [log](#log).
3. Try git first: `git cherry-pick -x <commit>` (or `-m 1` for a merge commit). Git follows a file that was moved
   whole, because its content is unchanged. It cannot follow a file that was split, merged with a copy or moved
   into a renamed module; those hunks conflict or land in a deleted file.
4. For each hunk git could not place, look up its old path in the [path map](#path-map) and apply it by hand
   where the code is now. The [special cases](#special-cases) cover changes that touch copies.
5. Run the checks in [REFACTOR_PLAN.md](REFACTOR_PLAN.md#checks-for-every-step) that the change touches.
6. Commit with the upstream reference in the message (`-x` adds it), and update the log and the "last commit"
   line above.

## Special cases

- **Changes with no destination.** This fork deleted the Mac engine (`metal/`), the Intel Arc engine (`sycl/`), the
  original Qwen3.8 engine (the `main()` of `src/program/generate.cpp`, `strata`), the old DeepSeek engine (the
  `serve` of `src/models/deepseekv41/ds4_main.cpp`, `strata-dsv41`) and Qwen3.8's control vectors (`cvec`,
  `load_control_vectors`, `--control-vector*`, `--cvec-*`, `STRATA_CVEC_FUSE`, `data/experimental-speed-projection`).
  Skip hunks for those, and for setup's and the Terminal's Mac, Intel and `--engine` paths. Record the skip in the [log](#log). A hunk in such a file can still
  fix code that the paged engines share: check the shared file the hunk calls into.
- **A change to code that this fork merged** (for example DeepSeek's own sampler header, replaced by the shared
  one): check whether the change also applies to the shared code; often the shared code already has it.
- **A change to the 14,800-line `main()` in `src/program/generate.cpp`**: that `main()` is deleted, but much of its
  code had moved into libraries under `engine/src/common/` and `engine/src/models/qwen38/` that `strata-qwen4`
  uses. Find it by a function or log-message name from the hunk; if it is not there, the hunk has no destination. The
  part
  from `set_coupled_draft` to "session is up" (the model loading) is `Model::load` in `engine/src/models/qwen38/model.cpp`,
  cut into one phase function per section (a layer split's phases are in `model_split.cpp`): its locals that the rest of
  `main()` used are `Model`'s members, and those that one phase hands to a later one are `Model::LoadState`'s
  (`model_load.hpp`). It has since lost what only that `main()` reached (`--serve`, the `--batch` slots and their
  `--batch-mtp` drafters, `--lookup-max-t`'s long windows):
  a hunk there has no destination. The command line (`usage`, the option loop, the per-device defaults, the process set-up before the first GPU call)
  is in `engine/src/models/qwen38/options.cpp`; the residency tables and the token graph are `Model::build_hit_tables`; the
  CLI run's prompt path and verify windows are `Conversation` (`engine/src/models/qwen38/conversation.cpp`).
- **Model sizes (`kCompiledGeometry`, `-DSTRATA_GEOMETRY`).** Upstream compiles the engine for one model shape; this
  fork compiles every shape in `CompiledShapes` (`engine/include/strata/core/geometry.hpp`) into one program. In a
  hunk, a kernel that uses `kCompiledGeometry` becomes `template <class Shape>` with the same names declared from
  `Shape::g`, its launch becomes `kernel<Shape><<<...>>>` inside `core::with_kernel_shape`, and host code reads
  `get_kernel_geometry()` or the model's geometry. A new upstream shape header is a new shape type.
- **Python imports** that changed with a module's move (`from serve import …`, `from strata_control import tls`)
  must be rewritten to the new package.

## Path map

Old paths are upstream's. Status is `planned` until the step is done, then `done`. Each refactor commit that moves
code updates its rows here. Rows for `sycl/` and `metal/` and for `generate.cpp`'s `main()` are history: those were
deleted later. Rows are grouped by step; `{a,b}` lists several files of one folder.

| Upstream path | Path here | Step | Status |
|---|---|---|---|
| `serve/` (everything not listed below) | `terminal/strata_server/` | A2 | done |
| `serve/winjob.py`, `terminal/strata_control/{atomic,longpath,loopback,posix_owner,private_files,tls,transfer,winproc}.py` | `terminal/strata_base/` | A2 | done |
| `serve/{launch_identity,lifeline,ready,telemetry}.py` | `terminal/strata_common/` | A2 | done |
| `terminal/strata_control/{acquisition,draft_layer,drafting,engine_component,gpu_fit,gpu_roles,hipblaslt_tuning,offline,paths,presets,procs,profiles,signing,targets,tune_history,tune_knobs,tune_machine,user_args,vision_reader}.py`, `strata_control/update_keys.json` | `terminal/strata_common/` | A2 | done |
| the engine client in `serve/server.py` (`StrataEngine`, `MockEngine`, `engine_args`, `child_env`, the API-key helpers, the `Engine*` errors and the module values they read) | `terminal/strata_common/engine_client.py` | A2 | done |
| `strata_control/replica_profile.py` (added upstream after 4b9e05a2) | `terminal/strata_common/replica_profile.py`: the server reads it and may not import `strata_control` | merge of c62d5e3a | done |
| `serve/{loader_diag,logit_bias}.py` | `terminal/strata_common/` | A2 | done |
| `strata_cli/bench.py` | `terminal/strata_control/bench.py` | A2 | done |
| `_source`, `_redact_argv`, `_effective`, `_launch_plan` in `terminal/strata_cli/cli.py` | `terminal/strata_control/launch_plan.py`: `read_source`, `redact_argv`, `get_effective`, `make_launch_plan` | A2 | done |
| `strata_cli/client.py` | `terminal/strata_common/client.py` (the monitor bundle's schema 7 lists it there) | A2 | done |
| `tools/gguf_reader.py` | `terminal/strata_common/gguf_reader.py` (scripts import `strata_common.gguf_reader` and put the repository on `sys.path`) | A2 | done |
| helpers repeated in `setup.py` and `terminal/tools/*.py` (`sha256`, `http_json`, `get_json`, GPU detection, engine download) | `terminal/strata_base/`, `terminal/strata_common/` | A2 | planned |
| the settings file's path: `settings_path` in `setup.py` and `terminal/tools/strata_mcp.py`; `app_settings_file` in `setup.py` | `terminal/strata_control/discovery.py`: `own_settings_file`, `in_app_mode` | A2 | done |
| `same_drive`, `same_folder` in `setup.py`; `same_drive`, `same_place` in `terminal/strata_cli/launch/library.py` | `terminal/strata_base/path_compare.py` | A2 | done |
| `repoint_config`, `library_size_gb` in `setup.py`; `library_gb` in `terminal/strata_cli/launch/library.py` | `terminal/strata_control/models_move.py`: `repoint_config`, `library_gb` | A2 | done |
| `model_config_files` in `setup.py`, `config_files` in `terminal/strata_control/models_move.py` | `terminal/strata_control/discovery.py`: `config_files` | A2 | done |
| the RAM probes: `_memory_status`, `ram_gb` in `setup.py`; `memory` in `strata_control/tune_machine.py`; `_CpuRamFallback.ram` in `serve/telemetry.py`; `ram_bytes` in `terminal/strata_cli/bench_facts.py`; `own_ram_gb` in `terminal/tools/strata_mcp.py`; `total_ram_gib` in `terminal/tools/strata_bench.py` | `terminal/strata_base/memory.py` (`read_ram`, `windows_memory_status`); the old names that remain call it | A2 | done |
| `_feed_source`, `default_feed`, `DEFAULT_FEED`, `ENV_FEED` in `terminal/strata_cli/update_cmd.py` | `terminal/strata_control/updater.py`: `feed_source`, `default_feed`, `DEFAULT_FEED`, `ENV_FEED` | A2 | done |
| the DeepSeek engine upgrade: `upgrade_dsv41_engine` in `setup.py` and the body of `Runner.upgrade_dsv41_engine` in `terminal/strata_cli/launch/runner.py` | gone: upstream 0.2.13 dropped the upgrade at launch (`Runner.upgrade_dsv41_engine` only adds a notice), so `try_upgrade` was deleted | A2 | done |
| the address test in `local_feed` in `setup.py` | `terminal/strata_base/transfer.py`: `is_local` | A2 | done |
| the model catalog in `setup.py` (`MODELS`, `FAMILIES`, `CONTEXTS`, `OWN_PATH_FAMILIES`, `MULTI_FILE_FAMILIES`, the `*_FILES` and `*_SHARDS` pins, `NVFP4_REPOS`, `REPO_PINS`, `HF_REVISIONS`, `hf`, `hf_endpoint`); its copies: `FALLBACK_*` in `terminal/tools/strata_mcp.py` and `terminal/strata_cli/launch/settings.py`, the sizes in `PINNED_PROJECTORS` in `terminal/strata_control/models.py` and the DeepSeek file sizes in `terminal/strata_control/dsv41_fit.py` | `terminal/strata_common/catalog.py` (`setup.py` imports the names it had) | A2 | done |
| `SPLIT_MIN_VRAM_GB`, `SPLIT_PROMPT_VRAM_GB` in `setup.py` | `terminal/strata_common/gpu_fit.py` | A2 | done |
| `strata_control/sysinfo.py` (added upstream after c62d5e3a) | `terminal/strata_base/sysinfo.py`: standard library only, and `strata_common` reads it | merge of upstream 0.2.13.1 | done |
| `terminal/strata_control/{vram_fit,intel_spec,dsv41_paths,cfg_paths,dsv41_flags}.py` (added upstream after c62d5e3a) | `terminal/strata_common/`: the engine client, `drafting`, `profiles` and `engine_component` read them | merge of upstream 0.2.13.1 | done |
| the state-file writers that write a temporary file and rename it: `_atomic` in `terminal/strata_control/{profiles,presets}.py`, `_atomic_write` in `terminal/strata_control/tune_apply.py`, `_private_write` in `terminal/strata_cli/launch/store.py`, `_write` in `terminal/strata_control/preset_marks.py`, the bodies of `_replace_bytes` in `terminal/strata_control/calibration.py`, `write_private` in `terminal/strata_cli/launch/runner.py` and `UpdateState.save` in `terminal/strata_control/updater.py` | `terminal/strata_base/atomic.py`: `write_bytes`; the old names that remain call it | A2 | done |
| the same for text: `save` in `terminal/strata_control/{time_skip,tuning}.py`, `_save_state` in `terminal/strata_control/components.py`, `save` in `serve/runconfig.py`, `write_config` in `setup.py`, `_write_status` in `terminal/strata_cli/tune_commands.py`, the pointer in `terminal/strata_control/updater.py` | `terminal/strata_base/atomic.py`: `write_text` | A2 | done |
| `_digest` in `terminal/strata_control/calibration.py`; the hashing in `ComponentFile.verify_file` (`terminal/strata_control/components.py`) and `verify_engine_archive` (`setup.py`) | `terminal/strata_base/hashing.py`: `sha256_file` | A2 | done |
| the nvidia-smi card list in `gpus` (`setup.py`) and `own_nvidia_gpus` (`terminal/tools/strata_mcp.py`) | `terminal/strata_common/gpu_fit.py`: `NVIDIA_SMI_CARDS`, `parse_nvidia_cards`; the old names remain and call it | A2 | done |
| `_gpu_numbers` in `serve/server.py`, `_int_list` in `strata_control/gpu_roles.py` | `terminal/strata_common/gpu_roles.py`: `card_numbers` | A2 | done |
| the CUDA driver probe in `gpu_speed_scores` (`serve/server.py`) | `terminal/strata_common/gpu_roles.py`: `nvidia_speeds`, which `gpu_speed_scores` (`terminal/strata_common/engine_client.py`) calls | A2 | done |
| `rope` in `terminal/tools/dsv41/ref.py` | `terminal/tools/dsv41/dspark_ref.py`: `rope` | A2 | done |
| the arm parsing and per-arm server start in `terminal/tools/agent_turns_bench.py` | `app/scripts/ab-engine.ts`: `parseArm`, `applyArm`, `main` | A2 | done |
| the GGUF opening and sign vectors in `engine/tools/trellis/{gyro_column_profile,gyro_error_profile,gyro_vs_original,proxy_diag_error,proxy_ldl}.py` | `tools/trellis/build_swap.py`: `open_rotated`, `hadamard_signs` | A2 | done |
| `src/platform/`, `include/strata/platform/` (except `hip_compat/`) | `engine/src/base/platform/`, `engine/include/strata/base/platform/` | A3 | done |
| `include/strata/hip_compat/`, `include/strata/platform/hip_compat/` | `engine/include/strata/base/gpu/hip_compat/` (the wave32 HIP backend's) and `engine/include/strata/base/gpu/hip_compat_gfx906/` (gfx906's): two different sets | A3 | done |
| `engine/src/core/{device.cu,pinned.cu,graph.cpp}` and their headers | `engine/src/base/gpu/` | A3 | done |
| `engine/src/core/{vmm.cpp,pin_budget_test.cpp,pinned_shared_test.cpp}`, `engine/include/strata/core/{vmm,pin_budget,pinned_ring,host_graph_launch,on_device,dma_batch}.hpp` | `engine/src/base/gpu/`, `engine/include/strata/base/gpu/` | A3 | done |
| `engine/include/strata/core/{sm75_series,sm120_series,tc_sm75,emulate,gfx12_platform_defaults}.hpp`, `include/strata/kernels/gfx_arch.hpp` | `engine/include/strata/base/gpu/` | A3 | done |
| `src/artifact/`, `include/strata/artifact/` | `engine/src/common/artifact/`, `engine/include/strata/common/artifact/` | A3 | done |
| `src/spec/`, `include/strata/spec/` | `engine/src/common/spec/`, `engine/include/strata/common/spec/` | A3 | done |
| `engine/src/core/conversation_*` and `engine/include/strata/core/{conversation_*,token_listing,progress}.hpp`, except the snapshot files below | `engine/src/common/state/`, `engine/include/strata/common/state/`; the snapshot code's helpers `engine/src/core/{conversation_copy,conversation_checked}.hpp` and its tests `engine/src/core/{conversation_snapshot,conversation_validation}_test.cpp` go with it to `engine/src/models/qwen38/` | A3 | done |
| `include/strata/core/session_save_reclaim.hpp`, `engine/src/core/{session_save_reclaim,token_listing}_test.cpp` | `engine/include/strata/common/state/`, `engine/src/common/state/` | A3 | done |
| `engine/src/core/{conversation_snapshot,conversation_state}.cpp`, `include/strata/core/conversation_snapshot.hpp` (they use Qwen3.8's session) | `engine/src/models/qwen38/` until A5 makes them model-neutral | A3 | done |
| `engine/include/strata/core/{geometry,family_layout}.hpp` | `engine/include/strata/models/common/`; `geometry.hpp` only once `engine/include/strata/common/artifact/gguf_reader.hpp` no longer uses it (the kernels that include it are in `engine/src/models/` since B1) | A3, B1 | `family_layout.hpp` done |
| `src/dsv41/`, `include/strata/dsv41/` | `engine/src/models/deepseekv41/`, `engine/include/strata/models/deepseekv41/` | A3 | done |
| `src/qwen35/`, `include/strata/qwen35/` | `engine/src/models/qwen36/`, `engine/include/strata/models/qwen36/` | A3 | done |
| `src/ngram/`, `src/plan/` and their headers | `engine/src/models/qwen38/{ngram,plan}/`, `engine/include/strata/models/qwen38/{ngram,plan}/` | A3 | done |
| the Qwen3.8-only files of `engine/src/core/` (one row per file once A3 decides) | `engine/src/models/qwen38/`, `engine/include/strata/models/qwen38/`: `{layer,session,mtp,verify,native_dense,native_head,dflash2}` (source and header), `dflash2_{parity,attn_bench,gemm_bench,small_bench}.cpp`, `dflash2_{bw,launch}_bench.cu`, the headers `{adapt_async_default,batch_rows,batch_telemetry,draft_cap}.hpp` and their tests | A3 | done |
| `engine/src/core/{device_main,load_main,concurrent_main,overlap_main}.cpp` | `engine/src/program/` | A3 | done |
| `include/strata/core/logit_bias.hpp`, `src/core/logit_bias_test.cpp` | `engine/include/strata/common/sample/`, `engine/src/common/sample/` | A3 | done |
| `engine/src/core/{arch_defaults,nv_defaults,weights,layout}.cpp`, `engine/include/strata/core/{coupled_draft,spec_prob,uma_cache,foresight_swap,exchange_storage,hit_hook,remote_expert_opt}.hpp` and the other files left in `engine/src/core/` | `uma_cache.hpp` (and `src/core/uma_cache_test.cpp`), `exchange_storage.hpp` and `hit_hook.hpp`: `engine/include/strata/common/experts/` (`engine/src/common/experts/`). `coupled_draft.hpp` and `spec_prob.hpp` (and `engine/src/core/{coupled_draft,spec_prob}_test.cpp`), the sampler's speculative modes: `engine/include/strata/common/kernels/` (`engine/src/common/kernels/`). The rest is decided in A5 or B3 (each is shared by several engines, or mixes model-neutral and Qwen3.8 code) | A5, B1, B3 | the three expert headers and the two sampler headers done |
| `sycl/src/{platform,ngram}/` | `sycl/src/base/platform/`, `sycl/src/models/qwen38/ngram/` | A3 | done |
| the SYCL copies of the `engine/src/core/` files above, `sycl/src/core/copy_queue.cpp` | the same new place under `sycl/`; `copy_queue.cpp` to `sycl/src/base/gpu/` | A3 | done |
| `sycl/src/X`, `sycl/include/strata/X` | the same new place as `src/X`, under `sycl/` | A3 | planned |
| `src/dsv41/ds4_os.hpp` | `engine/include/strata/base/platform/os.hpp`, namespace `strata::platform` (`os::x` is `platform::x`); its `wide` is `widen_utf8`, which `direct_file.cpp`, `pinned.cu` and `expert_source.cpp` now use too | A4 | done |
| `src/dsv41/ds4_pool.hpp`, `src/kernels/cpu/pool.cpp`, `include/strata/kernels/cpu/pool.hpp` | kept apart: a shared pool made the code longer ([open issue](REFACTOR_PLAN.md#open-issues)) | A4 | not done |
| `include/strata/dsv41/sampler.hpp`, `src/dsv41/vendor/sampler.cu` | `engine/include/strata/models/deepseekv41/sampler.hpp`: its `SamplerParams` and `sample_tokens` are the shared ones (`engine/include/strata/common/kernels/sampler.hpp`); `penalty_rows` and the plain-draw kernels are gone. `engine/src/models/deepseekv41/vendor/sampler.cu` keeps only the speculative draft and verify modes (`SpecList`, `sample_draft`, `sample_verify`; [open issue](REFACTOR_PLAN.md#open-issues)) | B2 | plain draw done |
| the protocol code in `src/program/generate.cpp`, `src/qwen35/q36_engine.cu`, `src/dsv41/ds4_main.cpp` | `engine/src/common/serve/`. Done for `generate.cpp`: its stdin reader thread (`StdinShared`, `next_line`, `try_next_line`, `stop_req`) is `strata::serve::Input`; the `--serve` loop's handling of BSTOP, BYIELD, LIST_CONVERSATIONS and GET_CONTEXT_WINDOWS is `Loop`, which gets Qwen3.8's part through `EngineHooks` set up just before the loop (`hooks.before_line` is the pipeline drain before a line); the scans of the queue for BSTOP and BYIELD during a prompt read are `Input::take_slot_controls`; the splitting of GEN / GENI / BGEN lines and of their sampling and `img_keys` keys is `parse_request_line`, `read_sampling_key` and `parse_hex_list`. Done for `q36_engine.cu` (`Serve`): its reader thread, queue and STOP flag are `Input` (`poll_control` calls `take_slot_controls`), `run()` is a `Loop` (`is_busy`, `step` = `window()`, `stop_slot`, `list_conversations`), `request()` reads its line with `parse_request_line`, its `Sampling` struct is `serve::Sampling` (its penalty fields are named `penalty_*`; `Sampling::needs_logits()` is the free function `needs_logits`) and its `img_keys` loop is `parse_hex_list`; `Engine::spec_step` takes the stop check as a `std::function` instead of an `std::atomic<bool>*`; `serve(Engine&)` is gone (`Serve(E).run()`). Done for `ds4_main.cpp`: its `Lines` reader is `Input` (constructed with `quit_ends_request`: QUIT, stdin's end and `STOP <anything>` raise the stop flag), its loop is a `Loop` with `list_conversations` only, and `parse_gen` reads its line with `parse_request_line` (`keys_after_file`; `has_max_new`) and its sampling keys with `read_sampling_key` into `Req::smp` | A5 | done |
| the session state of `src/qwen35/q36_engine.cu` (`alloc_session`, `copy_session`, the zeroing in `reset`, `sess_fixed_bytes` / `sess_cell_bytes`) | described as a `StateLayout` (`engine/include/strata/common/state/state_layout.hpp`; `Engine::describe_session`) and handled by its `alloc_state`, `copy_state`, `clear_fixed_state` and `bytes_for` | A5 | done |
| the running-state copies of `src/core/conversation_state.cpp` (`conversation_checkpoint_save`, `_restore`, `_copy`) | described as a `StateLayout` of fixed regions (`describe_running_state` in `engine/src/models/qwen38/conversation_state.cpp`) and copied with `copy_state`; the K/V parts in `conversation_snapshot.cpp` follow with the paged K/V pool | A5 | running state done |
| the window choice of the two decode loops in `src/program/generate.cpp` (`--serve`, `--spec`): the MTP window by `--spec-min-p` or `STRATA_SPEC_COST`, the suffix lookup window, the `--lookup-chain` tokens (`chain_tail`, `extra_sources_reset`, `extra_sources_append`), their counts and the `DraftPolicy` updates | `strata::spec::WindowPlanner` (`engine/include/strata/common/spec/window_planner.hpp`) | A5 | done |
| DeepSeek's conversation slots (`src/dsv41/ds4_main.cpp`, `ds4_slotmeta.hpp`) | `engine/src/common/state/`: the slot as a `StateLayout` per device (`engine/src/common/state/README.md` says how) | A5 | planned |
| the generic parts of `engine/src/core/{expert_cache,expert_source}.cpp`, `src/dsv41/ds4_store.hpp` | `engine/src/common/experts/`. Done: the profile file (`read_expert_profile`, `rank_learned_profile`, `write_expert_profile`) is `expert_profile.{hpp,cpp}`; the RAM tier's arithmetic and host-memory readings (the `detail::` functions of `expert_source`: `host_available_memory`, the cgroup, NUMA and complement-plan helpers) are `ram_tier.{hpp,cpp}`; the SYCL build compiles them and `exchange_storage.hpp` instead of its copies (in `sycl/src/core/{expert_cache,expert_source}.cpp`, `sycl/include/strata/core/{expert_source,exchange_storage}.hpp`). `ExpertCache::fill_slot_queued` is `fill_slot` on the legacy stream. Left in `engine/src/core/`: `ExpertCache` and the expert sources, which call the CUDA runtime directly; `ds4_store.hpp` is DeepSeek's own design | A5 | profile and RAM tier done |
| 7 SYCL copies that are 95%+ the same as `engine/src/` (listed in the A6 commit) | 8 copies deleted: `sycl/include/strata/{base/gpu/graph.hpp,kernels/f16_bits.hpp,kernels/bf16_bits.hpp,kernels/rope.hpp,kernels/rope_scaling.hpp,models/qwen38/session.hpp}`, `sycl/src/{base/platform/direct_file.cpp,models/qwen38/ngram/ple_reader.cpp}`; the SYCL build compiles the shared `include/strata/X` and `src/X`. The CUDA types the two headers name come from `sycl/include/sycl_compat/cuda_runtime.h`; the SYCL build's 64 reading threads in `direct_file.cpp` are `STRATA_DIRECT_FILE_PREAD_THREADS=64` in `sycl/CMakeLists.txt` | A6 | done |
| `src/kernels/`, `include/strata/kernels/` | split. Every file not in the rows below: `engine/src/common/kernels/`, `engine/include/strata/common/kernels/`, in the same subfolder (`cpu/`, `cuda/`) | B1 | done |
| `engine/src/kernels/cuda/{fused_gdn,native_moe,native_router}.cu`, `engine/include/strata/kernels/{fused_gdn,native_moe,native_router}.hpp`, `engine/src/kernels/{native_multi_parity.cpp,route_resident_parity.cu}` | `engine/src/models/common/kernels/`, `engine/include/strata/models/common/kernels/` (Qwen3.6 and Qwen3.8 use them) | B1 | done |
| `engine/src/kernels/cuda/{cvec,dflash2,fused_gr,gdn,gr,kv_q4,kv_q8,kv_stream,native_flash_attn,native_gdn,native_gdn_preprocess,native_gr_norm,native_gr_postops,native_ple_postops,native_qsa,native_qsa_indexer,native_qsa_score,native_rope,ple,qsa,qsa_decode_attn,qsa_prompt_attn,qsa_scores_gfx1100_test,qsa_select,route_prior,s2_expert_grouped,shared_expert,verify_kernels}.cu`, the headers of the same names and `{fuse_decode,ngram}.hpp` in `include/strata/kernels/`, `engine/src/kernels/{ngram.cpp,ple_oracle_vectors.inc,qsa_oracle_vectors.inc}` and the tests and benches of these kernels in `src/kernels/` (`batch_rows`, `cvec`, `decode_cluster`, `gdn`, `gdn_chunk`, `gr`, `gr_multi`, `hc_persist`, `kv_*`, `native_expert`, `pdl`, `ple*`, `qsa`, `qsa_*`, `resident_plan`, `rope`, `s2_expert_grouped`, `shared_expert`, `verify`, `verify_batch` `_parity.cpp`; `fused_gr_bench.cpp`, `qsa_rows_bench.cpp`, `qsa_select_bench.cpp`, `router_chain_bench.cpp`) | `engine/src/models/qwen38/kernels/`, `engine/include/strata/models/qwen38/kernels/`: Qwen3.8's own layers (QSA, gated residual, GDN, PLE, the verify window) or compiled for its shapes | B1 | done |
| `src/kernels/cuda/s26_tsum.cuh`, `src/prefill/wmma_gemm.h` | `engine/include/strata/common/kernels/s26_tsum.cuh`, `engine/include/strata/common/kernels/prefill/wmma_gemm.h` (included from several folders now) | B1 | done |
| `src/prefill/`, `include/strata/prefill/` | split. Every file not in the row below: `engine/src/common/kernels/prefill/`, `engine/include/strata/common/kernels/prefill/` | B1 | done |
| `engine/src/prefill/{prefill.cpp,kernels.cu,gdn_chunk.cu,mmq_resident_sort.hpp,gdn_rec_parity.cu,gr_upmix_parity.cu,warm_policy_test.cpp}`, `engine/include/strata/prefill/{prefill,kernels,gdn_chunk,share_rules,warm_policy}.hpp` | `engine/src/models/qwen38/prefill/`, `engine/include/strata/models/qwen38/prefill/`: Qwen3.8's prompt path | B1 | done |
| the SYCL copies in `sycl/src/{kernels,prefill}/`, `sycl/include/strata/{kernels,prefill}/` and the SYCL-only files there | the same new place as their original, under `sycl/`; the SYCL-only files by the same rules. Deleted, never built: `sycl/src/prefill/{gemm_bf16_parity,ggml_cuda_host,moe_fused,moe_fused_iq,moe_mmq}.dp.cpp` (the SYCL build compiles `moe_fused_stub.cpp` and no MMQ) | B1 | done |
| `engine/src/dsv41/{ds4_iq,ds4_gguf,ds4_tq}*` | kept in `engine/src/models/deepseekv41/`: not copies of the shared quant kernels ([open issue](REFACTOR_PLAN.md#open-issues)). `ds4_iq_cpu.cpp` lost its unbuilt ggml-cpu rows (`iq_cpu_own_rows` is gone) and now only chooses between `ds4_tq_cpu.cpp` and `ds4_gg_cpu.cpp` | B2 | kept |
| `engine/src/core/{peer_experts,remote_experts}.cpp`, `src/core/remote_expert_opt.cu` | kept in `engine/src/core/`: they use the shared S2 expert backend in `engine/src/models/common/kernels/`, which `engine/src/common/` must not include, and call the CUDA runtime directly (peer access, contexts, streams, events, mapped host memory). `PeerExperts` switches devices with `OnDevice` (`engine/include/strata/base/gpu/on_device.hpp`); the SYCL build compiles the shared `peer_experts.hpp` instead of its copy (`sycl/include/strata/core/peer_experts.hpp`). `remote_experts.hpp` keeps its SYCL copy: the SYCL `ExpertSource` lacks the functions `RemotePrefillSource` overrides | B3 | kept |
| the model loading in `main()` of `src/program/generate.cpp` (from `set_coupled_draft` to "session is up"), its `Options` struct, `take_resident_experts`, and the helpers that only that part used or that it shares with the rest of `main()`: `under_wddm`, `vram_free_note`, `get_auto_lend_pct`, `Drive`, `drive_pool`, `drive_pool_multi`, `SplitDrive`, `drive_pool_split`, `GpuStage`, `on_rotational_disk`, `mem_mark`, `load_control_vectors`, `pcie_auto_split_ok`, `decode_defaults_arch_ok`, `mtp_first_default_on`, `pcie_auto_fork_arch_ok`, `probe_pcie_h2d_gbps`, `pcie_frac_for_gbps`, `measure_pool_affinity`, `g_warm_thr`, `ple_direct_rows_per_s` | `strata::qwen38::Model::load` in `engine/src/models/qwen38/model.cpp`, with the helpers; the locals the rest of `main()` uses are `Model`'s members (`engine/include/strata/models/qwen38/model.hpp`; the CPU pool is `cpu_pool`, an `std::optional`), the lambdas `stage_of` and `gdn_snapshot_bytes` its methods, and `g_last_h2d_gbps` is read through `get_last_h2d_gbps()`. `Options` and `take_resident_experts`: `engine/include/strata/models/qwen38/options.hpp`. The `--tokens` check stayed in `main()` | M2c | done |
| `engine/include/strata/program/{split_rules,batch_groups}.hpp`, `tests/program/split_rules_test.cpp`, `src/program/batch_groups_test.cpp` | `engine/include/strata/models/qwen38/`, `engine/src/models/qwen38/` (the loader uses them; namespaces unchanged). `batch_groups` was deleted later with the old engine's `--batch` slots: drop upstream changes to it | M2c | done |
| `include/strata/models/qwen38/split_rules.hpp`, `src/models/qwen38/split_rules_test.cpp` | `engine/include/strata/common/experts/`, `engine/src/common/experts/` (the shared layer-split planner uses them; namespace unchanged) | M8 | done |
| in `main()` of `src/program/generate.cpp`: the option loop, `usage`, `parse_i64_list`, the per-device defaults (gfx1151, sm_86, gfx12, the gfx906 check), the set-up before the first GPU call (`--gpu`, `CUDA_MODULE_LOADING`), `launch_blocking`, `prime_hw_queues` | `engine/src/models/qwen38/options.cpp`: `parse_options`, `print_usage`, `parse_i64_list`, `apply_device_defaults`, `prepare_process`, `is_launch_blocking`, `prime_gpu_queues` (`engine/include/strata/models/qwen38/options.hpp`) | M2c2 | done |
| in `main()`: the residency tables and the token graph (`loop_scratch`, `tgraph`, `host_res`, `res_put`, `d_res`, `thits`), `rss_probe`, the verify windows' `VerifyHits`, `share_default_ok` | `Model::build_hit_tables`, `Model::put_residency`, `strata::qwen38::rss_probe`, `Model::get_verify_hits`, `Model::is_cpu_share_default_ok` and `Model::arm_prompt_cpu_share` | M2c2 | done |
| in `main()`: the CLI run's `Prefill prefill` and its init, the spec loop's `Verifier ver`, its init and settings, and the window's expert-pool check; the serve path's request sampling | `Conversation` (`init_prompt`, `init_decode`, `read_prompt`, `run_window`) and `get_sampler_params` in `engine/src/models/qwen38/conversation.cpp` | M2c2 | done |
| `include/strata/program/logits_selection.hpp` (namespace `strata::program::logits_selection`) | `engine/include/strata/models/qwen38/logits_selection.hpp` (namespace `strata::qwen38::logits_selection`; the option loop uses it) | M2c2 | done |
| the other SYCL copies of `engine/src/` files | the shared `engine/src/` file | C1 | planned |
| files upstream added after 4b9e05a2, Qwen3.8's own: `engine/include/strata/core/{ple_residency,window_evict}.hpp`, `engine/include/strata/kernels/{qsa_pattn,window_start}.hpp`, `engine/include/strata/prefill/{copy_events,gdn_probe,kva,kva_floor,moe_ws}.hpp`, `src/kernels/cuda/qsa_pattn.cu`, `engine/src/prefill/{gdn_harness.cu,gdn_tc.cuh,gdn_wmma12.inc,moe_ws*.cu,moe_ws.cuh}`, and their tests | `engine/include/strata/models/qwen38/` (`kernels/`, `prefill/`), `engine/src/models/qwen38/` (`kernels/`, `prefill/`) | merge of c62d5e3a | done |
| files upstream added after 4b9e05a2, shared: `engine/include/strata/core/{auto_cache,gated_proposal,spec_proposal,expert_nibble}.hpp`, `include/strata/kernels/window_limits.hpp`, `include/strata/platform/cpu_relax.hpp`, `src/kernels/cuda/nib_gu_proto.cuh`, `engine/src/kernels/cpu/{portable.cpp,…}` | `auto_cache`: `common/experts/`; `gated_proposal` (and `spec_admission_test`): `common/spec/`; `spec_proposal`, `expert_nibble` (included by `iq_kernels.hpp`), `window_limits`, `nib_gu_proto.cuh`, the CPU files: `common/kernels/`; `cpu_relax`: `base/platform/`. `engine/include/strata/core/defaults_026.hpp` stays beside `arch_defaults`; the new `src/core/window_limits_test.cpp` is in `engine/src/program/` (it reads `program/pipe_probe.hpp`) | merge of c62d5e3a | done |
| `src/dsv41/ds4_os_apple.h`; `include/strata/qwen35/sampling.hpp`; `sycl/include/strata/{kernels/qsa_prompt_attn_esimd,pipeline_auto}.hpp` | `include/strata/base/platform/os_apple.hpp` (deleted with the Mac engine); `engine/include/strata/models/qwen36/sampling.hpp` (its `apply_penalties` takes `serve::Sampling`); `sycl/include/strata/models/qwen38/{kernels/qsa_prompt_attn_esimd,pipeline_auto}.hpp` | merge of c62d5e3a | done |
| `engine/include/strata/program/{stage_reserve,adapt_decay}.hpp`, `src/program/adapt_decay_test.cpp` | `engine/include/strata/models/qwen38/`, `engine/src/models/qwen38/` (memory-manager: `models/qwen38` may not include `program/`); `adapt_decay` then to `engine/include/strata/models/common/`, `engine/src/models/common/` (DeepSeek checks --adapt-decay too) | M | done |
| `include/strata/program/gpu_report.hpp` | `engine/include/strata/base/gpu/gpu_report.hpp` (memory-manager) | M | done |
| upstream's `engine/include/strata/kernels/qsa_two_pass{,_status}.hpp`, `engine/src/kernels/{gr_v3_screen,mmvf_unr_hash,qsa_two_pass_parity}.cpp`, `src/prefill/qsa_nr_parity.cu` | `engine/include/strata/models/qwen38/kernels/`, `engine/src/models/qwen38/kernels/`, `engine/src/models/qwen38/prefill/` | B1 | done |
| upstream's `engine/include/strata/prefill/{mmq_ids_margin,moe_iq4_w4a8,pf_fused_override}.hpp` | `engine/include/strata/common/kernels/prefill/` (the common `moe_mmq`/`moe_fused` include them) | B1 | done |
| `sycl/{include,src}/strata/core/{dflash2,short_cache}*`, `sycl/src/core/{dflash2_ring_test,short_cache_test,verify_refusal_test}.cpp` | `sycl/{engine/include/strata,src}/models/qwen38/` | A3 | done |
| `sycl/src/kernels/{dq_dense_parity,slot_history_test}.cpp` | `sycl/src/common/kernels/` | A3 | done |
| `include/strata/dsv41/sampler.hpp`'s penalty window (216252f0) | `engine/include/strata/common/kernels/sampler_penalties.cuh`, shared by the common sampler and DeepSeek's verify | B2 | done |
| upstream's CMake split by backend (`engine/cmake/backends/*.cmake`, `engine/cmake/strata_gpu_engine.cmake`, 8b166770) | the same files, with the fork's source paths | - | done |
| `include/strata/program/split_walk.hpp` | `engine/include/strata/common/experts/split_walk.hpp` (memory-manager) | M | done |
| upstream's `engine/src/core/dflash2_{q4_parity,ring_test}.cpp` | `engine/src/models/qwen38/` | A3 | done |
| the expert arena's RAM rules in upstream's `include/strata/core/ple_residency.hpp` (`arena_ram_verdict`, `--ram-keep-gib`, from #4846 on) | `engine/include/strata/common/experts/arena_ram.hpp`, which `models/qwen38/ple_residency.hpp` includes | M | done |
| the chunked prompt path's room in `src/dsv41/ds4_model.cu`: what `Impl::alloc_chunks` allocates per GPU (`lay_chunk`'s buffers, `Chunk::ring`, `Chunk::emb_host`, `Chunk::eg_host`) and `finish_load` (`Chunk::stage`) | the same file: `Impl::lay_prompt` lays all of them out (the GPU's and the page-locked host's) from two addresses or counts their bytes; `alloc_chunks` allocates that room once for strata-dsv41 (the staging still in `finish_load`), and `Impl::lay_out_prompt` lays it out in what the paged engine lends strata-ds41 for each prompt (`PagedEngine::lend_prompt_buffers` in `engine/src/common/serve/paged_engine.cpp`, shared with strata-qwen4) | M | done |
| the fatal GPU error end (e1b27d54, #4350): `exit_gpu_fatal`, `exit_if_gpu_fatal` in `src/program/generate.cpp`; `gpu_fatal_text`, `die_gpu_fatal` in `src/dsv41/ds4_main.cpp` | `engine/include/strata/common/serve/gpu_fatal.hpp`: `exit_gpu_fatal`, `exit_if_gpu_fatal` (with `STRATA_INJECT_FATAL`), `print_error_or_exit` for the paged engine; the error texts and the sticky-error check are `is_context_lost_error`, `get_lost_context_error` in `engine/include/strata/base/gpu/runtime.hpp`. `DS4_INJECT_FATAL` stays in `ds4_main.cpp` | M | done |
| `src/dsv41/ds4_marks.hpp` (restore points: `latest_point`, `mark_plan`, `mark_victim`, `TailCost`, `kMarksMax`; 6e53c7f8d, 3ec28f5cc, c17b458c4, 0be5d73f0, e9d9ed8bb) and `tests/dsv41/marks_test.cpp` | `engine/include/strata/common/state/restore_points.hpp`, namespace `strata::core` (adds `kMarkGap` and `get_restore_point_cap`), and `engine/src/common/state/restore_points_test.cpp`. strata-dsv41 and the paged engine plan with it (`PagedEngine::plan_restore_points`; the models keep each point with `PagedModel::keep_restore_point`). strata-qwen4's points join its checkpoint chain (`--prompt-cache`, with `--prompt-cache-every` beside them), whose retention stays `checkpoint_retention.hpp`'s; strata-ds41's are `Model::mark` as strata-dsv41's | M | done |
| `src/dsv41/ds4_main.cpp`'s GEN keys `marks=`, `tail=`, `shared=`, `pin=` (`parse_gen`) | `read_restore_point_key` and `RestorePointRequest` in `engine/include/strata/common/serve/request.hpp`, read by `parse_gen` and the paged engine's RUN | M | done |
| `serve/server.py`'s `restore_point_settings`, `deepseek_restore_points`, `StrataEngine.restore_keys`, `Service.set_restore_points`, `Service.deepseek_turn_ids` | the first three in `terminal/strata_common/engine_client.py` (`deepseek_restore_points` is `get_restore_points`: turn openers of several ids, so Qwen's too), the others in `terminal/strata_server/server.py` (`deepseek_turn_ids` is `get_turn_ids`, for both families); the keys also go to the paged engines' RUN. `serve/test_ds4_restore_points.py` is `terminal/strata_server/test_restore_points.py` | M | done |
| `src/dsv41/ds4_model.cu`'s three checkpoints (`ck[3]`) | the same three: strata-ds41's fourth (the shared start of `pin=N`) became a restore point, so the slot roles of a mark and a shared mark are 3 and 4 again, as upstream's | M | done |
| `set_penalties(Model&, const Req&)` in `src/dsv41/ds4_main.cpp` | `strata::ds4::Model::set_penalties(const serve::Sampling&)`, which strata-ds41 also calls when a conversation takes the model's seat | M | done |
| `src/dsv41/ds4_model.cu` (`struct Model::Impl` and the helpers before it) | `engine/src/models/deepseekv41/`: `ds4_model_impl.hpp` (the helpers' structs in `strata::ds4::detail`, `Model::Impl` with its members, its declarations and its small helpers), and its methods by job: `ds4_load.cu`, `ds4_prefill.cu`, `ds4_verify.cu`, `ds4_cpu_lane.cu`, `ds4_dspark.cu`, `ds4_engram.cu`, `ds4_vision_tower.cu`, `ds4_checkpoints.cu`, `ds4_model.cu` (the README lists which holds what). A hunk inside an `Impl` method goes to that method's definition, a new method's declaration to the header | D-2 | done |

## Log

| Upstream | Decision | Here | Notes |
|---|---|---|---|
| `4b9e05a2..c62d5e3a` (0.2.7 to 0.2.9: 733 commits, 146 first-parent units) | carry over, all of it | one merge commit on `local` (not cherry-picks: too many) | details per area below |
| f4612b1a (#3416) gated proposals | carry over | `strata::spec::WindowPlanner` | the planner got a `source` policy and `choose_gated_root()`; `pick_lookup` takes upstream's rule; `spec_cost` is `wplan.cost_aware` |
| 6fb110e5, 1fb3e9a3 coalesced prompt reads (BCO) | carry over | `generate.cpp` | BCO is parsed at the top of the `serve::Loop` loop (an engine command); `pc.drain` is in `hooks.before_line` |
| the concurrent prompt read (`STRATA_BATCH_CONCURRENT_READ`) | carry over | `generate.cpp` | uses `Input::wake`, `wait_for_line`, `take_slot_controls` instead of the old stdin internals |
| 690172c4 `prefill=1`, 9ea04496 `logprobs` / `allowed` | carry over | `generate.cpp` | read from `parse_request_line`'s values |
| 0f7224d1, ca378670 checkpoint opt-ins (`STRATA_CKPT_ASYNC`, `VRAM_SLOTS`, `GATHER`) | carry over | `engine/src/models/qwen38/conversation_state.cpp` | the sync path stays one `copy_running_state`; the async and gather paths are upstream's |
| 07d5ecfa (#4051) `wait_for_ram` | carry over | `engine/src/common/experts/ram_tier.{hpp,cpp}` | |
| `src/dsv41/vendor/sampler.cu` changes (Metal host sampler) | carry over | `engine/src/models/deepseekv41/vendor/sampler.cu` | Metal's `dsv41k::sample_tokens` falls back to the host chain: the CUDA greedy kernel it used is gone (B2) |
| b2dbd942 DeepSeek idle cache settle | carry over | `ds4_main.cpp` around `serve::Loop::next()` | after a command the shared loop answers itself (LIST_CONVERSATIONS), the settle waits for the next engine command; upstream restarted it at once |
| 6c01f85a (#3911) Qwen3.6 penalties | carry over | `engine/include/strata/models/qwen36/sampling.hpp` | over `serve::Sampling` |
| ebe3383a (#3602) PLE reader failed read, SYCL copy | already done | `engine/src/models/qwen38/ngram/ple_reader.cpp` | the SYCL copy stays deleted |
| SYCL `prefill/{moe_fused,moe_fused_iq,moe_mmq}.dp.cpp` | skip | | still never built upstream; upstream only added includes |
| the `serve/` additions (split serving, DeepSeek pictures, web chat page, KaTeX, tests) | carry over | `terminal/strata_server/` | imports rewritten as in A2 |
| the engine-client hunks of `serve/server.py` (leftover-engine wait #4051, `PAR_COUNTERS`, coalesced prefill, the parallel and GDN env defaults, logprobs, `prefill_only`) | carry over | `terminal/strata_common/engine_client.py` | |
| ISTA's six-shard DeepSeek set (`shards6`, `DSV41_ISTA6_*`, `DSV41_LEGACY_*`, `dsv41_parts`, `dsv41_pack_layout`) | already done | `terminal/strata_common/catalog.py` `"layouts"`, `pick_dsv41_layout` | the fork's layouts cover it; upstream's Unsloth UD-IQ1 sets, pictures by default, the re-published shard 1 and the rebuild of a pack from another layout's files went into them |
| 80073010 (#3619, #3326) the redactor's order | carry over | `strata_cli/bench_facts.redactor` | |

**What `memory-manager` must port by hand** when it merges `local` (it moved Qwen3.8's loader and most of `main()` from
`generate.cpp` into `engine/src/models/qwen38/{model,options}.cpp`, and gave the K/V kernels the page-pool `units` argument):

- Into `Model::load()` (`model.cpp`): 7dacaf8e and ad1660aa (PLE table in RAM: its "table + expert arena + 8 GiB" rule
  should count strata-qwen4's RAM pool), 9c8c9039 (`pcie_share_gfx12_default`, the KVA gate), a3ab37fc
  (`pcie_start_frac`), 2526f2ff (`nv_serial_faster`), 77287f13 (#4474 expert-cache reserve, #4518 PLE lock), c0e245c8
  (`set_batch_slots`), 32f0c44f (the 16-row clamps), d96873fc (2048 fallback), and about 35 hunks of 6ca60e9a (4-bit
  expert slots, later-card VRAM reserve, `STRATA_PIPED_MTP`, ARM64 guards, `drive_pool*_impl`).
- Into `options.{hpp,cpp}`: d96873fc (`prefill_own_keep_chunk`, the gfx1151 16K chunk), 6ca60e9a (`--adapt-decay` check).
- The `units` argument for upstream's new K/V readers: `qsa_block_scores_long` (also in `Verifier::record_window`),
  `qsa_pattn`, the layer-major prefill's `kv_append*` and indexer calls in `prefill.cpp`, and 86bed1c9's new SYCL
  kernels (which take it and refuse it).
- 32f0c44f makes verify windows up to 16 rows (HIP default): memory-manager's 8-row limit (`runconfig._LIVE_RANGE`,
  the window sizing, `share_guess_rows`) can follow `kVerifyMaxT`.
- `engine/src/core/expert_cache.cpp` (`device_slot`, `fill_slot`, `fill_slot_blocking`: `span_`, `get_reach()`); the batch-slot
  code in `terminal/strata_common/engine_client.py` (logprobs, parking before an admission, BCO reservations) next to the
  priority and preemption code; `terminal/strata_server/web/{app.js,index.html}` (the memory panel's lines); and the
  `set_env` / `unset_env` rename in upstream's new lines of `engine/src/core/{arch,nv}_defaults*.cpp` and the DeepSeek tests.
- Old engine only, keep off in strata-qwen4: split serving (ccf18ea1), coalesced prompt reads (1fb3e9a3), replicas with
  a shared expert arena (16e08b50), `STRATA_EXPERT_NIBBLE` (slot sizes against the pool's page size), the old
  conversation cache's park and checkpoint opt-ins, `STRATA_RAM_ADAPT`, `STRATA_VRAM_FREE=device`.
- Worth adding to strata-qwen4 later: `wait_for_ram` before sizing its RAM pool (b82d1d45), and a measurement under
  the server's Linux CUDA parallel-stack env defaults (dd471d31, 2a9ccfe3, b60fbb54), or leaving its engine out of
  them.

**`memory-manager` merged `local` (debc4619) on 2026-11-09.** The hand ports above are done: the loader hunks are in
`Model::load()` and `options.cpp`; the 4-bit slot code is shared in `engine/include/strata/common/experts/nibble_cache.hpp`;
`Model::is_paged()` keeps 4-bit slots, KVA, the gfx12 0.15 PCIe share and the gfx1151 16K own-buffer chunk off in
strata-qwen4 until they are measured there; the new K/V readers take `units` (the sm_6x fast `qsa_block_scores_long`,
`qsa_pattn_batch` and the new SYCL entry points refuse it and fall back); strata-qwen4's rows follow `kVerifyMaxT`
(16 on HIP), `runconfig._LIVE_RANGE` allows 1-16; `child_env` gives paged engines none of the parallel-stack or GDN
env defaults; `split.py` refuses split serving with a paged engine. The paged engines print `LP` logprob lines
(`RowLogprobs` in `request.hpp`). Still open: the Metal DeepSeek build's `FinishIn` layout against memory-manager's
`KvRows`.

**0.2.9 to 0.2.13.1, merged 2026-11-09:**

| Upstream | Decision | Here | Notes |
|---|---|---|---|
| `c62d5e3a..504b1433` (0.2.9 to 0.2.13.1: 1231 commits) | carry over, all of it | one merge commit on `local` | details below |
| 8b166770 CMake split by backend | carry over | `engine/cmake/**` | the fork's paths inside the macros |
| 03627326, cc703b5e `--lookup-max-t`; 1ab4c2ce, 1db96cda, 4c5a5549 `--draft auto`; 6de7c8e3 window rule; c2b9218c deferred DFlash2 draft | carry over | `generate.cpp`, `WindowPlanner` (`set_mtp_rows`, `propose_lookup`, `take_lookup`, `begin(pos, WindowRuleIn)`) | `policy_idle` starts as a copy of `wplan.policy` |
| 243fdb21 serve stop bound; d486fbe7 STRATA_FOLLOW; 89f4fa18 run manifest; ecf7424b `g_lend_keep`; b537586e `--ram-keep-gib`; 62e861c9 `pen_from` | carry over | `generate.cpp` | the manifest flush runs in `hooks.before_line` |
| af7759b6 compiled geometry (`STRATA_GEOMETRY`) | carry over | `common/kernels/cpu/expert.hpp`, `native_expert.hpp`, `moe_fused.hpp` | listed in `KNOWN_UPWARD_INCLUDES` (common sized from `core/geometry.hpp`) |
| 31c3a16f (#4590 Qwen3.6 penalties) | carry over | `engine/include/strata/models/qwen36/sampling.hpp` | |
| 216252f0 penalized DeepSeek verify; 29c2d574, 69896982, 169d5d6a DeepSeek `--parallel` | carry over | `vendor/sampler.cu`, `ds4_main.cpp`, `serve::Input` (`is_stop_requested`, `forget_stop` for `STOP <rid>`) | |
| a280f5bb `ds4_iq_cpu.cpp` (IQ1_S CPU rows) | skip | | not compiled upstream either; `DS4_IQ1S_ROWS` dropped |
| SYCL `prefill/moe_fused{,_iq}.dp.cpp` | skip (deleted) | | still never built upstream |
| `src/split/` (the all-cards split engine), `engine/third_party/strata-ggml/` | carry over | where upstream put them | |
| the `serve/server.py` engine-client hunks (fatal GPU restart e1b27d54, `died_note`, restore points, `--parallel` protocol, split-engine refusals, engine-owned defaults d1121b89) | carry over | `terminal/strata_common/engine_client.py` | `request_stats`, `prefill_leg_stats` moved there too |
| catalog additions (Unsloth v3.1 9ed3c778, ISTA-DAS Coder 85dd0852, 128K default bd7e44c9) | carry over | `terminal/strata_common/catalog.py` | `dsv41_engine.try_upgrade` deleted (no callers left) |
| upstream's new `strata_control` modules used by the shared layer | carry over | `terminal/strata_base/sysinfo.py`; `terminal/strata_common/{vram_fit,intel_spec,dsv41_paths,cfg_paths,dsv41_flags}.py` | `shape_engine`, `discovery`, `runtime` stay; known upward loads |
| Qwen4-35B-A3B, out of order: 89561aaaf, 3e862df6e, 8edd10483, c3fefe0ca, 355b7629c, 2ac61e992, b1d001a2d, c1b6a2cb8f | carry over, our way | the `Qwen4_35B` shape in `strata-qwen4`; `gguf_reader.hpp`, `family_layout.hpp`, `prefill/kernels.cu`; `app/src/packs/`, `app/src/chat/tokenizer.ts` | the merged tensors are split as views by both GGUF readers instead of by `qwen4_split_gguf.py`; `qsa_pattn`'s G is not ported (its score kernel is written for G = 12; Qwen4 takes the general path); `mtp_qwen4_rt.py` not ported (no Qwen4 drafter yet) |

**What `memory-manager` must port by hand** when it merges this: upstream's new Qwen3.8 loader code in `generate.cpp`
(memory rules: `--ram-keep-gib`, `g_lend_keep`, spill gate 2e7db84b, small-card `pf_fused_override` fd59c9c3) goes to
`Model::load()` / `options.cpp`; the `units` argument for new K/V readers (two-pass QSA, layer-split DFlash2 taps);
`paged_engine.cpp` and strata-qwen4 lack `pen_from`, the stop bound, `--lookup-max-t` and DFlash2. The new engines end
on a failed step with a plain `ERR` line, not upstream's `ERR fatal GPU error: ...` and exit code 3, by which the server
counts restarts (at most 3 in 10 minutes); whether a lost GPU context fails their step is not tested. strata-ds41
needs no `--parallel` protocol (it runs several conversations a step over the request protocol, and the shared
`paged_engine.cpp` already reads prompts in turns between other conversations' steps); it lacks restore points and
the penalized verify.

**`memory-manager` merged `local` at 0.2.13.1 (4281d7a6) on 2026-11-09.** The loader hand ports are in `Model::load()`
and `options.cpp` (`--ram-keep-gib` reaches strata-qwen4's RAM pool; the spill walk, `g_lend_keep`, the compiled
geometry and DFlash2 loading are shared, DFlash2 and `--lookup-max-t` off in strata-qwen4; `apply_device_defaults(o,
paged)` skips the engine-owned Linux defaults for it). Two-pass QSA refuses `units` and the prompt path falls back.
One conversation's window in `paged_engine.cpp` stays at `kVerifyNarrowT` (8), since `DraftPolicy::kMaxT` is now 16.
The old DeepSeek engine's `--parallel` runs on `KvRows` (`swap_seq_state`); restore points sit beside
the three checkpoints (slot roles 3 and 4, as upstream's). strata-ds41 keeps `--batch`; PCIe lane, one-GPU decode,
recent slots and prompt-path slot borrowing stay off for it. Still open for the new engines: the
penalty window over the answer alone (strata-qwen4 counts the prompt too), `pen_from`, the stop bound, DFlash2,
`--lookup-max-t`, and the tail point's cost check (`TailCost`: the paged engine keeps every tail point).
