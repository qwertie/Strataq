# Carrying upstream changes over to this fork

This fork is reorganized ([REFACTOR_PLAN.md](REFACTOR_PLAN.md), [ARCHITECTURE.md](ARCHITECTURE.md)), so a change
accepted upstream ([Niko1221/Strata](https://github.com/Niko1221/Strata)) often touches files that have moved,
been merged with a copy, been split or been deleted here. This page says where each upstream path lives now, and how
to carry a change over.

## Where we are

- Upstream lives in a clone of its own beside this checkout, `../Strata`. Never fetch it into this repository or add a
  remote for it here: its commits and tags would mix with the fork's. If the clone doesn't exist, create it:
  `git clone --filter=blob:none https://github.com/Niko1221/Strata.git ../Strata` (it downloads old file versions only
  when they are needed).
- **Last upstream commit carried over: `504b1433`** (2026-11-09, version 0.2.13.1). Update this line whenever you
  finish a batch.

## Steps

1. `git -C ../Strata fetch`, then list what is new:
   `git -C ../Strata log --oneline --reverse 504b1433..origin/main` (use the commit from the line above). Work through
   it one upstream pull request at a time.
2. Decide: **carry over**, **skip** (with a reason), or **already done** (the fork has its own version). Record the
   decision in the [log](#log).
3. Try git first: `git -C ../Strata format-patch --binary --full-index -o <folder> <commit>^1..<commit>` writes the
   change as patch files (for a merge commit, one for each commit it merged; `<folder>` is an absolute path outside
   both checkouts), then `git am -3 <patch file>` applies one here. Git follows a file that was moved whole, because
   its content is unchanged. It cannot follow a file that was split, merged with a copy or moved into a renamed
   module; those hunks conflict or land in a deleted file. It also needs the old version of each file in this
   repository: when it says that blobs are missing, apply that patch by hand.
4. For each hunk git could not place, look up its old path in the [path map](#path-map) and apply it by hand
   where the code is now. The [special cases](#special-cases) cover changes with no file-for-file destination.
5. Run the checks in [DEVELOPING.md](DEVELOPING.md) and [REFACTOR_PLAN.md](REFACTOR_PLAN.md) that the change touches.
6. Commit with the upstream commit's hash and pull request in the message, and update the log and the "last commit"
   line above.

## Special cases

- **Upstream's Python programs.** Upstream's server, launcher, setup, downloads and tools are Python (`terminal/`,
  `setup.py`, `tools/*.py`; `serve/`, `strata_control/` and `strata_cli/` in its older layout). Strataq replaced them
  with the TypeScript app, which has no file-for-file counterpart. Find what the hunk does and carry the behavior
  over, if Strataq wants it, to the app's part that does that job ([ARCHITECTURE.md](ARCHITECTURE.md#the-apps-layers)):

  | Upstream's job | Here |
  |---|---|
  | the HTTP server and its OpenAI and Anthropic APIs | `app/src/server/` |
  | the engine client: starting the engine, its arguments and environment, the line protocol | `app/src/engine/` |
  | run configs | model configurations: `app/src/base/model-configs.ts`, `app/src/server/model-config-store.ts` |
  | the model catalog and downloads, engine downloads | `data/downloadable-models.json`, `app/src/downloads/` |
  | building a model's pack | `app/src/packs/` |
  | the web page | `app/src/ui/` |
  | chat templates, tool-call and reasoning parsing | `app/src/chat/` |
  | bench and A/B tools (`agent_turns_bench.py`), the answer-parity check (`test_model_parity.py`) | `app/scripts/` (`ab-engine.ts`, `model-parity.ts`) |

  Skip upstream's Mac, Intel and `--engine` paths in these programs. Record the decision in the [log](#log).
- **Changes with no destination.** This fork deleted the Mac engine (`metal/`), the Intel Arc engine (`sycl/`), the
  original Qwen3.8 engine (the `main()` of `src/program/generate.cpp`, `strata`), the old DeepSeek engine (the
  `serve` of `src/models/deepseekv41/ds4_main.cpp`, `strata-dsv41`) and Qwen3.8's control vectors (`cvec`,
  `load_control_vectors`, `--control-vector*`, `--cvec-*`, `STRATA_CVEC_FUSE`, `data/experimental-speed-projection`).
  Skip hunks for those, and record the skip in the [log](#log). A hunk in such a file can still fix code that the
  paged engines share: check the shared file the hunk calls into.
- **A change to code that this fork merged** (for example DeepSeek's own sampler header, replaced by the shared
  one): check whether the change also applies to the shared code; often the shared code already has it.
- **A change to the 14,800-line `main()` in `src/program/generate.cpp`**: that `main()` is deleted, but much of its
  code moved into libraries under `engine/src/common/` and `engine/src/models/qwen38/` that `strata-qwen4` uses.
  Find it by a function or log-message name from the hunk; if it is not there, the hunk has no destination.
  - The model loading (from `set_coupled_draft` to "session is up") is `Model::load` in
    `engine/src/models/qwen38/model.cpp`, cut into one phase function per section (a layer split's phases are in
    `model_split.cpp`). Its locals that the rest of `main()` used are `Model`'s members; those that one phase hands
    to a later one are `Model::LoadState`'s (`model_load.hpp`). What only that `main()` reached (`--serve`, the
    `--batch` slots and their `--batch-mtp` drafters, `--lookup-max-t`'s long windows) has no destination.
  - The command line (`usage`, the option loop, the per-device defaults, the process set-up before the first GPU
    call) is in `engine/src/models/qwen38/options.cpp`; the residency tables and the token graph are
    `Model::build_hit_tables`; the prompt path and verify windows are `Conversation`
    (`engine/src/models/qwen38/conversation.cpp`).
- **Model sizes (`kCompiledGeometry`, `-DSTRATA_GEOMETRY`).** Upstream compiles the engine for one model shape; this
  fork compiles every shape in `CompiledShapes` (`engine/include/strata/core/geometry.hpp`) into one program. In a
  hunk, a kernel that uses `kCompiledGeometry` becomes `template <class Shape>` with the same names declared from
  `Shape::g`, its launch becomes `kernel<Shape><<<...>>>` inside `core::with_kernel_shape`, and host code reads
  `get_kernel_geometry()` or the model's geometry. A new upstream shape header is a new shape type.

## Path map

Old paths are upstream's engine paths; upstream's Python programs are a [special case](#special-cases). Each refactor
commit that moves engine code updates its rows here. Rows are grouped by step; `{a,b}` lists several files of one
folder.

| Upstream path | Path here | Step | Status |
|---|---|---|---|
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
| `src/qwen35/`, `include/strata/qwen35/` | `engine/src/models/qwen36/`, `engine/include/strata/models/qwen36/` | A3 | done (deleted with `strata-q36` in December 2026) |
| `src/ngram/`, `src/plan/` and their headers | `engine/src/models/qwen38/{ngram,plan}/`, `engine/include/strata/models/qwen38/{ngram,plan}/` | A3 | done |
| the Qwen3.8-only files of `engine/src/core/` | `engine/src/models/qwen38/`, `engine/include/strata/models/qwen38/`: `{layer,session,mtp,verify,native_dense,native_head,dflash2}` (source and header), `dflash2_{parity,attn_bench,gemm_bench,small_bench}.cpp`, `dflash2_{bw,launch}_bench.cu`, the headers `{adapt_async_default,batch_rows,batch_telemetry,draft_cap}.hpp` and their tests | A3 | done |
| `engine/src/core/{device_main,load_main,concurrent_main,overlap_main}.cpp` | `engine/src/program/` | A3 | done |
| `include/strata/core/logit_bias.hpp`, `src/core/logit_bias_test.cpp` | `engine/include/strata/common/sample/`, `engine/src/common/sample/` | A3 | done |
| the other files of `engine/src/core/` (`arch_defaults`, `nv_defaults`, `weights`, `layout`, `coupled_draft`, `spec_prob`, `uma_cache`, `hit_hook` ...) | `uma_cache.hpp` (and its test) and `hit_hook.hpp`: `engine/include/strata/common/experts/`. `coupled_draft.hpp` and `spec_prob.hpp` (and their tests), the sampler's speculative modes: `engine/include/strata/common/kernels/`. What is still in `engine/src/core/` is decided in A5 or B3 (each is shared by several engines, or mixes model-neutral and Qwen3.8 code) | A5, B1, B3 | the expert and sampler headers done |
| `src/dsv41/ds4_os.hpp` | `engine/include/strata/base/platform/os.hpp`, namespace `strata::platform` (`os::x` is `platform::x`); its `wide` is `widen_utf8` | A4 | done |
| `src/dsv41/ds4_pool.hpp`, `src/kernels/cpu/pool.cpp`, `include/strata/kernels/cpu/pool.hpp` | kept apart: a shared pool made the code longer ([open issue](REFACTOR_PLAN.md#open-issues)) | A4 | not done |
| `include/strata/dsv41/sampler.hpp`, `src/dsv41/vendor/sampler.cu` | `engine/include/strata/models/deepseekv41/sampler.hpp`: its `SamplerParams` and `sample_tokens` are the shared ones (`engine/include/strata/common/kernels/sampler.hpp`). `engine/src/models/deepseekv41/vendor/sampler.cu` keeps the speculative draft and verify modes (`SpecList`, `sample_draft`, `sample_verify`; [open issue](REFACTOR_PLAN.md#open-issues)) | B2 | plain draw done |
| `include/strata/dsv41/sampler.hpp`'s penalty window (216252f0) | `engine/include/strata/common/kernels/sampler_penalties.cuh`, shared by the common sampler and DeepSeek's verify | B2 | done |
| the protocol code in `src/program/generate.cpp`, `src/qwen35/q36_engine.cu`, `src/dsv41/ds4_main.cpp` | `engine/src/common/serve/`: the command reader and status writer `Protocol` (`protocol.hpp`), and the request parsing in `request.hpp`. The paged engine runs on them; `generate.cpp`'s, `ds4_main.cpp`'s and Qwen3.6's loops were deleted with their engines | A5 | done |
| the session state of `src/qwen35/q36_engine.cu` (`alloc_session`, `copy_session`, the zeroing in `reset`, `sess_fixed_bytes` / `sess_cell_bytes`) | described as a `StateLayout` (`engine/include/strata/common/state/state_layout.hpp`; `Engine::describe_session`) and handled by its `alloc_state`, `copy_state`, `clear_fixed_state` and `bytes_for` | A5 | done (deleted with `strata-q36` in December 2026) |
| the running-state copies of `src/core/conversation_state.cpp` (`conversation_checkpoint_save`, `_restore`, `_copy`) | described as a `StateLayout` of fixed regions (`describe_running_state` in `engine/src/models/qwen38/conversation_state.cpp`) and copied with `copy_state` | A5 | running state done |
| the window choice of the two decode loops in `src/program/generate.cpp` (`--serve`, `--spec`): the MTP window, the suffix lookup window, the `--lookup-chain` tokens, their counts and the `DraftPolicy` updates | `strata::spec::WindowPlanner` (`engine/include/strata/common/spec/window_planner.hpp`) | A5 | done |
| DeepSeek's conversation slots (`src/dsv41/ds4_main.cpp`) | no destination: the old engine was deleted (D-1); strata-ds41 runs on the paged engine | A5 | moot |
| the generic parts of `engine/src/core/{expert_cache,expert_source}.cpp` | `engine/src/common/experts/`: the profile file (`read_expert_profile`, `rank_learned_profile`, `write_expert_profile`) is `expert_profile.{hpp,cpp}`; the RAM tier's arithmetic and host-memory readings are `ram_tier.{hpp,cpp}`. `ExpertCache` and the expert sources, which call the CUDA runtime directly, are still in `engine/src/core/` | A5 | profile and RAM tier done |
| `src/kernels/`, `include/strata/kernels/` | split. Every file not in the rows below: `engine/src/common/kernels/`, `engine/include/strata/common/kernels/`, in the same subfolder (`cpu/`, `cuda/`) | B1 | done |
| `engine/src/kernels/cuda/{fused_gdn,native_moe,native_router}.cu`, `engine/include/strata/kernels/{fused_gdn,native_moe,native_router}.hpp`, `engine/src/kernels/{native_multi_parity.cpp,route_resident_parity.cu}` | `engine/src/models/common/kernels/`, `engine/include/strata/models/common/kernels/` (Qwen3.6 and Qwen3.8 use them) | B1 | done |
| `engine/src/kernels/cuda/{dflash2,fused_gr,gdn,gr,kv_q4,kv_q8,kv_stream,native_flash_attn,native_gdn,native_gdn_preprocess,native_gr_norm,native_gr_postops,native_ple_postops,native_qsa,native_qsa_indexer,native_qsa_score,native_rope,ple,qsa,qsa_decode_attn,qsa_prompt_attn,qsa_scores_gfx1100_test,qsa_select,route_prior,s2_expert_grouped,shared_expert,verify_kernels}.cu`, the headers of the same names and `{fuse_decode,ngram}.hpp` in `include/strata/kernels/`, `engine/src/kernels/{ngram.cpp,ple_oracle_vectors.inc,qsa_oracle_vectors.inc}` and the tests and benches of these kernels in `src/kernels/` | `engine/src/models/qwen38/kernels/`, `engine/include/strata/models/qwen38/kernels/`: Qwen3.8's own layers (QSA, gated residual, GDN, PLE, the verify window) or compiled for its shapes | B1 | done |
| upstream's `engine/include/strata/kernels/qsa_two_pass{,_status}.hpp`, `engine/src/kernels/{gr_v3_screen,mmvf_unr_hash,qsa_two_pass_parity}.cpp`, `src/prefill/qsa_nr_parity.cu` | `engine/include/strata/models/qwen38/kernels/`, `engine/src/models/qwen38/kernels/`, `engine/src/models/qwen38/prefill/` | B1 | done |
| `src/kernels/cuda/s26_tsum.cuh`, `src/prefill/wmma_gemm.h` | `engine/include/strata/common/kernels/s26_tsum.cuh`, `engine/include/strata/common/kernels/prefill/wmma_gemm.h` | B1 | done |
| `src/prefill/`, `include/strata/prefill/` | split. Every file not in the row below: `engine/src/common/kernels/prefill/`, `engine/include/strata/common/kernels/prefill/` | B1 | done |
| `engine/src/prefill/{prefill.cpp,kernels.cu,gdn_chunk.cu,mmq_resident_sort.hpp,gdn_rec_parity.cu,gr_upmix_parity.cu,warm_policy_test.cpp}`, `engine/include/strata/prefill/{prefill,kernels,gdn_chunk,share_rules,warm_policy}.hpp` | `engine/src/models/qwen38/prefill/`, `engine/include/strata/models/qwen38/prefill/`: Qwen3.8's prompt path | B1 | done |
| upstream's `engine/include/strata/prefill/{mmq_ids_margin,moe_iq4_w4a8,pf_fused_override}.hpp` | `engine/include/strata/common/kernels/prefill/` | B1 | done |
| `engine/src/dsv41/{ds4_iq,ds4_gguf,ds4_tq}*` | kept in `engine/src/models/deepseekv41/`: not copies of the shared quant kernels ([open issue](REFACTOR_PLAN.md#open-issues)). `ds4_iq_cpu.cpp` only chooses between `ds4_tq_cpu.cpp` and `ds4_gg_cpu.cpp` | B2 | kept |
| `engine/src/core/{peer_experts,remote_experts}.cpp` | kept in `engine/src/core/`: they use the shared S2 expert backend in `engine/src/models/common/kernels/`, which `engine/src/common/` must not include, and call the CUDA runtime directly. `PeerExperts` switches devices with `OnDevice` (`engine/include/strata/base/gpu/on_device.hpp`) | B3 | kept |
| the model loading in `main()` of `src/program/generate.cpp`, its `Options` struct and the helpers only that part used | `strata::qwen38::Model::load` in `engine/src/models/qwen38/model.cpp` ([special cases](#special-cases)); `Options`: `engine/include/strata/models/qwen38/options.hpp` | M2c | done |
| in `main()`: the option loop, `usage`, `parse_i64_list`, the per-device defaults, the set-up before the first GPU call, `launch_blocking`, `prime_hw_queues` | `engine/src/models/qwen38/options.cpp`: `parse_options`, `print_usage`, `parse_i64_list`, `apply_device_defaults`, `prepare_process`, `is_launch_blocking`, `prime_gpu_queues` | M2c2 | done |
| in `main()`: the residency tables and the token graph, the verify windows' `VerifyHits`, `share_default_ok` | `Model::build_hit_tables`, `Model::put_residency`, `Model::get_verify_hits`, `Model::is_cpu_share_default_ok` and `Model::arm_prompt_cpu_share` | M2c2 | done |
| in `main()`: the CLI run's `Prefill`, the spec loop's `Verifier` and the request sampling | `Conversation` (`init_prompt`, `init_decode`, `read_prompt`, `run_window`) and `get_sampler_params` in `engine/src/models/qwen38/conversation.cpp` | M2c2 | done |
| `include/strata/program/logits_selection.hpp` (namespace `strata::program::logits_selection`) | `engine/include/strata/models/qwen38/logits_selection.hpp` (namespace `strata::qwen38::logits_selection`) | M2c2 | done |
| `engine/include/strata/program/{split_rules,batch_groups}.hpp` and their tests | `split_rules`: `engine/include/strata/common/experts/split_rules.hpp` (the shared layer-split planner uses it; namespace unchanged). `batch_groups` was deleted with the old engine's `--batch` slots: drop upstream changes to it | M2c, M8 | done |
| files upstream added after 4b9e05a2, Qwen3.8's own: `engine/include/strata/core/{ple_residency,window_evict}.hpp`, `engine/include/strata/kernels/{qsa_pattn,window_start}.hpp`, `engine/include/strata/prefill/{copy_events,gdn_probe,kva,kva_floor,moe_ws}.hpp`, `src/kernels/cuda/qsa_pattn.cu`, `engine/src/prefill/{gdn_harness.cu,gdn_tc.cuh,gdn_wmma12.inc,moe_ws*.cu,moe_ws.cuh}`, and their tests | `engine/include/strata/models/qwen38/` (`kernels/`, `prefill/`), `engine/src/models/qwen38/` (`kernels/`, `prefill/`) | merge of c62d5e3a | done |
| files upstream added after 4b9e05a2, shared: `engine/include/strata/core/{auto_cache,gated_proposal,spec_proposal,expert_nibble}.hpp`, `include/strata/kernels/window_limits.hpp`, `include/strata/platform/cpu_relax.hpp`, `src/kernels/cuda/nib_gu_proto.cuh`, `engine/src/kernels/cpu/{portable.cpp,…}` | `auto_cache`: `common/experts/`; `gated_proposal`: `common/spec/`; `spec_proposal`, `expert_nibble`, `window_limits`, `nib_gu_proto.cuh`, the CPU files: `common/kernels/`; `cpu_relax`: `base/platform/`. `engine/include/strata/core/defaults_026.hpp` stays beside `arch_defaults` | merge of c62d5e3a | done |
| `include/strata/qwen35/sampling.hpp` | `engine/include/strata/models/qwen36/sampling.hpp` (its `apply_penalties` takes `serve::Sampling`) | merge of c62d5e3a | done (deleted with `strata-q36` in December 2026) |
| `engine/include/strata/program/{stage_reserve,adapt_decay}.hpp`, `src/program/adapt_decay_test.cpp` | `stage_reserve`: `engine/include/strata/models/qwen38/`; `adapt_decay`: `engine/include/strata/models/common/`, `engine/src/models/common/` | M | done |
| `include/strata/program/gpu_report.hpp` | `engine/include/strata/base/gpu/gpu_report.hpp` | M | done |
| `include/strata/program/split_walk.hpp` | `engine/include/strata/common/experts/split_walk.hpp` | M | done |
| upstream's `engine/src/core/dflash2_{q4_parity,ring_test}.cpp` | `engine/src/models/qwen38/` | A3 | done |
| upstream's CMake split by backend (`engine/cmake/backends/*.cmake`, `engine/cmake/strata_gpu_engine.cmake`, 8b166770) | the same files, with the fork's source paths | - | done |
| the expert arena's RAM rules in upstream's `include/strata/core/ple_residency.hpp` (`arena_ram_verdict`, `--ram-keep-gib`, from #4846 on) | `--ram-keep-gib`: `engine/include/strata/common/experts/ram_keep.hpp`. `arena_ram_verdict` is gone | M | done |
| the chunked prompt path's room in `src/dsv41/ds4_model.cu` (`Impl::alloc_chunks`, `finish_load`) | the same files: `Impl::lay_prompt` lays the buffers out, and `lay_out_prompt` lays them out in what the paged engine lends strata-ds41 for each prompt (`PagedEngine::lend_prompt_buffers` in `engine/src/common/serve/paged_engine.cpp`, shared with strata-qwen4) | M | done |
| the fatal GPU error end (e1b27d54, #4350): `exit_gpu_fatal`, `exit_if_gpu_fatal` in `src/program/generate.cpp`; `gpu_fatal_text`, `die_gpu_fatal` in `src/dsv41/ds4_main.cpp` | `engine/include/strata/common/serve/gpu_fatal.hpp`: `exit_gpu_fatal`, `exit_if_gpu_fatal` (with the setting `inject-fatal`), `print_error_or_exit` for the paged engine; the error texts and the sticky-error check are `is_context_lost_error`, `get_lost_context_error` in `engine/include/strata/base/gpu/runtime.hpp` | M | done |
| `src/dsv41/ds4_marks.hpp` (restore points: `latest_point`, `mark_plan`, `mark_victim`, `TailCost`, `kMarksMax`) and `tests/dsv41/marks_test.cpp` | `engine/include/strata/common/state/restore_points.hpp`, namespace `strata::core` (adds `kMarkGap` and `get_restore_point_cap`), and `engine/src/common/state/restore_points_test.cpp`. The paged engine plans with it (`PagedEngine::plan_restore_points`; the models keep each point with `PagedModel::keep_restore_point`). strata-qwen4's points join its checkpoint chain, whose retention stays `checkpoint_retention.hpp`'s; strata-ds41's are `Model::mark` | M | done |
| `src/dsv41/ds4_main.cpp`'s GEN keys `marks=`, `tail=`, `shared=`, `pin=` | `read_restore_point_key` and `RestorePointRequest` in `engine/include/strata/common/serve/request.hpp`, read by the paged engine's RUN. Strataq's server does not send these keys (no `marks=` in `app/src/`) | M | done |
| `set_penalties(Model&, const Req&)` in `src/dsv41/ds4_main.cpp` | `strata::ds4::Model::set_penalties(const serve::Sampling&)` | M | done |
| `src/dsv41/ds4_model.cu` (`struct Model::Impl` and the helpers before it) | `engine/src/models/deepseekv41/`: `ds4_model_impl.hpp` (the helpers' structs in `strata::ds4::detail`, `Model::Impl` with its members, its declarations and its small helpers), and its methods by job: `ds4_load.cu`, `ds4_prefill.cu`, `ds4_verify.cu`, `ds4_cpu_lane.cu`, `ds4_dspark.cu`, `ds4_engram.cu`, `ds4_vision_tower.cu`, `ds4_checkpoints.cu`, `ds4_model.cu` (the README lists which holds what). A hunk inside an `Impl` method goes to that method's definition, a new method's declaration to the header | D-2 | done |

## Log

Two batches were carried over, each as one merge commit on `local` (too many commits to cherry-pick): upstream
`4b9e05a2..c62d5e3a` (0.2.7 to 0.2.9, 733 commits) and `c62d5e3a..504b1433` (0.2.9 to 0.2.13.1, 1,231 commits). The
`memory-manager` branch then merged each (`debc4619` and `4281d7a6`, 2026-11-09) and ported by hand what landed in
the old Qwen3.8 engine's loader and K/V readers. Upstream's Python changes of both batches went into the Python
programs, which `app/` has since replaced.

Decisions that still explain the code:

| Upstream | Decision | Here | Notes |
|---|---|---|---|
| f4612b1a (#3416) gated proposals | carry over | `strata::spec::WindowPlanner` | not in the planner: it chooses lookups before the drafter draws, so they need no gated root |
| 0f7224d1, ca378670 checkpoint opt-ins (`STRATA_CKPT_ASYNC`, `VRAM_SLOTS`, `GATHER`) | carry over | `engine/src/models/qwen38/conversation_state.cpp` | the sync path stays one `copy_running_state`; the async and gather paths are upstream's |
| 6c01f85a (#3911), 31c3a16f (#4590) Qwen3.6 penalties | carry over | `engine/include/strata/models/qwen36/sampling.hpp` | over `serve::Sampling` (deleted with `strata-q36` in December 2026) |
| af7759b6 compiled geometry (`STRATA_GEOMETRY`) | carry over | `CompiledShapes` ([special cases](#special-cases)) | |
| 216252f0 penalized DeepSeek verify | carry over | `vendor/sampler.cu`, `sampler_penalties.cuh` | |
| a280f5bb `ds4_iq_cpu.cpp` (IQ1_S CPU rows) | skip | | not compiled upstream either |
| SYCL `prefill/{moe_fused,moe_fused_iq,moe_mmq}.dp.cpp` | skip | | never built upstream; `sycl/` is deleted here |
| `src/split/` (the all-cards split engine), `engine/third_party/strata-ggml/` | carry over | where upstream put them | |
| Qwen4-35B-A3B, out of order: 89561aaaf, 3e862df6e, 8edd10483, c3fefe0ca, 355b7629c, 2ac61e992, b1d001a2d, c1b6a2cb8f | carry over, our way | the `Qwen4_35B` shape in `strata-qwen4`; `gguf_reader.hpp`, `family_layout.hpp`, `prefill/kernels.cu`; `app/src/packs/`, `app/src/chat/tokenizer.ts` | the merged tensors are split as views by both GGUF readers instead of by `qwen4_split_gguf.py`; `qsa_pattn`'s G is not ported (its score kernel is written for G = 12; Qwen4 takes the general path); `mtp_qwen4_rt.py` not ported: `app/src/packs/drafter-pack.ts` makes the drafter folder from the GGUF's `blk.40` |

**Upstream features the paged engines still lack** (listed 2026-11-09; `pen_from` confirmed absent from `engine/`,
the others not checked since): the penalty window over the answer alone (strata-qwen4 counts the prompt too),
`pen_from`, the serve stop bound (243fdb21), DFlash2 and `--lookup-max-t` in strata-qwen4. Worth trying in
strata-qwen4 later: upstream's `wait_for_ram` before sizing its RAM pool (b82d1d45; not in Strataq's engine).
