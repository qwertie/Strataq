# Engine settings

<!-- Generated from data/settings-register.json by tools/settings_register.py --docs. Do not edit by hand; change the register. -->

The engine reads its settings from environment variables whose names start with `STRATA_` (DeepSeek's own: `DS4_`). The
Terminal and the app choose what your hardware needs, so most people never set one. This page lists the ones meant for people: switches that are off until you
turn them on, and switches that take a newer default back to the earlier behaviour. The other settings are for measuring and
debugging and are kept in `data/settings-register.json`.

A number or a word is set like any environment variable, for example `STRATA_KVA=1`. In the Terminal, `strata launch --set NAME=value`
puts it in the model's run configuration.

A switch is on with `1` or `Y` and off with `0` or `N`. A number is only the number. The engine ignores any other
value: it says so once when it starts reading the setting and keeps the default. At start it also lists any
`STRATA_` or `DS4_` variable that no Strata program reads, such as a misspelt name.

## Switches you can turn on (203)

Off unless you set them. The last column says where each one is described.

| Setting | Value | Applies to | Described in |
|---|---|---|---|
| `STRATA_AMD_COMMUNITY_TUNING` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_ARENA_FALLBACK_RESIDENT` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_ARENA_MMAP` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_ARENA_PIN_GIB` | number | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [BATCHING.md](BATCHING.md), [DETAILS.md](DETAILS.md) |
| `STRATA_ARENA_RAM_WAIT_S` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_ARGMAX_MULTI` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_ARGMAX_ROWS_SM70` | on / off | NVIDIA | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_ATTN_PRE75` | on / off | NVIDIA and AMD | [NVIDIA_V100.md](NVIDIA_V100.md), [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_AUX_CPUS` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_AUX_STAGER` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_BATCH_MTP` | on / off | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_CKPT_ASYNC` | on / off | NVIDIA | [DETAILS.md](DETAILS.md), [UPSTREAM_PORTING.md](UPSTREAM_PORTING.md) |
| `STRATA_CKPT_VRAM_SLOTS` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_COLD_OVERLAP` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [release-notes-0.2.0.md](release-notes-0.2.0.md) |
| `STRATA_COLD_TRACE` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_COPY_HIP_PRIO` | on / off | NVIDIA and AMD | - |
| `STRATA_DBG_GDN` | on / off | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_DENSE_F32` | on / off | NVIDIA | [COMMUNITY_BENCHMARKS.md](COMMUNITY_BENCHMARKS.md), [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_DENSE_MMQ` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md) |
| `STRATA_DEQUANT_SIDE` | on / off | NVIDIA | [DETAILS.md](DETAILS.md) |
| `STRATA_DMA_BATCH` | number | NVIDIA and AMD | [BATCHED_DMA.md](BATCHED_DMA.md), [DETAILS.md](DETAILS.md) |
| `STRATA_DOWN_WS` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_DUMP_MOE_INPUT` | text | NVIDIA and AMD | [NVFP4.md](NVFP4.md) |
| `STRATA_EMBED_VRAM` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_EXCHANGE_ROTATE` | on / off | NVIDIA and AMD, CPU | [DETAILS.md](DETAILS.md), [EXCHANGE_ROTATION.md](EXCHANGE_ROTATION.md) |
| `STRATA_EXPDEC_MINB` | number | NVIDIA and AMD | [EXPERTDEC.md](EXPERTDEC.md) |
| `STRATA_EXPDEC_MINBLK` | number | NVIDIA and AMD | [EXPERTDEC.md](EXPERTDEC.md) |
| `STRATA_EXPDEC_RB` | number | NVIDIA and AMD | [EXPERTDEC.md](EXPERTDEC.md) |
| `STRATA_EXPERT_NIBBLE` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md), [UPSTREAM_PORTING.md](UPSTREAM_PORTING.md) |
| `STRATA_EXPERT_NIBBLE_FMTS` | text | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_EXPERT_NIBBLE_RECHECK` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_EXPERT_NIBBLE_SKIP` | text | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_EXPERT_V2K` | on / off | NVIDIA and AMD | [QUANTS.md](QUANTS.md), [QWEN36.md](QWEN36.md) |
| `STRATA_EXP_MODE` | number | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [NVIDIA_V100.md](NVIDIA_V100.md), [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_F16_RANGE` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_FETCH_THREADS` | number | NVIDIA and AMD | [UNSLOTH_Q4.md](UNSLOTH_Q4.md) |
| `STRATA_FILE_CACHE_OLD_RULE` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_FILE_RELEASE` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_FILL_AHEAD` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_FS_SLOTS` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md), [DETAILS.md](DETAILS.md), [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_GDN_CHUNK` | number | NVIDIA | [GDN_CONTRACT.md](GDN_CONTRACT.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_GDN_PIPELINE` | on / off | NVIDIA and AMD | [GDN_CONTRACT.md](GDN_CONTRACT.md) |
| `STRATA_GDN_REC_HEADS` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_GFX12_CHUNK` | text | AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_GFX12_RING` | on / off | AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_GFX906_ATTN_QUERY_SWIZZLE` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_GFX906_ATTN_REDUCE12` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_GRAPH_PRIO` | on / off | NVIDIA | [DETAILS.md](DETAILS.md) |
| `STRATA_GR_DOWN_TG` | number | NVIDIA | [DETAILS.md](DETAILS.md) |
| `STRATA_GR_SPLIT` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_HANDOFF_PIPE` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_HC_PERSIST` | number | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_HC_REQ8` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_HEAD_HOST` | on / off | NVIDIA and AMD | - |
| `STRATA_HIPBLASLT_TUNING` | text | AMD | [AMD_HIP.md](AMD_HIP.md), [AMD_HIP_PERFORMANCE.md](AMD_HIP_PERFORMANCE.md), [RADEON_780M.md](RADEON_780M.md) |
| `STRATA_HIPBLASLT_VERBOSE` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_HIP_PROMPT_F16` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_HIP_ROUTER_OLD` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_HIP_WMMA_MIN_Q` | number | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_HOST_CORE` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_IO_PF_AHEAD` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_IO_PF_GATE` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [release-notes-0.2.0.md](release-notes-0.2.0.md) |
| `STRATA_IO_PF_GATE_LO` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_IO_PF_GATE_USEFUL` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_IO_PF_STAGE` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_IO_PF_THREADS` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_IO_PREFETCH` | on / off | NVIDIA and AMD | [BATCHING.md](BATCHING.md), [DETAILS.md](DETAILS.md), [RADEON_780M.md](RADEON_780M.md) |
| `STRATA_IO_PREFETCH_DEPTH` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_IQ3S_MT1` | on / off | CPU | [DETAILS.md](DETAILS.md) |
| `STRATA_IQ4_W4A8` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_IQ512_FUSED_MAX` | number | CPU | - |
| `STRATA_IQ_STAGE_GRID` | on / off | NVIDIA and AMD | [GYRO.md](GYRO.md), [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_IQ_STAGE_TABLES` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_KVA` | on / off | NVIDIA and AMD | [KVA.md](KVA.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_KVA_ANY_MODEL` | on / off | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_CAPTURE` | text | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_CAPTURE_FP32` | on / off | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_GDN_NORM` | on / off | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_MIN_PROMPT` | number | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_MODE` | text | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_ONLY` | text | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_ORACLE` | text | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_SKIP` | text | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_SUFFIX` | number | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KV_GROW` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_KV_HOST_DMA` | on / off | AMD | [TROUBLESHOOTING.md](TROUBLESHOOTING.md) |
| `STRATA_KV_HOST_REGISTER` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_KV_PREFETCH` | on / off | NVIDIA and AMD | [KV_PREFETCH.md](KV_PREFETCH.md) |
| `STRATA_KV_ROT` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [SPLIT_SERVE.md](SPLIT_SERVE.md) |
| `STRATA_LM_HIP` | on / off | AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_LOGITS_DUMP` | text | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_LOGPOS_TOPK` | number | NVIDIA and AMD | [QUANTS.md](QUANTS.md), [UNSLOTH_Q4.md](UNSLOTH_Q4.md) |
| `STRATA_MEMORY_LIMIT_MIB` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_MMQ_DIRECT` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md), [DETAILS.md](DETAILS.md), [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_MMQ_GROUP_SORT` | on / off | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_MMQ_WS` | number | NVIDIA | [OLDER_GPUS.md](OLDER_GPUS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_MMVQ_IL_89` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [MMVQ_IL_TABLE.md](MMVQ_IL_TABLE.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_MMVQ_IL_PF` | number | NVIDIA | [DETAILS.md](DETAILS.md), [MMVQ_IL_TABLE.md](MMVQ_IL_TABLE.md) |
| `STRATA_MMVQ_IL_ROWS` | text | NVIDIA | [MMVQ_IL_TABLE.md](MMVQ_IL_TABLE.md) |
| `STRATA_MTP_Q8_SM60` | on / off | NVIDIA and AMD | [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_NIB_GU_PROTO` | number | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_NO_ARENA_THP` | on / off | NVIDIA and AMD | [TROUBLESHOOTING.md](TROUBLESHOOTING.md) |
| `STRATA_NO_AVXVNNI` | on / off | CPU | [DETAILS.md](DETAILS.md) |
| `STRATA_NO_TQ_KERNELS` | on / off | CPU | [GYRO.md](GYRO.md) |
| `STRATA_OWNED_PRICE` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PARK_ASYNC` | on / off | NVIDIA | [DETAILS.md](DETAILS.md) |
| `STRATA_PARK_TRACE` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PARK_VRAM_MIB` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PARTIAL_PIN` | on / off | NVIDIA and AMD | [REFACTOR_PLAN.md](REFACTOR_PLAN.md), [UNSLOTH_Q4.md](UNSLOTH_Q4.md) |
| `STRATA_PARTIAL_PIN_GIB` | number | NVIDIA and AMD | [UNSLOTH_Q4.md](UNSLOTH_Q4.md) |
| `STRATA_PATTN_SM60` | number | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_PA_V2T` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PCIE_AUTO_CANON` | on / off | NVIDIA | - |
| `STRATA_PCIE_FRAC_DEFAULT` | text | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md) |
| `STRATA_PCIE_MIN1` | on / off | NVIDIA and AMD | - |
| `STRATA_PEER_NO_P2P` | on / off | NVIDIA and AMD | [REFACTOR_PLAN.md](REFACTOR_PLAN.md), [SECOND_GPU.md](SECOND_GPU.md) |
| `STRATA_PENALTY_PROMPT` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_BATCH` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_FUSED_F16` | on / off | NVIDIA | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_FUSED_IQ2S` | on / off | NVIDIA and AMD | - |
| `STRATA_PF_FUSED_KQ` | on / off | NVIDIA and AMD | [QUANTS.md](QUANTS.md), [STRIX_HALO.md](STRIX_HALO.md) |
| `STRATA_PF_FUSED_NATIVE` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md) |
| `STRATA_PF_FUSED_NT` | number | NVIDIA | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_FUSED_Q2N` | on / off | NVIDIA | [DETAILS.md](DETAILS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_PF_FUSED_SM75` | on / off | NVIDIA | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_FUSED_WS` | on / off | NVIDIA | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_GROUP_SCRATCH` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_HC_REGION` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_PEER_CPU` | on / off | NVIDIA and AMD | - |
| `STRATA_PF_SWITCH_MIN_T` | number | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [STRIX_HALO.md](STRIX_HALO.md) |
| `STRATA_PF_WMMA` | on / off | NVIDIA | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_PF_WMMA2` | on / off | NVIDIA | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_PIN_BY_NEED` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [DOCKER.md](DOCKER.md), [TERMINAL_LAUNCH.md](TERMINAL_LAUNCH.md) |
| `STRATA_PIN_GUARD` | number | NVIDIA and AMD | [REFACTOR_PLAN.md](REFACTOR_PLAN.md), [TROUBLESHOOTING.md](TROUBLESHOOTING.md) |
| `STRATA_PIN_RESERVE_GIB` | number | NVIDIA and AMD | [TROUBLESHOOTING.md](TROUBLESHOOTING.md) |
| `STRATA_PIPED_CONCURRENT` | on / off | NVIDIA | [AMD_HIP.md](AMD_HIP.md), [BATCHING.md](BATCHING.md) |
| `STRATA_PIPED_CONCURRENT_PRIO` | on / off | NVIDIA | [BATCHING.md](BATCHING.md) |
| `STRATA_PIPED_MTP` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md), [release-notes-0.2.7.md](release-notes-0.2.7.md), [UPSTREAM_PORTING.md](UPSTREAM_PORTING.md) |
| `STRATA_PIPELINE_AUTO` | on / off | NVIDIA and AMD | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_PLE_COMPACT` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PLE_COPY_STREAM` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_POOL_CORES` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_PREFILL_AUTO_MAX` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_BORROW` | on / off | NVIDIA, AMD | [STRIX_HALO.md](STRIX_HALO.md), [STRIX_HALO_WINDOWS.md](STRIX_HALO_WINDOWS.md) |
| `STRATA_PREFILL_CPU_SHARE_MAX` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_HELP` | on / off | NVIDIA and AMD | [BATCHING.md](BATCHING.md), [GYRO.md](GYRO.md), [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_PREFILL_HELP_FRAC` | number | NVIDIA and AMD | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_PREFILL_ISSUER` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_LAYER_MAJOR` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_PREFILL_MMQ` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [AMD_HIP_PERFORMANCE.md](AMD_HIP_PERFORMANCE.md), [GYRO.md](GYRO.md) |
| `STRATA_PREFILL_PIPE` | number | NVIDIA and AMD | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_PREFILL_ROUTED_STREAM` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_ROUTED_STREAM_DEPTH` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_STREAM_MIN` | number | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [STRIX_HALO.md](STRIX_HALO.md) |
| `STRATA_PRIMARY_DEVICE` | number | NVIDIA and AMD | [SECOND_GPU.md](SECOND_GPU.md) |
| `STRATA_PROMPT_ATTN_IMMA` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PW_WITH_BATCH` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_Q2_BITPLANE` | on / off | CPU | [DETAILS.md](DETAILS.md) |
| `STRATA_Q36_FIXED_SLOTS` | on / off | NVIDIA and AMD | [QWEN36.md](QWEN36.md) |
| `STRATA_Q36_READ_WINDOWS` | number | NVIDIA and AMD | [QWEN36.md](QWEN36.md) |
| `STRATA_Q36_VERIFY` | on / off | NVIDIA and AMD | [QWEN36.md](QWEN36.md) |
| `STRATA_Q8_GATHER_WIDE` | on / off | NVIDIA | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_Q8_SM60` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_QSA_CLUSTER` | on / off | NVIDIA | [DETAILS.md](DETAILS.md) |
| `STRATA_QSA_SPLIT_ATTN` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_RAM_KEEP_GIB` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_RDNA2_SGEMM` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RESIDENT_HEADROOM_GIB` | number | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md), [TROUBLESHOOTING.md](TROUBLESHOOTING.md) |
| `STRATA_ROCBLAS_TUNING` | text | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_ROCBLAS_VERBOSE` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_ROUTE_PER_TOKEN` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_ROUTE_PRIOR` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [release-notes-0.2.0.md](release-notes-0.2.0.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_ROUTE_RESIDENT` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SCORES_HALVE` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SCORES_THREAD_TRACE` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_SELECT_LONG` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_SELECT_LONG_AT` | number | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_SELECT_SIMT` | number | NVIDIA, AMD | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md), [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_SELECT_TWO_PASS_CHECK` | on / off | NVIDIA | [DETAILS.md](DETAILS.md) |
| `STRATA_SELECT_TWO_PASS_MIN` | number | NVIDIA | [DETAILS.md](DETAILS.md) |
| `STRATA_SM120_PERF` | on / off | NVIDIA | [DETAILS.md](DETAILS.md) |
| `STRATA_SM121_PERF` | on / off | NVIDIA | [DGX_SPARK_LINUX.md](DGX_SPARK_LINUX.md) |
| `STRATA_SM70_TABLE` | on / off | NVIDIA | [COMMUNITY_BENCHMARKS.md](COMMUNITY_BENCHMARKS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_SM75_PERF` | on / off | NVIDIA | [DETAILS.md](DETAILS.md) |
| `STRATA_SPEC_COUPLED` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SPEC_GUMBEL` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SPEC_MIN_TEMP` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SPEC_PROB` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [REFACTOR_PLAN.md](REFACTOR_PLAN.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_SPEC_PROB_GATE` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SPLIT_UNIFORM` | on / off | NVIDIA and AMD | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_SPLIT_WAIT_MS` | number | NVIDIA and AMD | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_STAGER_SLEEP` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_STAGER_SSD` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_STAGE_PIN` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_TOPK_MULTI` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_TOPK_OLD` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_TQ_ISA` | text | CPU | [GYRO.md](GYRO.md) |
| `STRATA_UMA_HEADROOM_GIB` | number | NVIDIA and AMD | [DGX_SPARK_LINUX.md](DGX_SPARK_LINUX.md), [STRIX_HALO.md](STRIX_HALO.md) |
| `STRATA_UNBUFFERED_LOAD` | on / off | NVIDIA and AMD | [QUANTS.md](QUANTS.md), [TROUBLESHOOTING.md](TROUBLESHOOTING.md) |
| `STRATA_VERIFY_EARLY_PLE_FLAG` | number | NVIDIA and AMD | [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_VRAM_FREE` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md), [UPSTREAM_PORTING.md](UPSTREAM_PORTING.md) |
| `STRATA_WDDM_BUDGET` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_WS_FAST` | number | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |

## Switches that go back to earlier behaviour (54)

These behaviours are on by default. Setting the switch returns the earlier behaviour; the notes in the register say which
version made it the default.

| Setting | Value | Applies to | Named in the engine since | Described in |
|---|---|---|---|---|
| `DS4_ATTN_SLAB` | number | NVIDIA and AMD | v0.2.7 | - |
| `DS4_DEFAULTS` | text | NVIDIA and AMD | v0.2.7 | [release-notes-0.2.7.md](release-notes-0.2.7.md), [STRIX_HALO.md](STRIX_HALO.md), [STRIX_HALO_WINDOWS.md](STRIX_HALO_WINDOWS.md) |
| `DS4_FAST_ATTN` | on / off | NVIDIA and AMD | v0.2.7 | - |
| `STRATA_ATTN_V3` | on / off | NVIDIA | v0.1.45 | [DETAILS.md](DETAILS.md) |
| `STRATA_BATCH_GROUPS_NV_SERIAL` | text | NVIDIA | v0.2.1 | [BATCHING.md](BATCHING.md), [release-notes-0.2.1.md](release-notes-0.2.1.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_BATCH_MTP_SERIAL` | on / off | NVIDIA and AMD | v0.1.43.1 | [BATCHING.md](BATCHING.md) |
| `STRATA_DEFAULTS` | text | NVIDIA and AMD | v0.2.7 | [BATCHING.md](BATCHING.md), [DETAILS.md](DETAILS.md), [DGX_SPARK_LINUX.md](DGX_SPARK_LINUX.md) |
| `STRATA_DEQUANT_WIDE` | on / off | NVIDIA and AMD | v0.1.44 | [DETAILS.md](DETAILS.md), [OLDER_GPUS.md](OLDER_GPUS.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_FILE_TIER_IDLE` | on / off | NVIDIA and AMD | v0.2.12 | [DETAILS.md](DETAILS.md) |
| `STRATA_GFX1151_CHUNK` | on / off | AMD | v0.2.3 | [release-notes-0.2.3.md](release-notes-0.2.3.md), [STRIX_HALO.md](STRIX_HALO.md), [STRIX_HALO_WINDOWS.md](STRIX_HALO_WINDOWS.md) |
| `STRATA_GFX1151_DEFAULTS` | on / off | NVIDIA and AMD | v0.1.40 | [STRIX_HALO.md](STRIX_HALO.md), [STRIX_HALO_WINDOWS.md](STRIX_HALO_WINDOWS.md) |
| `STRATA_GFX12_DEFAULTS` | on / off | NVIDIA and AMD | v0.1.42 | [DETAILS.md](DETAILS.md) |
| `STRATA_GR_V3` | on / off | NVIDIA and AMD | v0.1.31 | [DETAILS.md](DETAILS.md) |
| `STRATA_HC_Q8_ALL_STAGES` | on / off | NVIDIA and AMD | v0.2.12 | - |
| `STRATA_HIP_QUEUE_PRIME` | text | NVIDIA and AMD | v0.2.1 | [AMD_HIP.md](AMD_HIP.md), [release-notes-0.2.1.md](release-notes-0.2.1.md), [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_IGPU_DEFAULTS` | on / off | NVIDIA and AMD | v0.2.1 | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_IGPU_PROMPT_SET` | on / off | NVIDIA and AMD | v0.2.1 | [AMD_HIP.md](AMD_HIP.md), [RADEON_780M.md](RADEON_780M.md), [release-notes-0.2.1.md](release-notes-0.2.1.md) |
| `STRATA_IL_PAD` | number | NVIDIA | v0.2.10 | - |
| `STRATA_IQ_MT_MIN` | number | CPU | v0.1.30 | [BATCHING.md](BATCHING.md), [DETAILS.md](DETAILS.md), [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_KEEP_MAPPING` | on / off | NVIDIA and AMD | v0.1.41 | - |
| `STRATA_MMVQ_IL` | on / off | NVIDIA and AMD | v0.1.40.2 | [MMVQ_IL_TABLE.md](MMVQ_IL_TABLE.md), [NVIDIA_V100.md](NVIDIA_V100.md), [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_MMVQ_IL_SM80` | on / off | NVIDIA | v0.2.7 | [DETAILS.md](DETAILS.md), [MMVQ_IL_TABLE.md](MMVQ_IL_TABLE.md), [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_MTP_BATCH_RING` | on / off | NVIDIA and AMD | v0.1.38 | - |
| `STRATA_NAN_GUARD` | on / off | NVIDIA and AMD | v0.1.43 | [DETAILS.md](DETAILS.md) |
| `STRATA_NO_IQ512` | on / off | CPU | v0.1.0 | - |
| `STRATA_NUMA_POOL` | text | CPU | v0.2.2 | [DETAILS.md](DETAILS.md), [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_NUMA_SPLIT` | text | CPU | v0.2.2 | [DETAILS.md](DETAILS.md), [REFACTOR_PLAN.md](REFACTOR_PLAN.md), [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_NV_CHUNK` | text | NVIDIA | v0.2.11 | [DETAILS.md](DETAILS.md) |
| `STRATA_PCIE_K_RULE` | text | NVIDIA and AMD | v0.2.11 | [DETAILS.md](DETAILS.md) |
| `STRATA_PCIE_SHARE_MAX` | text | NVIDIA and AMD | v0.2.11 | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_W16_CACHE_MIB` | number | NVIDIA | v0.2.9 | - |
| `STRATA_PLE_AUTO_MMAP` | on / off | NVIDIA and AMD | v0.1.43.1 | [DETAILS.md](DETAILS.md) |
| `STRATA_PROMPT_ATTN_OLD` | on / off | NVIDIA and AMD | v0.1.22 | [NVIDIA_V100.md](NVIDIA_V100.md), [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_Q2_WARP` | on / off | NVIDIA and AMD | v0.1.45 | [DETAILS.md](DETAILS.md) |
| `STRATA_Q36_CHUNK` | number | NVIDIA and AMD | v0.1.45 | [QWEN36.md](QWEN36.md) |
| `STRATA_QFUSE_HC_LOCAL` | on / off | NVIDIA and AMD | v0.1.43 | - |
| `STRATA_QSA_EARLY_EXIT` | on / off | NVIDIA and AMD | v0.1.40 | - |
| `STRATA_QSA_FUSE_NR` | on / off | NVIDIA and AMD | v0.2.10 | - |
| `STRATA_REMOTE_SPIN` | on / off | NVIDIA, AMD | v0.1.21 | - |
| `STRATA_RESIDENT_PIN` | on / off | NVIDIA and AMD | v0.1.30 | [DETAILS.md](DETAILS.md), [TROUBLESHOOTING.md](TROUBLESHOOTING.md), [UNSLOTH_Q4.md](UNSLOTH_Q4.md) |
| `STRATA_RING_BYTES` | on / off | NVIDIA and AMD | v0.1.39 | [DETAILS.md](DETAILS.md) |
| `STRATA_S2_SWIGLU_Q8` | on / off | NVIDIA and AMD | v0.1.40 | - |
| `STRATA_SCORES_THREAD` | on / off | NVIDIA and AMD | v0.1.45 | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md) |
| `STRATA_SELECT_OLD` | on / off | NVIDIA and AMD | v0.1.24 | - |
| `STRATA_SM60_PERF` | on / off | NVIDIA | v0.2.1 | [DETAILS.md](DETAILS.md), [OLDER_GPUS.md](OLDER_GPUS.md), [release-notes-0.2.0.md](release-notes-0.2.0.md) |
| `STRATA_SM60_TABLE` | on / off | NVIDIA | v0.1.43 | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_SM86_PERF` | on / off | NVIDIA | v0.2.1 | [DETAILS.md](DETAILS.md), [release-notes-0.2.0.md](release-notes-0.2.0.md) |
| `STRATA_SPLIT_OWN` | on / off | NVIDIA and AMD | v0.1.32 | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_TOPK_SAMPLE` | on / off | NVIDIA | v0.1.45 | [DETAILS.md](DETAILS.md) |
| `STRATA_TOPK_SPLIT` | on / off | NVIDIA | v0.1.45 | [DETAILS.md](DETAILS.md) |
| `STRATA_TOPK_STREAM` | on / off | NVIDIA and AMD | v0.1.40 | [AMD_HIP.md](AMD_HIP.md), [DETAILS.md](DETAILS.md), [TROUBLESHOOTING.md](TROUBLESHOOTING.md) |
| `STRATA_TQ_STAGE` | on / off | NVIDIA and AMD | v0.2.2 | [GYRO.md](GYRO.md), [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_UMA_RESERVE_GIB` | number | NVIDIA and AMD | v0.2.2 | [release-notes-0.2.2.md](release-notes-0.2.2.md), [STRIX_HALO.md](STRIX_HALO.md) |
| `STRATA_XN_F16` | on / off | NVIDIA and AMD | v0.1.45 | [DETAILS.md](DETAILS.md) |
