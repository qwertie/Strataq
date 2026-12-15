# src/models/deepseekv41/

The DeepSeek V4.1-Flash engine. `strata-ds41` runs it in the shared paged engine through `paged_model.cpp`
(`main()` is in `engine/src/program/ds41_main.cpp`). Headers: `engine/include/strata/models/deepseekv41/`.

Still its own, not the shared code (see the open issues in
[REFACTOR_PLAN.md](../../../../docs/REFACTOR_PLAN.md#open-issues)): its quant kernels (`ds4_iq`, `ds4_gguf`,
`ds4_tq`), the speculative sampling of its drafts (`vendor/sampler.cu`) and its worker pool (`ds4_pool.hpp`). Its
plain sampling is the shared `sample_tokens`.

The routed experts must be in the memory manager's page pools
([MEMORY_MANAGER_PLAN.md](../../../../docs/MEMORY_MANAGER_PLAN.md#deepseek-v41-flash-on-the-memory-manager)). The
GPU computes the ones its pool holds; the CPU lane computes the others from the RAM's pool, which reads the ones it
lacks from the files without the file cache (`engine/src/common/experts/expert_files.cpp`).

`ds4::Model` keeps everything in `Model::Impl`, which `ds4_model_impl.hpp` declares for this folder only. Its methods
are split into files by job (`ds4_load.cu`, `ds4_prefill.cu`, `ds4_verify.cu`, ...), named as Qwen3.8's are.
