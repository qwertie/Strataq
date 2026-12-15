# src/common/experts/

The expert store for mixture-of-experts models: the RAM tier, VRAM slots, prefetch, eviction, and the rules for
experts on several cards. Headers: `engine/include/strata/common/experts/`. Qwen3.6 does not use it: it has its own
slots in `engine/src/models/qwen36/q36_engine.cu`.

Still to move here from `engine/src/core/` (step A5 of [REFACTOR_PLAN.md](../../../../docs/REFACTOR_PLAN.md)):

- The GPU cache (`expert_cache`) and the expert sources with their prefetch (`expert_source`). They call the CUDA
  runtime directly (events, page-locked memory, the driver's virtual memory), which `engine/src/common/` must not,
  and `engine/include/strata/base/gpu/runtime.hpp` does not offer all of those calls yet.
- The multi-GPU parts: the peer tier (`peer_experts`) and the helper caches (`remote_experts`). Besides the CUDA
  calls, they use the shared S2 expert backend (`engine/include/strata/models/common/kernels/s2_expert_grouped.hpp`),
  which is a layer above this one.
