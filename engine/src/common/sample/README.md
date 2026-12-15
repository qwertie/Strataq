# src/common/sample/

Host-side sampling helpers: logit bias, and how a step's sampled rows are seeded (`row_runs.hpp`: a row's random
counter depends only on its position, not on earlier draws or how the batch is laid out). Headers:
`engine/include/strata/common/sample/`.

The sampler kernels are in `engine/src/common/kernels/cuda/sampler.cu`. DeepSeek's plain draw uses them; its
speculative sampling of drafts stays its own (`engine/src/models/deepseekv41/vendor/sampler.cu`; see the open issues
in [REFACTOR_PLAN.md](../../../../docs/REFACTOR_PLAN.md#open-issues)).
