# src/models/common/

Layer 2: code that several model families share. Headers: `engine/include/strata/models/common/`.

- `card_stage.hpp`: `CardStage` runs one card's layers of a paged step (launch, poll, state-write wait), and
  `CardPipelineModel` forwards the paged engine's stage calls to the cards. Each family still prepares, finishes and
  commits a whole group itself.
- `cpu_lane.hpp`: the paged engines' CPU-expert service. The GPU decides which of a layer's experts it computes,
  from its own residency table, and posts the rest to a mailbox in mapped host memory (`LaneMailbox`). A service
  thread (`CpuExpertLane`) computes them and sums each token's rows; the GPU waits only where it adds that sum to
  its own. `cpu_lane_test.cpp` runs it end to end without a model. Other GPUs, its helpers, can answer the same
  requests with the experts they hold; the Qwen models' `LentWindow` does.
- `empty_part.hpp`: a conversation's part on a GPU that runs no layers but lends experts.
- `dense_weights.hpp`, `row_sampler.hpp` and `one_gpu_model.hpp`: what a simple engine needs besides its model's own
  steps: loading the weights that every token uses (by layer, for a layer split), drawing a step's tokens, and the parts
  of `PagedModel` that it has no use for. `strata-nemochonk` uses `TextModel`; `strata-glimmer` uses `OneGpuModel`,
  which also leaves out the layer split.
- `prompt_images.hpp`: reads the file in which the picture reader's rows arrive, and finds each row's place in the
  prompt. The Qwen models and Mistral 5 Nano use it.
- `kernels/attend_cells.cuh`: the attention of Mistral 5 Nano and Muse Glimmer, whose query heads share one or two key
  and value heads.
- `kernels/`: the kernels that Qwen3.6 and Qwen3.8 both use (the GDN step, the MoE router and combine), the S2
  expert backend, and the CPU lane's device side.

Open step: `geometry.hpp` (`ModelGeometry`, the compiled model shapes) belongs here but stays in
`engine/include/strata/core/`, because a lower layer uses it: `common/artifact/gguf_reader.hpp` reads a model file's
shape into it.
