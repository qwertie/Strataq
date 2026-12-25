# src/models/glimmer/

The engine of Muse Glimmer 1.5 30B (GGUF architecture `muse-glimmer`). Headers: `engine/include/strata/models/glimmer/`.

- `model.hpp` loads the model's weights and runs it on one GPU, which must hold all of them, with the steps in `kernels/`.
- `paged_model.hpp` plugs the model into the shared paged engine; `strata-glimmer` (`engine/src/program/glimmer_main.cpp`)
  is the program. It has no drafter and reads no pictures so far.

The model is *dense*: it has no experts, so every token reads all of its weights, and the engine's pools hold
conversations only. One pass takes the tokens of several conversations, since a pass costs about the same for a few
tokens as for one.

Every layer keeps the keys and values of all tokens (52 KiB a token), although three of four layers read only the last
2048. So a conversation can go back to any token without restore points.

The answers to compare with are llama.cpp's (`src/models/muse-glimmer.cpp` at the pin in
`engine/third_party/llama.cpp.commit`). `engine/tests/nemochonk/reference_dump.cpp` writes llama.cpp's values after each
layer, and `engine/tests/glimmer/layer_compare.cpp` gives each layer of this engine the same input and compares the
output.
