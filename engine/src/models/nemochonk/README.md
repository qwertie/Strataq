# src/models/nemochonk/

The engine of Mistral 5 Nano, whose open weights Mistral names NemoChonk-Nano-95B (GGUF architecture `nemochonk`).
Headers: `engine/include/strata/models/nemochonk/`.

- `model.hpp` runs the model on one GPU, with the weights that `weights.hpp` loads and the steps in `kernels/`.
- `src/models/nemochonk/drafter.cpp` is `Model`'s part that guesses tokens with the model's drafter, a second GGUF
  file (`mtp-....gguf`) of one layer. It uses the model's own embeddings and head.
- `cpu_experts.hpp` has the CPU compute the experts that the GPU cannot read.
- `paged_model.hpp` plugs the model into the shared paged engine; `strata-nemochonk`
  (`engine/src/program/nemochonk_main.cpp`) is the program. It runs on one GPU, without pictures so far.

Most layers are recurrent: they keep a fixed state that each token changes (31.7 MB a conversation), not a row a token.
So a conversation cannot go back to any token, only to a restore point, a copy of that state in RAM
(`Part::keep_point` in `paged_model.cpp`).

The answers to compare with are llama.cpp's (`src/models/nemochonk.cpp` at the pin in
`engine/third_party/llama.cpp.commit`). `engine/tests/nemochonk/` does it: `reference_dump.cpp` writes llama.cpp's
values after each layer, and `layer_compare.cpp` gives each layer of this engine the same input and compares the output.
