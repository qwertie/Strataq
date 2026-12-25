# src/models/nemochonk/

The engine of Mistral 5 Nano, whose open weights Mistral names NemoChonk-Nano-95B (GGUF architecture `nemochonk`).
Headers: `engine/include/strata/models/nemochonk/`. Work in progress: `model.hpp` runs the model on one GPU, with the
weights that `weights.hpp` loads and the steps in `kernels/`; there is no engine program yet.

The answers to compare with are llama.cpp's (`src/models/nemochonk.cpp` at the pin in
`engine/third_party/llama.cpp.commit`). `engine/tests/nemochonk/` does it: `reference_dump.cpp` writes llama.cpp's
values after each layer, and `layer_compare.cpp` gives each layer of this engine the same input and compares the output.
