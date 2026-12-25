# src/models/nemochonk/

The engine of Mistral 5 Nano, whose open weights Mistral names NemoChonk-Nano-95B (GGUF architecture `nemochonk`).
Headers: `engine/include/strata/models/nemochonk/`. Work in progress: `read_geometry.hpp` reads the
model's shape and `kernels/gdp.hpp` runs the recurrent layers' step; there is no engine program yet.

The answers to compare with are llama.cpp's (`src/models/nemochonk.cpp` at the pin in
`engine/third_party/llama.cpp.commit`).
