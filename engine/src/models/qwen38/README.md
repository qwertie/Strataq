# src/models/qwen38/

The engine of both Qwen families on `strata-qwen4`: Qwen3.8-Flash-Next and Qwen4-35B-A3B. Each is a compiled shape
(`engine/include/strata/core/geometries/`), and kernels that are compiled for the shapes are built for both. Headers:
`engine/include/strata/models/qwen38/`.

`strata-qwen4`'s `main()` calls `run_paged_engine`; `paged_model.cpp` is Qwen's side of the shared paged engine
(`engine/src/common/serve/paged_engine.cpp`).

With several GPUs, the layers are split between them, or (Qwen4-35B-A3B with `--layer-split auto`) one GPU runs every
layer and the others compute experts that they hold for it: `lent_window.hpp`, chosen by `take_lenders` in
`paged_model.cpp`.

The conversation snapshots here are to move to `engine/src/common/state/` ([its README](../../common/state/README.md)).
