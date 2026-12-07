# src/base/

All-purpose C++ code with no knowledge of inference: what any program could use. Layer 0: it uses nothing of Strata's,
only `engine/third_party/`.

Its subfolders are `gpu/` and `platform/`.

`settings.hpp` (in `engine/include/strata/base/`) is the one reader of the engines' settings: engine code asks
`strata::settings()` instead of reading environment variables. `settings_test.cpp` checks its readers.

See [docs/ARCHITECTURE.md](../../../docs/ARCHITECTURE.md) for the layers and
[docs/REFACTOR_PLAN.md](../../../docs/REFACTOR_PLAN.md) for the steps.
