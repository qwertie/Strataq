# src/common/

Inference code that does not depend on a model. Layer 1: it may use `src/base/`.

Its subfolders are filled from step A3 on; each one's README says what moves in.

`settings_names.cpp` warns at an engine's start about settings that no Strata program reads; its table,
`settings_names.inc`, is written by `tools/settings_register.py` from the register.

See [docs/ARCHITECTURE.md](../../docs/ARCHITECTURE.md) for the layers and
[docs/REFACTOR_PLAN.md](../../docs/REFACTOR_PLAN.md) for the steps.
