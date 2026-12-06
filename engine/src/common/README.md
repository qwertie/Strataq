# src/common/

Inference code that does not depend on a model. Layer 1: it may use `engine/src/base/`.

Its subfolders are filled from step A3 on; each one's README says what moves in.

`settings_list.cpp` lists every setting the engines read, by hand: its name, kind, owner, status and what it does.
Each engine's start takes the listed settings from its command line and warns about settings that no Strata program
reads.

See [docs/ARCHITECTURE.md](../../../docs/ARCHITECTURE.md) for the layers and
[docs/REFACTOR_PLAN.md](../../../docs/REFACTOR_PLAN.md) for the steps.
