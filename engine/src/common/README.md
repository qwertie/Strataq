# src/common/

Layer 1: inference code that does not depend on a model ([docs/ARCHITECTURE.md](../../../docs/ARCHITECTURE.md)).

`settings_list.cpp` lists every engine setting by hand. Engines take the listed settings from their command line and
warn about `STRATA_*` variables that no Strata program reads.
