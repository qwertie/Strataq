# src/models/qwen36/

The Qwen3.6-35B-A3B engine (`strata-q36`). It runs the older per-session command loop, not the paged engine
([ARCHITECTURE.md](../../../../docs/ARCHITECTURE.md#the-command-loops)).

Its namespace and build target keep the name of the GGUF architecture, `qwen35moe`: `strata::qwen35`,
`strata_qwen35`.
