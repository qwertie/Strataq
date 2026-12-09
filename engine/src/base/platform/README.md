# src/base/platform/

Operating-system services: files read at an offset, mapping, NUMA, thread pinning, free RAM, worker pools. Headers:
`engine/include/strata/base/platform/`.

`os.hpp` is the DeepSeek engine's header-only set of OS services (A4). The worker pools of
`engine/src/models/deepseekv41/ds4_pool.hpp` and `engine/src/common/kernels/cpu/pool.cpp` stay apart: a shared pool here made the code
longer ([REFACTOR_PLAN.md](../../../../docs/REFACTOR_PLAN.md#open-issues)).

`piece_reads.hpp` reads a batch of scattered file ranges unbuffered, merged into large requests: the SSD reads of
both families' expert stores (Qwen's `FileExpertSource`, DeepSeek's `ExpertFiles`).

`library_paths.hpp` checks that AMD's hipBLASLt and rocBLAS can open their kernel files on Windows, whose paths may
have at most 259 characters: the libraries crash instead of failing on a longer one.

See [docs/ARCHITECTURE.md](../../../../docs/ARCHITECTURE.md) for the layers and
[docs/REFACTOR_PLAN.md](../../../../docs/REFACTOR_PLAN.md) for the steps.
