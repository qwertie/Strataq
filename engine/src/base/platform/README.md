# src/base/platform/

Operating-system services. Headers: `engine/include/strata/base/platform/`.

- `os.hpp` is the DeepSeek engine's header-only set (from Project Maya). Its worker pool (`ds4_pool.hpp`) and Qwen's
  (`engine/src/common/kernels/cpu/pool.cpp`) stay apart on purpose: a shared pool made the code longer
  ([REFACTOR_PLAN.md](../../../../docs/REFACTOR_PLAN.md#open-issues)).
- `library_paths.hpp` exists because AMD's hipBLASLt and rocBLAS crash, instead of failing, on Windows when a kernel
  file's path is longer than 259 characters.
