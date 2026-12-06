# src/base/gpu/

The device runtime interface (memory, copies, streams, events, graphs) with one implementation per backend, the GPU
hardware traits, and the HIP compat headers. Headers: `engine/include/strata/base/gpu/`.

The HIP compat headers are two different sets, each put first on the include path of its own build:
`engine/include/strata/base/gpu/hip_compat/` for the wave32 HIP backend (`STRATA_ENABLE_HIP`) and
`engine/include/strata/base/gpu/hip_compat_gfx906/` for the wave64 gfx906 build (`STRATA_HIP_GFX906`).

What is here so far came unchanged from `engine/src/core/` (and `gfx_arch.hpp` from `include/strata/kernels/`): the device
arena and device facts (`device`), the pinned host arena and its budget (`pinned`, `pin_budget`, `pinned_ring`),
graphs (`graph`, `host_graph_launch`), virtual memory (`vmm`), batched copies (`dma_batch`), `on_device`, and the
hardware traits (`emulate`, `sm75_series`, `sm120_series`, `tc_sm75`, `gfx12_platform_defaults`, `gfx_arch`).

`runtime.hpp` is the runtime interface that shared code calls instead of the CUDA runtime. So far it has what
`engine/src/common/state` needs: device memory, 2D copies and memsets; **A5** adds the rest (streams, events) as shared code
needs them. `links` measures a card's links at start (to the host and to another card, each way, and a small copy's
round trip), for the rules in `engine/src/common/experts/card_rules.cpp` (docs/MEMORY_MANAGER_PLAN.md, step M8).

`runtime_calls.hpp` has the thin stand-ins that `engine/src/common/` and `engine/src/models/` call for the runtime's copies, waits,
events and streams: one inline function per runtime call, with its arguments and result (`gpu::copy_async` makes
`cudaMemcpyAsync`). A tool can install a hook (`set_call_hook`) that sees each of those calls before and after it;
without one, a stand-in adds one load and one branch.

See [docs/ARCHITECTURE.md](../../../../docs/ARCHITECTURE.md) for the layers and
[docs/REFACTOR_PLAN.md](../../../../docs/REFACTOR_PLAN.md) for the steps.
