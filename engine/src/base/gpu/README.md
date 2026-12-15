# src/base/gpu/

The device runtime interface, one implementation per backend, the GPU hardware traits and the HIP compat headers.
Headers: `engine/include/strata/base/gpu/`.

- There are two sets of HIP compat headers, each first on the include path of its own build: `hip_compat/` for the
  wave32 HIP backend (`STRATA_ENABLE_HIP`) and `hip_compat_gfx906/` for the wave64 gfx906 build
  (`STRATA_HIP_GFX906`).
- `runtime.hpp` is what code above this layer calls instead of the CUDA runtime. It has only the calls shared code
  has needed so far (memory, copies, memsets, streams, mapped host memory). Add a call when shared code needs it;
  the expert store's last files in `engine/src/core/` wait for this ([common/experts](../../common/experts/README.md)).
- `runtime_calls.hpp` holds the stand-ins for the runtime's copies, waits, events and streams
  ([ARCHITECTURE.md](../../../../docs/ARCHITECTURE.md#rules-for-new-code)). A tool can watch them with
  `set_call_hook`; without a hook, a stand-in costs one load and one branch.
