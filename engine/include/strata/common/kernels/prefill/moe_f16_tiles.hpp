// include/strata/common/kernels/prefill/moe_f16_tiles.hpp - a long prompt chunk's routed Q6_K and Q8_0 experts on FP16
// tensor cores (CUDA, sm_80 and later), read where they are: in the expert cache's slots and the ring's.
//
// MMQ (moe_mmq.hpp) needs a group's experts copied together, and keeps its products' FP32 rows in memory for the
// SwiGLU and the rounding that follow. Here a block of threads multiplies 256 rows of weights by up to 128 of an
// expert's rows, decodes each weight once for all of them, and closes with the SwiGLU, so neither happens. An expert
// should have many rows: with 128 or fewer on average MMQ is as fast.
//
// Rounding: weights as they are stored, times their scale, in FP16; the layer's input in FP16 with a power of two per
// row and the SwiGLU's result in FP16, where MMQ has int8 with a scale per 32 values; sums in FP32; the results in
// FP16. A SwiGLU value beyond a million, or a result beyond 65504, becomes that.
#pragma once

#include "strata/common/kernels/prefill/moe_fused_iq.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::prefill::f16_tiles {

#if defined(__HIPCC__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)   // (no kernels for AMD cards)
inline bool is_supported(const fused::NativeGeom&) { return false; }
inline size_t get_input_bytes(int64_t) { return 0; }
inline size_t get_scratch_bytes(int64_t) { return 0; }
inline void scale_input(const float*, int64_t, void*, void*) {}
inline size_t get_group_bytes(int64_t, int) { return 0; }
inline void run(const fused::Batch&, const fused::NativeGeom&, int, int64_t, void*, const void*, int64_t,
                const int32_t*, void*, uint16_t*, void*) {}
#else
/// Tells whether the kernels take experts of this form on the current device.
bool is_supported(const fused::NativeGeom& g);

/// Gets the bytes of a layer's input of `tokens` rows as the kernels read it.
size_t get_input_bytes(int64_t tokens);

/// Writes `x` [tokens][n_embd] to `out` (get_input_bytes) as the kernels read it.
void scale_input(const float* x, int64_t tokens, void* out, void* stream);

/// Gets the bytes of `run`'s scratch `h` for `n` rows.
size_t get_scratch_bytes(int64_t n);

/// Gets the bytes that fused::group's tables for `n` rows and `n_expert` experts take with this kernel's counters.
size_t get_group_bytes(int64_t n, int n_expert);

/// Runs the experts of `b` over their rows: `scratch` holds fused::group's tables for the layer's `n` rows (with room
/// for get_group_bytes), `x` the layer's `tokens` rows from scale_input, of which `src` gives each row's. `h` is
/// scratch (get_scratch_bytes). `out` [n][n_embd] receives the results in FP16.
void run(const fused::Batch& b, const fused::NativeGeom& g, int n_expert, int64_t n, void* scratch, const void* x,
         int64_t tokens, const int32_t* src, void* h, uint16_t* out, void* stream);
#endif

}  // namespace strata::prefill::f16_tiles
