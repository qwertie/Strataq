// include/strata/models/common/kernels/gdn_out_gate.cuh - the gate that closes a GDN layer, ONE copy of each
// expression.
//
// A GDN layer ends with y = rms_norm(o) * gamma * gate(z), where gate is sigmoid (Flash-Next, Qwen4) or SiLU
// (Qwen3.6): `core::GdnOutGate`, which `ModelGeometry::gdn_out_gate` gives for a model.  Every GDN kernel that applies
// the gate calls `get_gdn_out_gate` with the gate as a template argument, so no kernel branches on it at run time.
//
// FAST picks the exponential: `__expf` (true) or `expf` (false).  Each kernel keeps the one it had, so its sigmoid
// instance computes what it did before, bit for bit.
#pragma once

#include "strata/core/geometry.hpp"

#include <cuda_runtime.h>

namespace strata::kernels {

/// The gate of z: sigmoid(z) = 1 / (1 + exp(-z)), or silu(z) = z / (1 + exp(-z)).
template <core::GdnOutGate G, bool FAST> __device__ __forceinline__ float get_gdn_out_gate(float z) {
    float e;
    if constexpr (FAST)
        e = __expf(-z);
    else
        e = expf(-z);
    if constexpr (G == core::GdnOutGate::Silu)
        return z / (1.0f + e);
    else
        return 1.0f / (1.0f + e);
}

}  // namespace strata::kernels
