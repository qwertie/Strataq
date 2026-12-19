// include/strata/common/kernels/prefill/moe_fused.hpp - #136 (prompt speed): the routed experts of a Q2_0 pack in the
// prompt path on Strata's own int8 tensor-core kernels, opt-in with STRATA_PF_FUSED=1 (NVIDIA sm_80 and newer; sm_75
// and HIP: MMQ).
//
// The MMQ path (moe_mmq.hpp) per MoE layer: a host sync to group the (token, k) pairs by expert, a gather of each
// expert into a 16-expert group buffer, then per group the q8_1 activations of every routed slot, gate/up, SwiGLU,
// the q8_1 of H and down - five passes over per-slot buffers.  Here:
//   - the activations are rounded to int8 once per TOKEN (not per slot), with a scale per 32 values;
//   - the grouping (counts, offsets, the rows of each expert, a list of 64-row tiles) runs on the GPU from the
//     router's ids, so the host never waits for the routing;
//   - one launch per batch of up to kMaxBatch experts reads each expert where it already is (a resident cache slot
//     or a slot of the streamed ring: a pointer per expert, no gather) - gate/up with SwiGLU and the int8 rounding
//     of H in its epilogue, then down into the per-slot rows the existing combine reads.
// The 2-bit codes are unpacked in registers and multiplied with mma.sync m16n8k32 (s8 x s8 -> s32); Q2_0's offset
// (w = d * (q - 1)) is folded into the activation blocks' sums.  The numbers differ from MMQ's (another int8
// rounding of the activations and of H) by about as much as MMQ differs from FP32 (tests/cuda/prefill_fused_moe_test).
#pragma once

#include "strata/core/geometry.hpp"   // core::with_expert_widths, for the launchers

#include <cstddef>
#include <cstdint>

namespace strata::prefill::fused {

/// Routed rows (token, k pairs of one expert) per tile.
constexpr int kTileRows = 64;
/// Experts per launch: their blob pointers travel in the launch's parameters (1 KB).
constexpr int kMaxBatch = 128;
/// The room of WideBatch::blob (below): a whole layer of 512 experts, which STRATA_PF_BATCH=512 (opt-in) launches at
/// once on the native kernels' NT = 256 instances when all of them are resident (4 KB of kernel parameters: CUDA 12.1+,
/// Volta and newer).  HIP, gfx906 and the Pascal / Volta build (STRATA_EXPERIMENTAL_SM60): kMaxBatch.
#if defined(__HIPCC__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_EXPERIMENTAL_SM60)
constexpr int kBatchRoom = kMaxBatch;
#else
constexpr int kBatchRoom = 512;
#endif

/// This build has the kernels (a CUDA build; HIP and builds without MMQ do not).
bool built();
/// built(), and the current device is sm_80 or newer (mma.sync with s8 operands at m16n8k32), for experts `n_embd`
/// wide (the K of gate/up, the rows of down) with `n_ff` features (the K of down, half the rows of gate/up).  Only a
/// compiled shape's widths have kernels (core::with_expert_widths); others throw, here and below.
bool available(int64_t n_embd, int64_t n_ff);
/// STRATA_PF_FUSED=1 given explicitly, and available(): the native IQ packs' fused kernels (opt-in).  On gfx12 (RDNA4)
/// only the native kernels exist: available() / requested() stay false there and
/// native_supported() (moe_fused_iq.hpp) reads the same opt-in itself.
bool requested(int64_t n_embd, int64_t n_ff);

/// Bytes of `rows` activation rows of `cols` values (a multiple of 64) in the kernels' int8 form.
size_t act_bytes(int64_t rows, int64_t cols);
/// Bytes of the grouping tables for `n` routed rows over `n_expert` experts.
size_t group_bytes(int64_t n, int n_expert);

/// The routing `ids` [n = tokens * k] -> per expert its rows (counts, offsets, the 64-row tile list, in `scratch`,
/// group_bytes(n, n_expert)), `slot[i]` = the row of pair i (the row of the per-slot outputs the combine reads) and
/// `src[row]` = its token (i / k).  The order of the rows within an expert is not fixed; no output depends on it.
void group(const int32_t* ids, int64_t n, int k, int n_expert, void* scratch, int32_t* slot, int32_t* src,
           void* stream);

/// Experts [e0, e1) of one layer (e1 - e0 <= kMaxBatch); blob[e - e0]: the native expert blob of expert e on the
/// device (16-byte aligned), read only for an expert with rows.
struct Batch {
    int e0 = 0, e1 = 0;
    const uint8_t* blob[kMaxBatch] = {};
};
/// Batch with room for kBatchRoom experts (e1 - e0 <= kBatchRoom): only the opt-in launches of STRATA_PF_BATCH above
/// kMaxBatch on the native NT = 256 or warp-specialized kernels (moe_fused_iq.hpp, native_wide()) take it; every other
/// launch takes Batch.
struct WideBatch {
    int e0 = 0, e1 = 0;
    const uint8_t* blob[kBatchRoom] = {};
};

}  // namespace strata::prefill::fused
