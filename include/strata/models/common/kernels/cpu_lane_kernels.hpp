// include/strata/models/common/kernels/cpu_lane_kernels.hpp - the GPU's side of the CPU-expert service
// (strata/models/common/cpu_lane.hpp): publishing a request, waiting for its answer, adding the CPU's sums.
// Every call takes the slot's device view (LaneMailbox::device) and queues one kernel; all are graph-capturable.
#pragma once

#include "strata/models/common/cpu_lane.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::models {

/// Publishes a request: entries' experts `ids`, the router's own choice `uids` (null: ids) and weights `w` (T * k, k
/// apart), each entry's GPU decision (1 where res[ids] >= 0: the expert's slot in VRAM, or host[ids] != 0: the GPU
/// reads it from host memory; res null: none), the inputs `x` (T rows ldx floats apart) of the tokens that have an
/// entry the GPU does not compute, then `seq`.
void lane_publish(const LaneSlot& slot, const float* x, size_t ldx, const int32_t* ids, const int32_t* uids,
                  const float* w, const int32_t* res, int n_expert, int T, int k, int dim, int layer, int tag,
                  uint32_t seq, void* stream, const unsigned long long* host = nullptr);
/// Publishes a request whose ids, router's choices, weights, decisions and inputs a kernel of the engine already
/// wrote: its head, then
/// `seq`.
void lane_ring(const LaneSlot& slot, int T, int k, int layer, int tag, uint32_t seq, void* stream);
/// Waits for the answer to request `seq` (for a kernel of the engine's that reads the slot's `has` and `sum`).
void lane_wait(const LaneSlot& slot, uint32_t seq, void* stream);
/// Waits for the answer to request `seq`, then adds token t's CPU sum to out[t * ldo ..] (dim floats, a multiple of
/// 4; out 16-byte aligned).
void lane_wait_add(const LaneSlot& slot, uint32_t seq, float* out, size_t ldo, int T, int dim, void* stream);

}  // namespace strata::models
