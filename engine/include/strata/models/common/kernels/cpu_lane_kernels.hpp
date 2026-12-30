// include/strata/models/common/kernels/cpu_lane_kernels.hpp - the GPU's side of the CPU-expert service
// (strata/models/common/cpu_lane.hpp): publishing a request, waiting for its answer, adding the CPU's sums.
// Every call takes the slot's device view (LaneMailbox::device) and queues one kernel (lane_publish two for more than
// 64 tokens); all are graph-capturable.
#pragma once

#include "strata/models/common/cpu_lane.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::models {

/// The most entries (tokens times experts per token) of a request whose GPU decisions lane_publish takes from a plan;
/// such a request also has at most 64 tokens.
constexpr int kMaxPlannedEntries = 1024;

/// Publishes a request: entries' experts `ids`, the router's own choice `uids` (null: ids) and weights `w` (T * k, k
/// apart), each entry's GPU decision, the inputs `x` (T rows ldx floats apart) of the tokens that have an entry the
/// GPU does not compute, then `seq`.  The GPU computes the entries that the GPU's own plan lists, planned[0,
/// *n_planned) (device memory), when `planned` is given; else those whose res[ids] >= 0, the expert's slot in VRAM
/// (res null: none).  `x_q8`: with helpers, the inputs as q8_1 blocks (LaneSlot::x_q8).
void lane_publish(const LaneSlot& slot, const float* x, size_t ldx, const int32_t* ids, const int32_t* uids,
                  const float* w, const int32_t* res, int n_expert, int T, int k, int dim, int layer, int tag,
                  uint32_t seq, void* stream, const int32_t* planned = nullptr, const int32_t* n_planned = nullptr,
                  const void* x_q8 = nullptr);
/// Publishes a request whose ids, router's choices, weights, decisions and inputs a kernel of the engine already
/// wrote: its head, then
/// `seq`.
void lane_ring(const LaneSlot& slot, int T, int k, int layer, int tag, uint32_t seq, void* stream);
/// On a helper GPU (LaneSlot::helpers): waits for request `seq` and copies what the helper needs of it to its own
/// memory: `ids` and `w` (T * k), -1 for each entry whose expert it lacks (`res`[expert] < 0), and the inputs `x_q8` (T
/// rows of LaneSlot::get_q8_row_bytes(dim)) of the tokens with one it has.
void lane_take(const LaneSlot& slot, uint32_t seq, const int32_t* res, int n_expert, int T, int k, int dim,
               int32_t* ids, float* w, void* x_q8, void* stream);
/// On helper GPU `helper`: answers request `seq` with the weighted sums of its experts' rows (entry i's at i * dim of
/// `rows`), of the entries that lane_take left in `ids`.
void lane_help(const LaneSlot& slot, int helper, uint32_t seq, const int32_t* ids, const float* w, const float* rows,
               int T, int k, int dim, void* stream);
/// Waits for the answer to request `seq` (for a kernel of the engine's that reads the slot's `has` and `sum`).
void lane_wait(const LaneSlot& slot, uint32_t seq, void* stream);
/// Waits for the answers to request `seq`, then adds token t's CPU sum and each helper's to out[t * ldo ..] (dim
/// floats, a multiple of 4; out 16-byte aligned).
void lane_wait_add(const LaneSlot& slot, uint32_t seq, float* out, size_t ldo, int T, int dim, void* stream);

}  // namespace strata::models
