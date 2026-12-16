// include/strata/models/qwen38/residual.hpp - the residual around each half of a layer, for both residual kinds.
//
// Flash-Next and Qwen4 keep a stack of `hc` hyper-connection streams (gr.hpp): a read collapses the stack into the
// half's input and a per-stream gate, and a write adds the half's output back into every stream through that gate.
// A model without hyper-connections (Qwen3.6, `ModelGeometry::has_hyper_connections()` false) keeps one stream and
// the plain pre-norm residual: the read is `mixed = rms_norm(x) * norm` and the write is `x += block_out`.
//
// Callers read and write through these functions, so a layer driver does not need to know which kind it runs.
// The fused hyper-connection paths (fused_gr.hpp) stay hyper-connection only; `residual_fusable` says when to take
// them.
#pragma once

#include "strata/core/geometry.hpp"
#include "strata/core/layout.hpp"
#include "strata/models/qwen38/kernels/gr.hpp"

#include <cstdint>
#include <string>

namespace strata::core {

/// The residual's streams: `hc` with hyper-connections, otherwise 1.
inline int64_t residual_streams(const ModelGeometry& g) { return g.has_hyper_connections() ? g.hc : 1; }
/// Floats of one token's residual.
inline int64_t residual_floats(const ModelGeometry& g) { return residual_streams(g) * g.n_embd; }
/// The hyper-connection shapes (hc and hc_lr are zero for a plain residual).
inline strata::kernels::GrShapes residual_gr_shapes(const ModelGeometry& g) { return {g.n_embd, g.hc, g.hc_lr}; }

/// Which residual read: before the mixer, before the MoE, or before the output head (which writes nothing back).
enum class ResidualHalf { Mixer, Moe, Head };

/// One read's weights.  A plain residual has only `norm`.
struct ResidualWeights {
    const float* norm = nullptr;        ///< hc: hc_*_norm (hc * n_embd); plain: attn_norm / post_attention_norm / output_norm
    const uint16_t* down = nullptr;     ///< hc only: bf16 (hc_lr, hc * n_embd)
    const uint16_t* up = nullptr;       ///< hc only: bf16 (hc * n_embd, hc_lr)
    const uint16_t* inject = nullptr;   ///< hc only, null for the head: bf16 (hc, hc * n_embd)
    const float* s_down = nullptr;      ///< hc only: the STRATA_HC_REQ8 scales, null without it
    const float* s_up = nullptr;
};

/// Finds and checks one read's weights in `tables` (`layer` is ignored for the head).
bool find_residual_weights(const WeightTable& tables, const ModelGeometry& g, int64_t layer, ResidualHalf half,
                           void* stream, ResidualWeights& out, std::string& err);

/// Reads T tokens' residuals.  `R` holds T rows of residual_floats(g); `mixed` gets T rows of n_embd (each row's
/// half input) and, with hyper-connections and a non-null `w.inject`, `inject` gets T rows of hc (the per-stream
/// gates).  With hyper-connections `ws` is gr_read's workspace, which the rows take in turn; a plain residual
/// does not use it.
void residual_read_rows(const ModelGeometry& g, const ResidualWeights& w, const float* R, int64_t T,
                        const strata::kernels::GrWorkspace& ws, float* mixed, float* inject, void* stream);
/// Adds T tokens' half outputs `block_out` (T rows of n_embd) back into `R` through `inject`'s gates (T rows of hc;
/// unused by a plain residual).
void residual_write_rows(const ModelGeometry& g, float* R, const float* block_out, const float* inject, int64_t T,
                         void* stream);
/// residual_write_rows (when `block_out` is not null) then residual_read_rows.  A plain residual does both in one
/// launch and, with a non-null `q8_out`, also writes `mixed`'s q8_1 image there (the bytes native_quantize_q8_1 would
/// write); returns whether it wrote that image.  With hyper-connections the two run as before and `q8_out` is unused.
bool residual_write_read_rows(const ModelGeometry& g, const ResidualWeights& w, float* R, int64_t T,
                              const float* block_out, const float* inject_prev, const strata::kernels::GrWorkspace& ws,
                              float* mixed, float* inject, void* q8_out, void* stream);
/// Starts T tokens' residuals `R` from their embeddings `emb` (T rows of n_embd): a copy in every stream.
void residual_init_rows(const ModelGeometry& g, const float* emb, float* R, int64_t T, void* stream);

/// residual_read_rows for one token.
inline void residual_read(const ModelGeometry& g, const ResidualWeights& w, const float* R,
                          const strata::kernels::GrWorkspace& ws, float* mixed, float* inject, void* stream) {
    residual_read_rows(g, w, R, 1, ws, mixed, inject, stream);
}
/// residual_write_rows for one token.
inline void residual_write(const ModelGeometry& g, float* R, const float* block_out, const float* inject,
                           void* stream) {
    residual_write_rows(g, R, block_out, inject, 1, stream);
}

/// Whether the fused hyper-connection read (fused_gr.hpp) can run for this model.
bool residual_fusable(const ModelGeometry& g);

}  // namespace strata::core
