// include/strata/models/qwen38/session.hpp - per-conversation GPU state for Qwen3.8/Qwen4/Qwen3.6:
//   * the gated residual stack `R` - (hc, n_embd);
//   * QSA states (KV cache + indexer) and GDN states (recurrence + conv history);
//   * PLE conv history and token window.
#pragma once

#include "strata/models/qwen38/layer.hpp"

#include <cstdint>

namespace strata::core {

/// Everything a sequence needs that is NOT a weight: the per-layer state and scratch.
struct SessionState {
    int64_t max_cells = 0;

    GdnBuffers gdn;                 ///< scratch; per-layer state lives in `gdn_state`
    float* gdn_state = nullptr;     ///< (n_gdn_layers, gdn_state_floats)

    QsaState* qsa_states = nullptr;      ///< one per QSA layer
    void* qsa_state_arena = nullptr;
    QsaBuffers qsa_bufs;                 ///< scratch, shared across QSA layers
    void* qsa_buf_arena = nullptr;

    MoEBuffers moe;
    void* moe_arena = nullptr;
    BlockBuffers block;
    void* block_arena = nullptr;

    float* R = nullptr;             ///< alias of `block.R`
    int64_t k = 10;                 ///< experts per token

    int64_t layer_lo = 0, layer_hi = 0;   ///< resolved by `session_init` (hi = n_layers for the full range)
    int64_t qsa_ord0 = 0;                 ///< global QSA ordinal of the first allocated state
    int64_t qsa_alloc = 0;                ///< allocated QSA states (>= 1 whenever the model has any)
    int64_t gdn_ord0 = 0;                 ///< global GDN ordinal of `gdn_state` row 0
    int64_t gdn_alloc = 0;                ///< allocated GDN rows
    int qsa_primary() const { return (int) qsa_ord0; }

    int32_t ple_prev[2] = {-1, -1};
    int32_t ple_token = -1;
    /// `NG_HIST` rows of `hc_dim` normalized history, row-fastest: `ple_hist[row + NG_HIST*channel]`.
    float* ple_hist = nullptr;
    PleRun ple;
};

/// Bytes for a whole session at `max_cells` of context. [layer_lo, layer_hi) carves only that range's per-layer state.
/// `with_rope` false: without the RoPE table, for a session that borrows another's (session_init's `rope_from`).
uint64_t session_bytes(const ModelGeometry& g, int64_t max_cells, int64_t k, int64_t layer_lo = 0,
                       int64_t layer_hi = -1, bool with_rope = true);
/// Carves `base` (device memory) into `s`. Returns the bytes used.
uint64_t session_init(const ModelGeometry& g, int64_t max_cells, int64_t k, void* base, SessionState& s,
                      int64_t layer_lo = 0, int64_t layer_hi = -1, const QsaState* rope_from = nullptr);
/// Sets the layers session `s` runs and owns the state of to [layer_lo, layer_hi).
void session_set_layers(SessionState& s, const ModelGeometry& g, int64_t layer_lo, int64_t layer_hi = -1);
/// The page pool holds a conversation's state: sessions are sized and carved without GDN state and QSA K/V.
void session_set_pool_state(bool enabled);
/// Whether sessions are carved for a page pool (session_set_pool_state).
bool session_pool_state();
/// Releases external registrations (RoPE angle tables) pointing into `s` before freeing its arena.
void session_release(SessionState& s);
/// Zeroes every layer's state (the residual to `R_init`, everything else to zero).
void session_zero(SessionState& s, const ModelGeometry& g, const float* R_init, void* stream);

/// Device's view of the VRAM expert tier, filled by Model::build_hit_tables and handed to Verifier.
struct TokenHits {
    const int32_t* d_res = nullptr;      ///< device [n_layers * n_expert]
    int64_t n_expert = 0;
    const uint8_t* cache_base = nullptr; ///< slot 0 of the VRAM expert arena
    int64_t blob = 0;                    ///< bytes per slot
};

}  // namespace strata::core
