// include/strata/models/qwen38/layer.hpp - one GDN LAYER, composed.  P2.S5's mixer.
//
// This is the first place in the engine where the kernels are COMPOSED rather than tested individually, so
// the thing it has to get right is the ORDER and the buffers, not the arithmetic.  Every kernel it calls is
// parity-tested on its own; what can go wrong here is a buffer sized for the wrong shape, a step done in the
// wrong order, or a value that should have been converted and was not.
//
// `ref/gdn.py::gdn_decode` is the specification, and the order below is its docstring verbatim:
//
//     qkv  = wqkv @ x                     (10240 = q|k|v, each a contiguous run of 128-wide heads)
//     conv -> SiLU                        (SiLU is applied to the WHOLE conv output before the split)
//     q,k  = l2_norm                      (v is NOT normalised)
//     beta = sigmoid(wbeta @ x)
//     gate = softplus(walpha @ x + dt) * ssm_a
//     recurrent step
//     y    = rms_norm(o, ssm_norm) * sigmoid(z)      <- SIGMOID for qwen4exp; qwen3.5 used SiLU
//     out  = ssm_out @ y
//
// FOUR THINGS IN THAT ORDER ARE EASY TO READ PAST, and each produces a plausible number:
//
//   * **SiLU is applied BEFORE the split**, to the whole 10240-wide conv output.  Applying it only to q and
//     k, or after the reshape, is the same arithmetic on different data.
//   * **v is NOT normalised.** `l2_norm` applies to q and k only - two rows of 16 heads, not the 48 of v.
//   * **the `/hc`-style scale on q is `1/sqrt(S)`**, applied by the CALLER because `ref/gdn.py` says the two
//     llama.cpp paths apply it in different places.  It goes on AFTER the norm.
//   * **the state is transposed** relative to the reference: (S, h_v, S) here, (S, S, h_v) there.  That is
//     `gdn.hpp`'s choice and it is the reason `gdn_step`'s arguments are laid out as they are.
//
// THE ACTIVATIONS FOLLOW THE CONTRACT, which is why three different GEMVs appear below: `attn_qkv`,
// `attn_gate` and `ssm_out` are K-quants (Q8_K), while `ssm_alpha` and `ssm_beta` are BF16 (bf16).  Using one
// activation format for all five would be a 0.66-1.41% error on the three that matter - measured, in
// `s_gemv_q8k_parity` and `bf16_gemv_parity`.
#pragma once

#include "strata/core/layout.hpp"
#include "strata/core/weights.hpp"

#include "strata/models/qwen38/kernels/gr.hpp"
#include "strata/models/qwen38/kernels/kv_stream.hpp"
#include "strata/models/qwen38/kernels/ngram.hpp"
#include "strata/models/qwen38/kernels/ple.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <string>

namespace strata::core {

/// Select pinned CUDA BF16/F32 projections for routing.
void layer_set_native_bf16(bool enabled);

/// Every buffer one GDN layer needs, carved from an arena ONCE.  Sizes are functions of `ModelGeometry`, and
/// `gdn_buffers_bytes` returns the total so a caller can size the arena before committing.
struct GdnBuffers {
    // the activation, in the formats the contract asks for.  BOTH quantized images are produced for every
    // layer, because WHICH ONE A WEIGHT WANTS IS A PROPERTY OF THE WEIGHT and the pack mixes them by layer -
    // `attn_qkv` alone is IQ4_XS on 13 layers, Q3_K on 18, Q4_K on 4 and S2 on 1.
    uint8_t* x_q8k = nullptr;      ///< n_embd, block_q8_K
    uint8_t* x_q8_0 = nullptr;     ///< n_embd, block_q8_0
    uint16_t* x_bf16 = nullptr;    ///< n_embd, bf16 bits

    // the qkv path
    float* qkv = nullptr;          ///< conv_channels
    float* conv_out = nullptr;     ///< conv_channels
    float* h = nullptr;            ///< conv_channels = silu(conv_out), and it IS q|k|v in place

    // the per-head scalars and the recurrence
    float* alpha = nullptr;        ///< h_v
    float* beta = nullptr;         ///< h_v
    float* gate = nullptr;         ///< h_v
    float* o = nullptr;            ///< h_v * S
    float* z = nullptr;            ///< value_dim
    float* y = nullptr;            ///< value_dim
    uint8_t* y_q8k = nullptr;      ///< value_dim, block_q8_K
    uint8_t* y_q8_0 = nullptr;     ///< value_dim, block_q8_0

    // the recurrent state, which outlives the call
    float* state = nullptr;        ///< S * h_v * S
    float* conv_state = nullptr;   ///< conv_channels * (d_conv-1)
};

/// Bytes needed for `b`, 16-byte aligned between regions.
uint64_t gdn_buffers_bytes(const ModelGeometry& g);
/// Carves `base` (which must be DEVICE memory) into `b`.  Returns the bytes used.
uint64_t gdn_buffers_init(const ModelGeometry& g, void* base, GdnBuffers& b);

// ================================ the MoE block ================================

/// Buffers for the MoE block, on EVERY layer.
struct MoEBuffers {
    uint16_t* x_bf16 = nullptr;   ///< n_embd, for the ROUTER's weight, which is BF16
    uint16_t* x_f16 = nullptr;    ///< n_embd, for the SHARED EXPERT's weights (see the note in `moe_layer`)
    float* logits = nullptr;      ///< n_expert
    int* ids = nullptr;           ///< k
    float* weights = nullptr;     ///< k
    float* shared = nullptr;      ///< n_embd
    uint8_t* x_q8_0 = nullptr;    ///< n_embd, block_q8_0
                                  ///< whose types are Q2_0/Q4_0/Q5_0/Q8_0/IQ4_NL, which is most of them
    uint8_t* x_q8k = nullptr;     ///< n_embd, block_q8_K - and Q8_K on the K-quant ones
};

uint64_t moe_buffers_bytes(const ModelGeometry& g, int64_t k);
uint64_t moe_buffers_init(const ModelGeometry& g, int64_t k, void* base, MoEBuffers& b);

/// Single-token routing: router GEMV and top-k.
bool moe_route(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b,
               const float* x, void* stream, std::string& err);
/// The verify window's n tokens routed at once (see layer.cpp); bitwise per token what `moe_route` gives.
bool moe_route_window(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b,
                      const float* x, float* logits, int32_t* ids, float* weights, int n, void* stream, std::string& err);
bool moe_combine_parts(const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b, const float* parts,
                       float* out, void* stream, std::string& err);

// ================================ the QSA mixer ================================

/// THE PERSISTENT STATE OF ONE QSA LAYER FOR ONE SEQUENCE: the KV cache, the indexer's pooled keys, the rope
/// tables, and the per-token step buffer.  None of it is scratch - it survives every token.
///
/// `max_cells` is the sequence capacity the arena was sized for, and it fixes the rope table's length: a table
/// shorter than the sequence would have `rope_neox_apply` read past it, which is a wrong rotation rather than a
/// fault.
struct QsaState {
    uint16_t* k_pool = nullptr;      ///< [page][kv_head][page_size][head_dim] fp16 (null in INT8 mode)
    uint16_t* v_pool = nullptr;
    /// Plan v0.3 P7: INT8 KV (qsa_set_kv_int8). Codes [page][kv_head][page_size][head_dim], one FP16 scale per 64.
    bool kv_int8 = false;
    int8_t* k_q = nullptr;
    int8_t* v_q = nullptr;
    uint16_t* k_scale = nullptr;
    uint16_t* v_scale = nullptr;
    /// PR #21: Q4_0 KV with Walsh-Hadamard rotation (qsa_set_kv_q4, kv_q4.hpp): 144 B per cell and head
    bool kv_q4 = false;
    uint8_t* k_q4 = nullptr;
    uint8_t* v_q4 = nullptr;
    /// Hybrid K8V4: K in INT8 (unrotated - the scores stay exact), V in rotated Q4_0 (kv_q4.hpp): 816 B per cell.
    /// Uses k_q/k_scale + v_q4, including with KV streaming. The MTP drafter uses plain INT8 under this setting.
    bool kv_hybrid = false;
    /// K and V go through kv_q4.hpp's Walsh-Hadamard rotation before they are stored, the queries too, the output
    /// back: always for Q4_0, for INT8 by qsa_set_kv_int8_rotate (spreads outlier channels over the scale groups)
    bool kv_rot = false;
    int32_t* page_table = nullptr;   ///< (n_pages,) logical page -> physical page (-1: not resident, streamed)
    int64_t n_pages = 0;
    int64_t max_cells = 0;

    /// KV STREAMING (docs/kv-streaming-design.md, `kv_stream.hpp`). `kv_mode` 0: every page in VRAM, identity
    /// table (n_slots == n_pages, no host copy). 1: streamed - the authoritative K/V in `host`, `n_slots` pages
    /// in VRAM, `map` resolves the selection's blocks on device. The pool pointers above point at the slots.
    int kv_mode = 0;
    int64_t n_slots = 0;
    strata::kernels::KvHostPools host;
    strata::kernels::KvStreamMap map;
    int64_t idx_pooled_rows = 0;     ///< rows of `idx_pooled`

    float* idx_tail = nullptr;       ///< (idx_block - 1, idx_dim): the raw tail of the block being filled
    float* idx_dead = nullptr;       ///< (idx_dim,): the spare slot's key, CONSTANT for the sequence
    float* idx_pooled = nullptr;     ///< (max_cells/idx_block + 2, idx_dim)
    int32_t* idx_block_pos = nullptr;
    /// The K/V and the pooled indexer keys are in page-pool pages (kv_units.hpp; qsa_set_kv_units): per block of
    /// `idx_block` cells, the device address of its unit (less kKvUnitOrigin), and the K/V pointers above and
    /// `idx_pooled` are then offsets within a unit (kv_unit_pools, kv_unit_keys).  Null: the packed arrays above.
    /// Read by the verify windows and the prompt path; the per-token path (canonical packs) does not take it.
    const int64_t* units = nullptr;

    float* cos_tab = nullptr;        ///< (max_cells, n_rot/2), built on the HOST in float64
    bool owns_rope = false;          ///< built the table above (not borrowed with share_rope): it releases it
    float* sin_tab = nullptr;

    /// THE PER-TOKEN COUNTS, IN DEVICE MEMORY - the whole reason this layer can be a graph.  `qsa_step_fill`
    /// computes all four from the position, so one H2D per token updates every count every kernel needs.
    int32_t* step = nullptr;
    int32_t* attention_status = nullptr; ///< per-layer device status, captured D2H to host_step[kStepCount]
    /// The rope positions, (n_head,) int32, all equal to the current position.  `rope_neox_apply` reads its
    /// positions from the DEVICE, so a host scalar here would be an illegal access (and uncapturable).
    int32_t* pos_dev = nullptr;

    /// PINNED HOST STAGING AT FIXED ADDRESSES, and they are not an optimisation.  The uploads in `qsa_layer`
    /// copy FROM these, so a CUDA graph captures the SOURCE POINTER - and the first version of the layer filled
    /// a stack array and a local `std::vector` instead.  Those addresses are dead by the time the graph is
    /// replayed, which is this project's own recorded pitfall ("graph inputs live at fixed addresses") walked
    /// straight into: the replay would read whatever the stack held, and the step counts would be wrong in a way
    /// that looks like a working token.
    ///
    /// Pinned as well as fixed, because a pageable source would make `cudaMemcpyAsync` a synchronous staged
    /// copy and give back the overlap the doorbell protocol exists for.
    int32_t* host_step = nullptr;    ///< (kStepCount + 1,) pinned; final element is attention status
    int32_t* host_pos = nullptr;     ///< (n_head,) pinned
};

/// Plan v0.3 P7: the RoPE cos/sin table (max_cells x n_rot/2 x 2 floats, 64 MiB at 262K) is identical in every
/// QSA layer. `with_rope = false` sizes a state that borrows it; `share_rope` points `st` at another state's table
/// instead of building a copy (the session builds it once, in the first QSA layer).
/// `force_resident`: the K/V stays whole in VRAM even with KV streaming on.
uint64_t qsa_state_bytes(const ModelGeometry& g, int64_t max_cells, bool with_rope = true, bool force_resident = false);
/// KV streaming: keep `cells` cells of each QSA layer in VRAM and the rest in pinned host memory (0: all in VRAM,
/// the default). Set before sizing and initializing the session; a context that fits in `cells` is not streamed.
void qsa_set_kv_resident(int64_t cells);
int64_t qsa_kv_resident();
/// The fewest resident cells a streamed layer may have: one verify window's selections (8 queries x 2,051 cells
/// in whole blocks) must fit at once, with room to spare.
int64_t qsa_kv_resident_min();
/// Pinned host bytes the streamed states hold (their host copies).
uint64_t qsa_kv_host_bytes();
/// Plan v0.3 P7: store K/V as INT8 with FP16 scales per 64 values (half the VRAM of FP16). Set before sizing and
/// initializing the session; default off until gate G-C accepts it.
void qsa_set_kv_int8(bool enabled);
/// INT8 K/V through the Hadamard rotation (off by default: STRATA_KV_ROT=1)
void qsa_set_kv_int8_rotate(bool enabled);
bool qsa_kv_int8();
/// PR #21: store K/V as Q4_0 after a Hadamard rotation (`--kv q4_0`): 576 B per cell, vs 1,056 in INT8.
void qsa_set_kv_q4(bool enabled);
bool qsa_kv_q4();
/// Hybrid K8V4 (`--kv k8v4`): K in INT8, V in rotated Q4_0 - 816 B per cell; streams with --kv-resident too.
void qsa_set_kv_hybrid(bool enabled);
bool qsa_kv_hybrid();
/// The state's KV format for the block-moving functions of kv_stream.hpp (kKvF16 / kKvInt8 / kKvQ4 / kKvHybrid).
inline int qsa_kv_format(const QsaState& st) {
    if (st.kv_hybrid) return strata::kernels::kKvHybrid;   // K8V4: its own three runs (kv_stream.cu)
    return st.kv_q4 ? strata::kernels::kKvQ4 : st.kv_int8 ? strata::kernels::kKvInt8 : strata::kernels::kKvF16;
}
uint64_t qsa_state_init(const ModelGeometry& g, int64_t max_cells, void* base, QsaState& st,
                        const QsaState* share_rope = nullptr, bool force_resident = false);
/// The page pool holds the K/V (QsaState::units): the main layers' states (and the MTP drafter's) are sized and
/// carved without their K/V and pooled keys, and zeroing them leaves those to the pool.  For strata-qwen4; set before
/// sizing and initializing the session. Not with KV streaming.
void qsa_set_kv_units(bool enabled);
/// Gets the indexer's view of a state's keys (with its units, if any).
strata::kernels::QsaIndexerBuffers qsa_indexer_buffers(const QsaState& st);
/// Points a state carved with qsa_set_kv_units at the page pool's units: `units` is the device table of each block's
/// unit (kv_unit_table), and the K/V and pooled-key pointers become offsets within a unit.  For ConversationPages and
/// MtpDrafter::set_kv_in_pages.
void qsa_use_units(const ModelGeometry& g, QsaState& st, const int64_t* units);
/// KV streaming: the pools a reader sees (the VRAM slots) and, when streamed, make the selection's blocks resident.
strata::kernels::QsaAttnPools qsa_attn_pools(const QsaState& st);
void qsa_kv_resolve(const QsaState& st, const ModelGeometry& g, const int32_t* ids, const int32_t* steps, int64_t n_q,
                    int64_t cap, void* stream);
/// The cells a QSA layer's attention reads for its queries.  With an indexer, `select()` runs the indexer's scores
/// and top-k into `ids` (`[rows][cap]`), and `ids` is returned for the attention and the KV resolve to read.  Without
/// one (dense attention) nothing runs and null is returned: every query reads all its cells (qsa_cells.hpp).
template <class Select>
const int32_t* select_cells(const strata::kernels::QsaShapes& s, int32_t* ids, Select&& select) {
    if (!strata::kernels::qsa_has_indexer(s)) return nullptr;
    select();
    return ids;
}
/// Zeroes the pools AND the indexer, so a fresh sequence matches the reference's own `zeros()`.  The KV pool
/// matters even for cells that are never attended, because `kv_gather` reads whatever the selection names.
void qsa_state_zero(const QsaState& st, const ModelGeometry& g, void* stream);

// ================================ PER-STAGE TIMING, DEBUG ONLY ================================
//
/// Scratch for one QSA layer.  Every buffer here is overwritten by every token.
struct QsaBuffers {
    uint8_t* x_q8_0 = nullptr;     ///< n_embd, block_q8_0 - `attn_q` is Q2_0, whose vec_dot_type is Q8_0
    uint8_t* x_q8k = nullptr;      ///< n_embd, block_q8_K - the three K-quant projections
    uint16_t* x_bf16 = nullptr;    ///< n_embd - the two BF16 indexer projections
    float* q_full = nullptr;       ///< n_head * 2 * head_dim: the raw `attn_q` output, q | gate per head
    float* qcur = nullptr;         ///< n_head * head_dim: the FIRST half of each head, contiguously
    float* kcur = nullptr;         ///< n_head_kv * head_dim
    float* vcur = nullptr;         ///< n_head_kv * head_dim
    float* idx_raw = nullptr;      ///< idx_key_dim: NEVER normed and NEVER rotated
    float* q_idx = nullptr;        ///< idx_q_heads * idx_key_dim
    float* cell_scores = nullptr;  ///< max_cells
    int32_t* ids = nullptr;        ///< cap = qsa_selection_width(kTopkMaxCells, s)
    uint16_t* k_scratch = nullptr; ///< cap * n_head_kv * head_dim
    uint16_t* v_scratch = nullptr;
    float* attn = nullptr;         ///< n_head * head_dim
    uint16_t* attn16 = nullptr;    ///< n_head * head_dim, for a fp16-activation consumer
    /// `attn * sigmoid(gate)` in f32 and then in Q8_K - what `attn_output` ACTUALLY wants.  Its weights are
    /// Q4_K/Q5_K/Q6_K, whose `vec_dot_type` is Q8_K, and the fp16 path is worth 0.66-1.41% against the
    /// reference.  `docs/activation-contract.md`.
    float* attn32 = nullptr;
    uint8_t* attn_q8k = nullptr;
    float* attn_scratch = nullptr;   ///< plan v0.3 P3: split-K decode attention partials
};

uint64_t qsa_buffers_bytes(const ModelGeometry& g, int64_t max_cells);
uint64_t qsa_buffers_init(const ModelGeometry& g, int64_t max_cells, void* base, QsaBuffers& b);

// ================================ ONE WHOLE BLOCK ================================

/// The gated-residual stack plus the two buffers the halves hand to each other.
///
/// `R` is (hc, n_embd) and is BOTH the input and the output: `hc` residual streams, each n_embd wide, which is
/// what `gr_read`/`gr_write` exist for.  It is not one vector with a gate.
struct BlockBuffers {
    float* R = nullptr;                       ///< (hc, n_embd)
    float* mixed = nullptr;                   ///< n_embd: what the mixer consumes
    float* block_out = nullptr;               ///< n_embd: what a half produces
    float* inject = nullptr;                  ///< hc: `gr_read`'s per-stream injection, reused per half
    /// Plan v0.3 P3 fused GR: the FFN half's injection lives here (the attention half's stays in `inject`),
    /// because the fused read of one half reads the other half's injection while writing its own.
    float* inject2 = nullptr;                 ///< hc
    float* gr_rs = nullptr;                   ///< hc: the fused read's per-stream 1/rms
    uint8_t* head_q8k = nullptr;              ///< `q8k_bytes(n_embd)`: the head's Q8_K activation image
    strata::kernels::GrWorkspace gr;          ///< `gr_read`'s scratch
};

uint64_t block_buffers_bytes(const ModelGeometry& g);
uint64_t block_buffers_init(const ModelGeometry& g, void* base, BlockBuffers& b);

// ================================ THE TWO ENDS OF A TOKEN ================================

/// Embedding lookup from the native GGUF token embedding table.
bool embed_row(const WeightTable& tables, const ModelGeometry& g, int64_t token, float* out_dev, void* stream,
               std::string& err);

/// Compute the final residual mix in bb.mixed, before the output projection.
bool lm_head_mix(const WeightTable& tables, const ModelGeometry& g, const BlockBuffers& bb,
                 void* stream, std::string& err);

/// THE PER-LAYER OP ORDER of `phases/phase-2-correct-engine.md` P2.S5, architecture Ă„â€šĂ˘â‚¬ĹľÄ‚ËĂ˘â€šÂ¬ÄąË‡Ă„â€šĂ‹ÂÄ‚ËĂ˘â‚¬ĹˇĂ‚Â¬Ă„Ä…Ă‹â€ˇÄ‚â€žĂ˘â‚¬ĹˇÄ‚ËĂ˘â€šÂ¬ÄąË‡Ă„â€šĂ˘â‚¬ĹˇÄ‚â€šĂ‚Â§6.1, for ONE layer:
///
///     gr_read (attn)  ->  mixer  ->  gr_write (attn)
///     gr_read (ffn)   ->  MoE    ->  gr_write (ffn)
///
/// `layer` picks the mixer: `is_qsa_layer` selects `qsa_layer`, otherwise `gdn_layer`.  `pos`/`pos_base` reach
/// the QSA layer and are ignored by GDN, which has no position argument at all - its whole per-token input is
/// `x` and what advances between tokens is its recurrent state.
///
/// **`parts` IS THE CALLER'S**, and that is the architecture's split rather than an omission: the routed experts
/// are the only part of the model that does not fit in VRAM, so the CPU pool and the VRAM-resident experts fill
/// `parts` and this function owns the two ends.  In P2.S5 everything is a miss, so a caller passes whatever the
/// pool produced; the doorbell protocol is what lets it be produced DURING this layer rather than before it.
// ================================ THE PLE (LAYER 1'S PER-LAYER EMBEDDING) ================================
//
// **THIS MODULE EXISTED, WAS PARITY-TESTED, AND WAS NEVER CALLED - WHICH IS WHY GATE C1 FAILED.**  Layer 1 is
// the only layer with `blk.1.ple_*` tensors (six of them) and `block_layer` ran GDN/QSA + GR + MoE without it,
// so the engine computed a different model.  `ple_parity` verifies all three pieces against things that are
// not this project's code - the hash against `ref/ngram.py` with the artifact's own constants, the IQ4_NL row
// read against numpy over the original GGUF, and the block against ggml's own graph - and none of that helps
// if nothing calls it.
//
// THE TABLE IS NOT IN THE PACK.  `per_layer_token_embd.weight` is 51.2e9 elements (28.8 GB) of IQ4_NL in the
// ORIGINAL second GGUF shard, and it is the only tensor this engine reads from the GGUF rather than from the
// canonical pack.  It is also why the PLE is cheap: sixteen 90-byte rows per token is 1440 bytes of traffic,
// against the experts' 664 MB.
struct PleRun {
    /// Null when the PLE is not wired (no table, or a pack without `blk.1.ple_*`).  Then `block_layer_pre`
    /// SKIPS the module entirely, which is what every measurement before this change did.
    strata::kernels::PleTable* table = nullptr;
    strata::kernels::PleWeights w;
    /// The session's PLE state, by pointer so `block_layer_pre` needs no `SessionState`.
    const int32_t* token = nullptr;    ///< the token being decoded
    const int32_t* prev = nullptr;     ///< (2,) predecessors, OLDEST FIRST, `-1` where there is none
    float* hist = nullptr;             ///< NG_HIST x hc_dim NORMALIZED history, row-fastest
    /// The gathered 2560-wide row vector on the DEVICE, and the host staging it is copied from: `gather`
    /// writes HOST memory (the table is a host mapping) and the block wants the device.
    float* emb_dev = nullptr;
    float* emb_host = nullptr;
    /// Internal workspace plus a disjoint normalized export for the next history row.
    /// Allocate ple_run_scratch_bytes(), not merely the lower-level ple_block_scratch_bytes().
    float* scratch = nullptr;
    strata::kernels::PleConsts consts;
    bool ready() const {
        return table != nullptr && table->is_open() && hist != nullptr && emb_dev != nullptr &&
               emb_host != nullptr && scratch != nullptr && token != nullptr && prev != nullptr &&
               (w.key_bf16 != nullptr || w.key_native_data != nullptr) &&
               w.value_bf16 != nullptr &&
               w.norm_key != nullptr && w.norm_query != nullptr && w.norm_conv != nullptr &&
               w.conv1d_f16 != nullptr;
    }
};

/// Internal PLE workspace plus one separate hc_dim normalized row for advancing history.
uint64_t ple_run_scratch_bytes();

}  // namespace strata::core
