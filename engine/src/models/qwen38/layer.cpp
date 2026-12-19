#include "strata/base/gpu/managed_memory.hpp"
#include "strata/base/gpu/runtime_calls.hpp"
#include "strata/base/settings.hpp"

// src/models/qwen38/layer.cpp - the GDN layer, composed.  See the header for the operation order and its traps.
#include "strata/models/qwen38/layer.hpp"
#include "strata/models/qwen38/kernels/kv_units.hpp"
#include "strata/base/gpu/pin_budget.hpp"
#include "strata/models/qwen38/native_dense.hpp"
#include "strata/models/qwen38/native_head.hpp"
#include "strata/models/qwen38/residual.hpp"
#include "strata/common/kernels/bf16_bits.hpp"
#include "strata/common/kernels/bf16_gemv.hpp"
#include "strata/common/kernels/elementwise.hpp"
#include "strata/models/qwen38/kernels/gdn.hpp"
#include "strata/models/qwen38/kernels/qsa.hpp"
#include "strata/models/qwen38/kernels/kv_q4.hpp"
#include "strata/models/qwen38/kernels/kv_q8.hpp"
#include "strata/common/kernels/quantize_act.hpp"
#include "strata/common/kernels/rope.hpp"
#include "strata/common/kernels/router_top10.hpp"
#include "strata/models/qwen38/kernels/shared_expert.hpp"
#include "strata/common/kernels/native_mmvq.hpp"
#include "strata/models/common/kernels/native_moe.hpp"
#include "strata/models/qwen38/kernels/native_gdn.hpp"
#include "strata/models/qwen38/kernels/native_gdn_preprocess.hpp"
#include "strata/models/common/kernels/native_router.hpp"
#include "strata/models/qwen38/kernels/native_qsa.hpp"
#include "strata/models/qwen38/kernels/native_qsa_indexer.hpp"
#include "strata/common/kernels/mrope.hpp"
#include "strata/models/qwen38/kernels/native_rope.hpp"
#include "strata/models/qwen38/kernels/native_flash_attn.hpp"
#include "strata/models/qwen38/kernels/fused_gr.hpp"
#include "strata/models/qwen38/kernels/qsa_decode_attn.hpp"
#include "strata/models/common/kernels/fused_gdn.hpp"
#include "strata/models/qwen38/kernels/qsa_select.hpp"
#include <algorithm>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#ifndef _WIN32
#include <sys/mman.h>
#endif
#include <vector>
namespace strata::core {
namespace {
constexpr int Q8K_BYTES_PER_BLOCK = 292;
constexpr int Q8K_ELEMS_PER_BLOCK = 256;
constexpr int TPR = 32;

struct LayerRuntimeConfig {
    bool native_bf16_projections = false;
    bool kv_int8 = false;
    bool kv_q4 = false;
    bool kv_hybrid = false;
    bool kv_int8_rot = false;
    int64_t kv_resident = 0;   // KV streaming (docs/kv-streaming-design.md): 0 keeps every cell in VRAM.
    bool kv_units = false;
    uint64_t kv_host_bytes = 0;
};

LayerRuntimeConfig& get_layer_config() {
    static LayerRuntimeConfig cfg;
    return cfg;
}

uint64_t q8k_bytes(int64_t n) { return (uint64_t) (n / Q8K_ELEMS_PER_BLOCK) * Q8K_BYTES_PER_BLOCK; }
uint64_t align_up16(uint64_t n) { return (n + 15) & ~15ull; }

/// One cursor over an arena, so every region is 16-byte aligned without a list of hand-added offsets.
struct Cursor {
    uint8_t* p;
    uint64_t used = 0;
    template <typename T>
    T* take(uint64_t count) {
        T* r = p != nullptr ? (T*) (p + used) : nullptr;
        used = align_up16(used + count * sizeof(T));
        return r;
    }
    uint8_t* take_bytes(uint64_t n) {
        uint8_t* r = p != nullptr ? (p + used) : nullptr;
        used = align_up16(used + n);
        return r;
    }
};

void project_bf16(const float* x, const uint16_t* x_bf16, const uint16_t* weights, float* out,
                  int64_t n_in, int64_t n_out, bool split, void* stream) {
    using namespace strata::kernels;
    if (get_layer_config().native_bf16_projections) bf16_gemv_fp32_mmvf(x, weights, out, n_in, n_out, stream);
    else if (split) bf16_gemv_split(x_bf16, weights, out, n_in, n_out, TPR, stream);
    else bf16_gemv(x_bf16, weights, out, n_in, n_out, stream);
}

uint64_t layout_gdn_buffers(const ModelGeometry& g, void* base, GdnBuffers* out) {
    const int64_t C = g.ssm_conv_channels;
    const int64_t V = g.ssm_value_dim;
    Cursor c{(uint8_t*) base};
    GdnBuffers b{};
    b.x_q8k = c.take_bytes(q8k_bytes(g.n_embd));
    b.x_q8_0 = c.take_bytes((uint64_t) (g.n_embd / 32) * 34);
    b.x_bf16 = c.take<uint16_t>((uint64_t) g.n_embd);
    b.qkv = c.take<float>((uint64_t) C);
    b.conv_out = c.take<float>((uint64_t) C);
    b.h = c.take<float>((uint64_t) C);
    b.alpha = c.take<float>((uint64_t) g.ssm_v_heads);
    b.beta = c.take<float>((uint64_t) g.ssm_v_heads);
    b.gate = c.take<float>((uint64_t) g.ssm_v_heads);
    b.o = c.take<float>((uint64_t) g.ssm_v_heads * g.ssm_state_size);
    b.z = c.take<float>((uint64_t) V);
    b.y = c.take<float>((uint64_t) V);
    b.y_q8k = c.take_bytes(q8k_bytes(V));
    b.y_q8_0 = c.take_bytes((uint64_t) (V / 32) * 34);
    b.state = c.take<float>((uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size);
    b.conv_state = c.take<float>((uint64_t) C * (g.ssm_d_conv - 1));
    if (out != nullptr) *out = b;
    return c.used;
}

uint64_t layout_moe_buffers(const ModelGeometry& g, int64_t k, void* base, MoEBuffers* out) {
    Cursor c{(uint8_t*) base};
    MoEBuffers b{};
    b.x_bf16 = c.take<uint16_t>((uint64_t) g.n_embd);
    b.x_f16 = c.take<uint16_t>((uint64_t) g.n_embd);
    b.logits = c.take<float>((uint64_t) g.n_expert);
    b.ids = c.take<int>((uint64_t) k);
    b.weights = c.take<float>((uint64_t) k);
    b.shared = c.take<float>((uint64_t) g.n_embd);
    b.x_q8_0 = c.take_bytes((uint64_t) (g.n_embd / 32) * 34);
    b.x_q8k = c.take_bytes(q8k_bytes(g.n_embd));
    if (out != nullptr) *out = b;
    return c.used;
}

template <class PoolStruct>
void carve_kv_pools(Cursor& c, const strata::kernels::QsaShapes& s, uint64_t rows, bool hybrid, bool q4, bool int8,
                    PoolStruct& out) {
    const uint64_t q4_row = strata::kernels::kv_q4_bytes_per_head((int) s.head_dim);
    if (hybrid) {
        out.k_q = c.take<int8_t>(rows * s.head_dim);
        out.k_scale = c.take<uint16_t>(rows * (s.head_dim / strata::kernels::KV_Q8_GROUP));
        out.v_q4 = c.take<uint8_t>(rows * q4_row);
    } else if (q4) {
        out.k_q4 = c.take<uint8_t>(rows * q4_row);
        out.v_q4 = c.take<uint8_t>(rows * q4_row);
    } else if (int8) {
        out.k_q = c.take<int8_t>(rows * s.head_dim);
        out.v_q = c.take<int8_t>(rows * s.head_dim);
        out.k_scale = c.take<uint16_t>(rows * (s.head_dim / strata::kernels::KV_Q8_GROUP));
        out.v_scale = c.take<uint16_t>(rows * (s.head_dim / strata::kernels::KV_Q8_GROUP));
    } else {
        out.k_pool = c.take<uint16_t>(rows * s.head_dim);
        out.v_pool = c.take<uint16_t>(rows * s.head_dim);
    }
}
}  // namespace

void layer_set_native_bf16(bool enabled) { get_layer_config().native_bf16_projections = enabled; }
void qsa_set_kv_int8(bool enabled) { get_layer_config().kv_int8 = enabled; }
void qsa_set_kv_int8_rotate(bool enabled) { get_layer_config().kv_int8_rot = enabled; }
bool qsa_kv_int8() { return get_layer_config().kv_int8; }
void qsa_set_kv_q4(bool enabled) { get_layer_config().kv_q4 = enabled; }
bool qsa_kv_q4() { return get_layer_config().kv_q4; }
void qsa_set_kv_hybrid(bool enabled) { get_layer_config().kv_hybrid = enabled; }
bool qsa_kv_hybrid() { return get_layer_config().kv_hybrid; }

uint64_t gdn_buffers_bytes(const ModelGeometry& g) { return layout_gdn_buffers(g, nullptr, nullptr); }
uint64_t gdn_buffers_init(const ModelGeometry& g, void* base, GdnBuffers& b) { return layout_gdn_buffers(g, base, &b); }
// ================================ the MoE block ================================
uint64_t moe_buffers_bytes(const ModelGeometry& g, int64_t k) { return layout_moe_buffers(g, k, nullptr, nullptr); }
uint64_t moe_buffers_init(const ModelGeometry& g, int64_t k, void* base, MoEBuffers& b) {
    return layout_moe_buffers(g, k, base, &b);
}
bool moe_route(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b,
               const float* x, void* stream, std::string& err) {
    using namespace strata::kernels;
    const LayerView v(tables, layer);
    const WeightRef* w_router = v.get("ffn_gate_inp.weight");
    if (w_router == nullptr) { err = v.name("ffn_gate_inp.weight") + " is missing"; return false; }
    if (k < 1 || k > 64) { err = "moe_route: k must be 1..64"; return false; }
    if (!get_layer_config().native_bf16_projections) f32_to_bf16_bulk(x, b.x_bf16, g.n_embd, stream);
    project_bf16(x, b.x_bf16, (const uint16_t*) w_router->data, b.logits, g.n_embd, g.n_expert, true, stream);
    if (native_router_enabled() && g.n_expert == 512 && k == 10) {
        try { native_router_top10(b.logits, b.ids, b.weights, stream); }
        catch (const std::exception& error) { err = v.name("router") + ": " + error.what(); return false; }
    } else {
        router_top10(b.logits, 1, (int) g.n_expert, (int) k, b.ids, b.weights, stream);
    }
    return true;
}
// The verify window's routing: n tokens' logits in one BF16 projection and their top-k in one launch, each token
// bitwise what `moe_route` gives it (the projection is the same kernel per column, the top-k kernel is per token).
bool moe_route_window(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b,
                      const float* x, float* logits, int32_t* ids, float* weights, int n, void* stream, std::string& err) {
    using namespace strata::kernels;
    const bool batched = get_layer_config().native_bf16_projections &&
                         !(native_router_enabled() && g.n_expert == 512 && k == 10) &&
                         !strata::settings().is_on("route-per-token", false);
    if (!batched || n == 1) {
        for (int t = 0; t < n; ++t) {
            MoEBuffers mb = b;
            mb.logits = logits + t * g.n_expert; mb.ids = ids + t * k; mb.weights = weights + t * k;
            if (!moe_route(tables, g, layer, k, mb, x + t * g.n_embd, stream, err)) return false;
        }
        return true;
    }
    const LayerView v(tables, layer);
    const WeightRef* w_router = v.get("ffn_gate_inp.weight");
    if (w_router == nullptr) { err = v.name("ffn_gate_inp.weight") + " is missing"; return false; }
    if (strata::settings().is_on("route-proj-per-token", false))
        for (int t = 0; t < n; ++t)
            bf16_gemv_fp32_mmvf(x + t * g.n_embd, (const uint16_t*) w_router->data, logits + t * g.n_expert, g.n_embd,
                                g.n_expert, stream);
    else
        bf16_gemv_fp32_mmvf_cols(x, (const uint16_t*) w_router->data, logits, g.n_embd, g.n_expert, n, stream);
    router_top10(logits, n, (int) g.n_expert, (int) k, ids, weights, stream);
    return true;
}
bool moe_combine_parts(const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b, const float* parts,
                       float* out, void* stream, std::string& err) {
    using namespace strata::kernels;
    if (k < 1 || k > 64) { err = "moe_finish: k must be 1..64"; return false; }
    // ---- the combination: sum of w[i] * parts[i], plus the shared output ADDED PLAIN.
//
// **`parts` IS COMBINED WITH `b.weights`, WHICH `moe_route` WROTE FOR *THIS* LAYER.**  That is the whole
// reason this is a separate function: a caller that passes the previous layer's expert vectors gets
// `sum_j w_l[j] * expert_{ids_{l-1},j}(x_{l-1})`, which is finite, fluent and not the model.
try {
    if (native_moe_combine_enabled()) native_moe_combine(parts, b.weights, b.shared, out, g.n_embd, k, stream);
    else moe_combine(parts, b.weights, b.shared, out, g.n_embd, k, stream);
} catch (const std::exception& error) {
    err = "blk." + std::to_string(layer) + ".moe_combine" + ": " + error.what();
    return false;
}
return true;}
// ================================ the QSA mixer ================================
namespace {
using strata::kernels::QsaIndexerBuffers;
using strata::kernels::QsaShapes;

// The KV host copy: pinned and device-mapped. cudaHostAlloc is the default, but under WSL2 the driver caps what
// cudaHostAlloc(Mapped) may pin at about 1 GiB in all, while cudaHostRegister of ordinary memory is not capped there.
// So under WSL2, detected as generate.cpp's
// under_wddm() does (/dev/dxg, the device its GPU goes through to the Windows driver), the copy is anonymous memory
// registered Portable|Mapped before any page is touched, which also leaves WSL's small cudaHostAlloc budget to the
// staging buffers. Elsewhere cudaHostAlloc stays first. Either way the other method is the fallback when the first
// is refused. STRATA_KV_HOST_REGISTER=1/0 forces registering first or cudaHostAlloc first. Like the cudaHostAlloc
// copy it lives as long as the process.
uint8_t* kv_host_alloc(uint64_t bytes) {
    auto host_alloc = [](uint64_t n) -> uint8_t* {
        uint8_t* h = nullptr;
        if (strata::core::host_alloc_guarded((void**) &h, n, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) return h;
        (void) cudaGetLastError();
        return nullptr;
    };
#ifdef _WIN32
    return host_alloc(bytes);
#else
    static const bool register_first = [] {
        if (const int on = strata::settings().tri("kv-host-register"); on >= 0) return on == 1;
        return std::filesystem::exists("/dev/dxg");
    }();
    auto register_anon = [](uint64_t n) -> uint8_t* {
        void* m = mmap(nullptr, (size_t) n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m == MAP_FAILED) return nullptr;
        if (cudaHostRegister(m, (size_t) n, cudaHostRegisterPortable | cudaHostRegisterMapped) != cudaSuccess) {
            (void) cudaGetLastError();
            munmap(m, (size_t) n);
            return nullptr;
        }
        static bool said = false;
        if (!said) {
            std::fprintf(stderr, "strata: KV streaming: the host copy is pinned with cudaHostRegister\n");
            said = true;
        }
        return (uint8_t*) m;
    };
    if (register_first) {
        if (uint8_t* m = register_anon(bytes)) return m;
        return host_alloc(bytes);
    }
    if (uint8_t* h = host_alloc(bytes)) return h;
    return register_anon(bytes);
#endif
}

/// How one state holds its K/V: `mode` as in QsaState::kv_mode, `slots` VRAM pages of `pages` logical ones.
struct KvPlan {
    int mode = 0;
    int64_t pages = 0, slots = 0, pooled_rows = 0;
};
KvPlan kv_plan(const QsaShapes& s, int64_t max_cells, bool force_resident) {
    KvPlan p;
    p.pages = (max_cells + s.page_size - 1) / s.page_size;
    p.slots = p.pages;
    p.pooled_rows = strata::kernels::qsa_has_indexer(s) ? max_cells / s.idx_block + 2 : 0;
    // A/B only: STRATA_KV_MAIN_OFF keeps every state fully resident
    static const bool main_off = strata::settings().is_on("kv-main-off", false);
    // Dense attention (no indexer) reads every cell for every token, so a window smaller than the context cannot hold
    // what one step needs: its states are always fully resident.
    const bool dense = !strata::kernels::qsa_has_indexer(s);
    const int64_t kv_resident = get_layer_config().kv_resident;
    if (kv_resident <= 0 || force_resident || main_off || dense) return p;
    const int64_t r = (std::max(kv_resident, qsa_kv_resident_min()) + s.page_size - 1) / s.page_size;
    if (r < p.pages) { p.mode = 1; p.slots = r; }
    return p;
}
uint64_t kv_pool_bytes(const QsaShapes& s, int64_t pages, bool hybrid, bool int8) {
    if (hybrid) {   // K8V4: the INT8 K half (codes + scales) plus the Q4_0 V half (kv_q4.hpp's rotation)
        const uint64_t rows = (uint64_t) pages * s.page_size * s.n_head_kv;
        return rows * (uint64_t) s.head_dim + rows * (uint64_t) (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2 +
               rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim) + 64;
    }
    if (get_layer_config().kv_q4) return (uint64_t) pages * s.page_size * strata::kernels::kv_q4_bytes_per_cell(s) + 64;
    return int8 ? (uint64_t) pages * s.page_size * strata::kernels::kv_q8_bytes_per_cell(s) + 64
                : (uint64_t) pages * s.n_head_kv * s.page_size * s.head_dim * 2 * 2;
}
}  // namespace

void qsa_set_kv_resident(int64_t cells) { get_layer_config().kv_resident = cells > 0 ? cells : 0; }
void qsa_set_kv_units(bool enabled) { get_layer_config().kv_units = enabled; }
int64_t qsa_kv_resident() { return get_layer_config().kv_resident; }
// The least KV window a streamed session keeps in VRAM (cells): 4096 (was 20480; a window of 4096 and of 8192 gave the same tokens as 20480 with the cache fixed and route tail
// skip off, 2 requests at 128K, 20K- and 8K-token prompts; setup still writes 32768, fit_start walks 20480 / 8192 / 4096 only on a card that is short).  STRATA_KV_RESIDENT_MIN=N overrides (the
// selection reads at most idx_top_k + idx_block - 1 cells per row, so a window of a few thousand cells holds it; the pool must hold the blocks of every row of a verify window).
int64_t qsa_kv_resident_min() {
    static const int64_t v = [] {
        const long long n = strata::settings().i64_or("kv-resident-min", 0);
        return n >= 1024 ? (int64_t) n : (int64_t) 4096;
    }();
    return v;
}
uint64_t qsa_kv_host_bytes() { return get_layer_config().kv_host_bytes; }

uint64_t qsa_state_bytes(const ModelGeometry& g, int64_t max_cells, bool with_rope, bool force_resident) {
    const LayerRuntimeConfig& cfg = get_layer_config();
    const QsaShapes s = strata::kernels::qsa_shapes(g);
    const KvPlan p = kv_plan(s, max_cells, force_resident);
    const bool units = cfg.kv_units;
    uint64_t n = 0;
    if (!units)
        n += kv_pool_bytes(s, p.slots, cfg.kv_hybrid,
                           cfg.kv_int8 || cfg.kv_hybrid) + 4 * 16;   // K/V pools (the VRAM slots)
    n += (uint64_t) p.pages * 4;                                               // page_table
    if (p.mode == 1) n += strata::kernels::kv_stream_map_bytes(p.slots) + 6 * 16;   // the residency map
    n += (uint64_t) strata::kernels::qsa_indexer_tail_floats(s) * 4;           // tail
    n += (uint64_t) strata::kernels::qsa_indexer_key_floats(s) * 4;            // dead
    if (!units) n += (uint64_t) p.pooled_rows * s.idx_dim * 4;                 // pooled
    n += 16;                                                                   // block_pos
    if (with_rope) n += (uint64_t) max_cells * (s.n_rot / 2) * 4 * 2;          // cos + sin tables
    n += strata::kernels::qsa_step_bytes() + 16;                               // counts and aligned attention status
    n += (uint64_t) s.n_head * 4;                                              // pos_dev
    return align_up16(n) + 256;
}

uint64_t qsa_state_init(const ModelGeometry& g, int64_t max_cells, void* base, QsaState& st,
                        const QsaState* share_rope, bool force_resident) {
    LayerRuntimeConfig& cfg = get_layer_config();
    const QsaShapes s = strata::kernels::qsa_shapes(g);
    const KvPlan p = kv_plan(s, max_cells, force_resident);
    const int64_t pages = p.pages;
    Cursor c{(uint8_t*) base};
    st.kv_int8 = cfg.kv_int8 && !cfg.kv_q4;
    st.kv_q4 = cfg.kv_q4;
    // Hybrid K8V4, main layers only (the drafter's state is created with the settings toggled to INT8 -
    // mtp.cpp). A streamed one keeps its host copy in the same three runs (kv_stream.cu, kKvHybrid).
    if (cfg.kv_hybrid) {
        st.kv_hybrid = true;
        st.kv_int8 = false;
        st.kv_q4 = false;
    }
    st.kv_rot = st.kv_q4 || (st.kv_int8 && cfg.kv_int8_rot);   // K8V4 rotates only V (below)
    st.kv_mode = p.mode;
    st.n_slots = p.slots;
    const uint64_t rows = (uint64_t) p.slots * s.n_head_kv * s.page_size;   // VRAM rows: the slots
    if (!cfg.kv_units)
        carve_kv_pools(c, s, rows, st.kv_hybrid, st.kv_q4, st.kv_int8, st);
    st.page_table = c.take<int32_t>((uint64_t) pages);
    st.n_pages = pages;
    st.max_cells = max_cells;
    st.map = strata::kernels::KvStreamMap{};
    st.map.page_table = st.page_table;
    st.map.n_blocks = pages;
    st.map.n_slots = p.slots;
    if (p.mode == 1) {
        st.map.slot_block = c.take<int32_t>((uint64_t) p.slots);
        st.map.slot_stamp = c.take<int32_t>((uint64_t) p.slots);
        st.map.slot_ref = c.take<int32_t>((uint64_t) p.slots);
        st.map.miss_block = c.take<int32_t>((uint64_t) p.slots);
        st.map.miss_slot = c.take<int32_t>((uint64_t) p.slots);
        st.map.ctl = c.take<int32_t>((uint64_t) strata::kernels::kKvCtlInts);
    }
    st.idx_tail = c.take<float>((uint64_t) strata::kernels::qsa_indexer_tail_floats(s));
    st.idx_dead = c.take<float>((uint64_t) strata::kernels::qsa_indexer_key_floats(s));
    if (!cfg.kv_units) {
        st.idx_pooled_rows = p.pooled_rows;
        st.idx_pooled = c.take<float>((uint64_t) p.pooled_rows * s.idx_dim);
    }
    st.idx_block_pos = c.take<int32_t>(1);
    if (share_rope != nullptr) {
        st.cos_tab = share_rope->cos_tab;
        st.sin_tab = share_rope->sin_tab;
    } else {
        st.cos_tab = c.take<float>((uint64_t) max_cells * (s.n_rot / 2));
        st.sin_tab = c.take<float>((uint64_t) max_cells * (s.n_rot / 2));
    }
    st.step = c.take<int32_t>((uint64_t) strata::kernels::kStepCount);
    st.attention_status = c.take<int32_t>(1);
    st.pos_dev = c.take<int32_t>((uint64_t) s.n_head);
    // the pinned staging the uploads copy FROM - see the note on `host_step` in the header
    if (strata::core::host_alloc_guarded((void**) &st.host_step, strata::kernels::qsa_step_bytes() + sizeof(int32_t),
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        strata::core::host_alloc_guarded((void**) &st.host_pos, (size_t) s.n_head * 4, cudaHostAllocMapped | cudaHostAllocPortable) !=
            cudaSuccess) {
        return 0;   // the caller sees a zero byte count; a half-built state is worse than none
    }
    st.host_step[strata::kernels::kStepCount] = 0;
    // KV streaming: the authoritative K/V of every cell, pinned and device-mapped, in the identity layout
    st.host = strata::kernels::KvHostPools{};
    if (p.mode != 0) {
        const uint64_t hrows = (uint64_t) pages * s.n_head_kv * s.page_size;
        const uint64_t bytes = (uint64_t) pages * strata::kernels::kv_block_bytes(s, qsa_kv_format(st)) + 4 * 256;
        uint8_t* h = nullptr;
        uint8_t* d = nullptr;
        if ((h = kv_host_alloc(bytes)) == nullptr ||
            cudaHostGetDevicePointer((void**) &d, h, 0) != cudaSuccess) {
            // both cudaHostRegister and cudaHostAlloc were refused (kv_host_alloc): usually not enough free RAM
            if (p.mode == 1) std::fprintf(stderr, "error: strata: KV streaming: cannot pin %.2f GiB of RAM for a layer's KV copy "
                                 "(%.2f GiB pinned so far): RAM or the driver refused to pin it - lower the context, "
                                 "or run without --kv-resident\n", (double) bytes / 1073741824.0,
                                 (double) cfg.kv_host_bytes / 1073741824.0);
            return 0;
        }
        cfg.kv_host_bytes += bytes;
        Cursor hc{d};
        carve_kv_pools(hc, s, hrows, st.kv_hybrid, st.kv_q4, st.kv_int8, st.host);
    }
    // THE ROPE TABLE IS BUILT ON THE HOST IN FLOAT64 and uploaded once, because the reference computes its
    // frequencies in float64 and reproducing that on device means double-precision `pow`/`cos` that need not
    // agree with the host's libm.  A table shorter than the sequence would have the rotation read past it.
    // The process's rope scaling (none by default) is INSIDE the table - the rotation kernels cannot tell.
    if (share_rope == nullptr) {
        std::vector<float> hc((size_t) max_cells * (s.n_rot / 2)), hs((size_t) max_cells * (s.n_rot / 2));
        strata::kernels::build_rope_table((int) s.n_rot, strata::kernels::rope_scaling(), (int) max_cells,
                                          hc.data(), hs.data());
        gpu::copy(st.cos_tab, hc.data(), hc.size() * 4, cudaMemcpyHostToDevice);
        gpu::copy(st.sin_tab, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice);
        st.owns_rope = true;
        if (s.n_rot == 64)   // the native and prompt-path rope kernels read it (mrope.hpp, STRATA_ROPE_TABLE=1)
            strata::kernels::rope_table_set(st.cos_tab, st.sin_tab, (int) max_cells, strata::kernels::rope_scaling());
    }
    // the page table starts as the IDENTITY, which is the simplest legal mapping and what a caller that does
    // not page at all wants; a streamed state starts with nothing resident.
    if (p.mode == 0) {
        std::vector<int32_t> tab((size_t) pages);
        for (int64_t i = 0; i < pages; ++i) tab[(size_t) i] = (int32_t) i;
        gpu::copy(st.page_table, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice);
    } else {
        strata::kernels::kv_stream_reset(st.map, nullptr);
    }
    gpu::synchronize_device();
    return c.used;
}

void qsa_state_zero(const QsaState& st, const ModelGeometry& g, void* stream) {
    const QsaShapes s = strata::kernels::qsa_shapes(g);
    cudaStream_t cs = (cudaStream_t) stream;
    gpu::set_bytes_async(st.idx_tail, 0, (size_t) strata::kernels::qsa_indexer_tail_floats(s) * 4, cs);
    gpu::set_bytes_async(st.idx_dead, 0, (size_t) strata::kernels::qsa_indexer_key_floats(s) * 4, cs);
    if (st.units != nullptr || st.idx_pooled == nullptr)
        return;   // the pool's owner zeroes the pages it gives the conversation
    const size_t rows = (size_t) st.n_slots * s.n_head_kv * s.page_size;
    if (st.kv_hybrid) {
        gpu::set_bytes_async(st.k_q, 0, rows * s.head_dim, cs);
        gpu::set_bytes_async(st.k_scale, 0, rows * (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2, cs);
        gpu::set_bytes_async(st.v_q4, 0, rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), cs);
    } else if (st.kv_q4) {
        gpu::set_bytes_async(st.k_q4, 0, rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), cs);
        gpu::set_bytes_async(st.v_q4, 0, rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), cs);
    } else if (st.kv_int8) {
        gpu::set_bytes_async(st.k_q, 0, rows * s.head_dim, cs);
        gpu::set_bytes_async(st.v_q, 0, rows * s.head_dim, cs);
        gpu::set_bytes_async(st.k_scale, 0, rows * (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2, cs);
        gpu::set_bytes_async(st.v_scale, 0, rows * (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2, cs);
    } else {
        gpu::set_bytes_async(st.k_pool, 0, rows * s.head_dim * 2, cs);
        gpu::set_bytes_async(st.v_pool, 0, rows * s.head_dim * 2, cs);
    }
    // A streamed state starts over with nothing resident. Its host copy is not cleared (GBs over PCIe per new
    // conversation): no reader names a cell before this sequence has written it, and a block copied in whole
    // carries the unwritten cells past the end, which nothing reads.
    if (st.kv_mode == 1) strata::kernels::kv_stream_reset(st.map, stream);
    gpu::set_bytes_async(st.idx_pooled, 0, (size_t) st.idx_pooled_rows * s.idx_dim * 4, cs);
}

strata::kernels::QsaAttnPools qsa_attn_pools(const QsaState& st) {
    strata::kernels::QsaAttnPools pools;
    pools.page_table = st.page_table;
    if (st.kv_hybrid) { pools.k_q = st.k_q; pools.k_scale = st.k_scale; pools.v_q4 = st.v_q4; }
    else if (st.kv_q4) { pools.k_q4 = st.k_q4; pools.v_q4 = st.v_q4; }
    else if (st.kv_int8) { pools.k_q = st.k_q; pools.v_q = st.v_q; pools.k_scale = st.k_scale; pools.v_scale = st.v_scale; }
    else { pools.k_pool = st.k_pool; pools.v_pool = st.v_pool; }
    pools.units = st.units;
    return pools;
}

strata::kernels::QsaIndexerBuffers qsa_indexer_buffers(const QsaState& st) {
    return {st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos, st.units};
}

void qsa_use_units(const ModelGeometry& g, QsaState& st, const int64_t* units) {
    const auto f = (strata::kernels::KvFormat) qsa_kv_format(st);
    const strata::kernels::KvUnitLayout u = strata::kernels::kv_unit_layout(strata::kernels::qsa_shapes(g), f);
    const strata::kernels::QsaAttnPools p = strata::kernels::kv_unit_pools(u, f, units);
    // the attention's view is read-only; the appends write through the state's pointers, the same offsets
    st.k_pool = const_cast<uint16_t*>(p.k_pool);
    st.v_pool = const_cast<uint16_t*>(p.v_pool);
    st.k_q = const_cast<int8_t*>(p.k_q);
    st.v_q = const_cast<int8_t*>(p.v_q);
    st.k_scale = const_cast<uint16_t*>(p.k_scale);
    st.v_scale = const_cast<uint16_t*>(p.v_scale);
    st.k_q4 = const_cast<uint8_t*>(p.k_q4);
    st.v_q4 = const_cast<uint8_t*>(p.v_q4);
    st.idx_pooled = strata::kernels::kv_unit_keys(u);
    st.units = units;
}

namespace {
// The sizes of a QsaBuffers' selection buffers, in elements: the indexer's key, query and scores, and the ids (with
// the gather scratch that follows them).  Dense attention (no indexer) reads every cell straight from the pools and
// needs none of them.
struct QsaSelectionSizes { int64_t idx_key, idx_q, scores, ids; };
QsaSelectionSizes qsa_selection_sizes(const ModelGeometry& g, const QsaShapes& s, int64_t max_cells, int64_t cap) {
    if (!strata::kernels::qsa_has_indexer(s)) return {0, 0, 0, 0};
    return {g.idx_key_dim, g.idx_q_heads * g.idx_key_dim, max_cells, cap};
}
}  // namespace

void qsa_kv_resolve(const QsaState& st, const ModelGeometry& g, const int32_t* ids, const int32_t* steps, int64_t n_q,
                    int64_t cap, void* stream) {
    if (st.kv_mode != 1) return;
    strata::kernels::kv_stream_resolve(st.map, qsa_attn_pools(st), st.host, qsa_kv_format(st), ids, steps, n_q, cap,
                                       strata::kernels::qsa_shapes(g), stream);
}

namespace {
uint64_t layout_qsa_buffers(const ModelGeometry& g, int64_t max_cells, void* base, QsaBuffers* out) {
    const QsaShapes s = strata::kernels::qsa_shapes(g);
    const int64_t cap = strata::kernels::qsa_attention_capacity(s, max_cells);
    const QsaSelectionSizes z = qsa_selection_sizes(g, s, max_cells, cap);
    Cursor c{(uint8_t*) base};
    QsaBuffers b{};
    b.x_q8k = c.take_bytes(q8k_bytes(g.n_embd));
    b.x_q8_0 = c.take_bytes((uint64_t) (g.n_embd / 32) * 34);
    b.x_bf16 = c.take<uint16_t>((uint64_t) g.n_embd);
    b.q_full = c.take<float>((uint64_t) g.n_head * 2 * g.head_dim);
    b.qcur = c.take<float>((uint64_t) g.n_head * g.head_dim);
    b.kcur = c.take<float>((uint64_t) g.n_head_kv * g.head_dim);
    b.vcur = c.take<float>((uint64_t) g.n_head_kv * g.head_dim);
    b.idx_raw = c.take<float>((uint64_t) z.idx_key);
    b.q_idx = c.take<float>((uint64_t) z.idx_q);
    b.cell_scores = c.take<float>((uint64_t) z.scores);
    b.ids = c.take<int32_t>((uint64_t) z.ids);
    b.k_scratch = c.take<uint16_t>((uint64_t) z.ids * g.n_head_kv * g.head_dim);
    b.v_scratch = c.take<uint16_t>((uint64_t) z.ids * g.n_head_kv * g.head_dim);
    b.attn = c.take<float>((uint64_t) g.n_head * g.head_dim);
    b.attn16 = c.take<uint16_t>((uint64_t) g.n_head * g.head_dim);
    b.attn32 = c.take<float>((uint64_t) g.n_head * g.head_dim);
    b.attn_q8k = c.take_bytes(q8k_bytes(g.n_head * g.head_dim));
    b.attn_scratch = c.take<float>(strata::kernels::qsa_decode_attn_scratch_floats(cap, s));
    if (out != nullptr) *out = b;
    return c.used;
}
}  // namespace

uint64_t qsa_buffers_bytes(const ModelGeometry& g, int64_t max_cells) {
    return layout_qsa_buffers(g, max_cells, nullptr, nullptr) + 256;
}
uint64_t qsa_buffers_init(const ModelGeometry& g, int64_t max_cells, void* base, QsaBuffers& b) {
    return layout_qsa_buffers(g, max_cells, base, &b);
}
// ================================ THE TWO ENDS OF A TOKEN ================================
bool embed_row(const WeightTable&, const ModelGeometry&, int64_t token, float* out_dev,
               void* stream, std::string& err) {
    const NativeEmbed* ne = native_embed();
    if (!ne) {
        err = "embed_row: native embedding table is not loaded (legacy canonical S2 packs were retired)";
        return false;
    }
    if (token < 0 || out_dev == nullptr) { err = "embed_row: invalid token or output"; return false; }
    ne->gather_one(token, out_dev, stream);
    return true;
}
bool lm_head_mix(const WeightTable& tables, const ModelGeometry& g, const BlockBuffers& bb,
                 void* stream, std::string& err) {
    ResidualWeights w;
    if (!find_residual_weights(tables, g, 0, ResidualHalf::Head, stream, w, err)) return false;
    residual_read(g, w, bb.R, bb.gr, bb.mixed, bb.inject, stream);
    return true;
}
// ================================ ONE WHOLE BLOCK ================================
namespace {
uint64_t layout_block_buffers(const ModelGeometry& g, void* base, BlockBuffers* out) {
    const strata::kernels::GrShapes s = residual_gr_shapes(g);
    const int64_t hc = residual_streams(g);
    Cursor c{(uint8_t*) base};
    BlockBuffers b{};
    b.R = c.take<float>((uint64_t) residual_floats(g));
    b.mixed = c.take<float>((uint64_t) g.n_embd);
    b.block_out = c.take<float>((uint64_t) g.n_embd);
    b.inject = c.take<float>((uint64_t) hc);
    b.inject2 = c.take<float>((uint64_t) hc);
    b.gr_rs = c.take<float>((uint64_t) hc);
    b.head_q8k = c.take_bytes(q8k_bytes(g.n_embd));
    if (g.has_hyper_connections()) {
        uint8_t* grw = c.take_bytes(strata::kernels::gr_workspace_bytes(s));
        if (out != nullptr) strata::kernels::gr_workspace_init(s, grw, b.gr);
    }
    if (out != nullptr) *out = b;
    return c.used;
}
}  // namespace

uint64_t block_buffers_bytes(const ModelGeometry& g) { return layout_block_buffers(g, nullptr, nullptr) + 256; }
uint64_t block_buffers_init(const ModelGeometry& g, void* base, BlockBuffers& b) {
    return layout_block_buffers(g, base, &b);
}
uint64_t ple_run_scratch_bytes() {
    // Internal workspace followed by a disjoint normalized export used for the next history row.
    return strata::kernels::ple_block_scratch_bytes() + strata::core::get_kernel_geometry().hc_dim() * sizeof(float);
}

}  // namespace strata::core
