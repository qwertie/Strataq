// src/models/qwen38/session.cpp - per-conversation GPU state sizing, carving, and reset.
#include "strata/base/gpu/runtime_calls.hpp"
#include "strata/models/qwen38/session.hpp"
#include "strata/models/qwen38/residual.hpp"
#include "strata/common/kernels/mrope.hpp"
#include "strata/models/qwen38/kernels/ngram.hpp"
#include "strata/models/qwen38/kernels/qsa.hpp"
#include "strata/core/geometry.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace strata::core {

namespace {

constexpr uint64_t SESSION_STATE_ALIGN = 256;

uint64_t align_up(uint64_t n, uint64_t a) { return (n + a - 1) / a * a; }

uint64_t gdn_state_floats(const ModelGeometry& g) {
    return (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
           (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
}

uint64_t ple_hist_bytes(const ModelGeometry& g) {
    return (uint64_t) strata::kernels::NG_HIST * g.hc_dim() * sizeof(float);
}

bool g_pool_state = false;

}  // namespace

bool session_pool_state() {
    return g_pool_state;
}

void session_set_pool_state(bool enabled) {
    g_pool_state = enabled;
    qsa_set_kv_units(enabled);
}

uint64_t session_bytes(const ModelGeometry& g, int64_t max_cells, int64_t k, int64_t layer_lo, int64_t layer_hi,
                       bool with_rope) {
    if (layer_hi < 0 || layer_hi > g.n_layers)
        layer_hi = g.n_layers;
    if (layer_lo < 0)
        layer_lo = 0;
    const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
    const int64_t q_lo = layer_lo / I, q_hi = layer_hi / I;
    const int64_t q_n = std::max<int64_t>(q_hi - q_lo, g.n_qsa_layers() > 0 ? 1 : 0);
    const int64_t gdn_n = std::max<int64_t>((layer_hi - layer_lo) - std::max<int64_t>(q_hi - q_lo, 0), 0);
    uint64_t n = 0;
    n += gdn_buffers_bytes(g);
    if (!g_pool_state)
        n += (uint64_t) gdn_n * gdn_state_floats(g) * 4;
    if (g.n_qsa_layers() > 0)
        n += qsa_state_bytes(g, max_cells, with_rope) + (uint64_t) (q_n - 1) * qsa_state_bytes(g, max_cells, false);
    n += qsa_buffers_bytes(g, max_cells);
    n += moe_buffers_bytes(g, k);
    n += block_buffers_bytes(g);
    n += ple_hist_bytes(g);
    return align_up(n, SESSION_STATE_ALIGN) + 4096;
}

uint64_t session_init(const ModelGeometry& g, int64_t max_cells, int64_t k, void* base, SessionState& s,
                      int64_t layer_lo, int64_t layer_hi, const QsaState* rope_from) {
    uint8_t* p = (uint8_t*) base;
    uint64_t used = 0;
    auto take = [&](uint64_t bytes) {
        uint8_t* r = p + used;
        used = align_up(used + bytes, SESSION_STATE_ALIGN);
        return r;
    };

    s.max_cells = max_cells;
    s.k = k;
    session_set_layers(s, g, layer_lo, layer_hi);

    gdn_buffers_init(g, take(gdn_buffers_bytes(g)), s.gdn);
    s.gdn_state = g_pool_state ? nullptr : (float*) take((uint64_t) s.gdn_alloc * gdn_state_floats(g) * 4);

    const uint64_t first = qsa_state_bytes(g, max_cells, rope_from == nullptr);
    const uint64_t rest = qsa_state_bytes(g, max_cells, false);
    s.qsa_state_arena = take(g.n_qsa_layers() > 0 ? first + (uint64_t) (s.qsa_alloc - 1) * rest : 0);
    s.qsa_states = new QsaState[(size_t) g.n_qsa_layers()]();
    s.qsa_buf_arena = take(qsa_buffers_bytes(g, max_cells));

    uint8_t* qp = (uint8_t*) s.qsa_state_arena;
    for (int64_t j = 0; j < s.qsa_alloc; ++j)
        if (qsa_state_init(g, max_cells, qp + (j == 0 ? 0 : first + (uint64_t) (j - 1) * rest),
                           s.qsa_states[s.qsa_ord0 + j], j == 0 ? rope_from : &s.qsa_states[s.qsa_ord0]) == 0)
            return 0;
    qsa_buffers_init(g, max_cells, s.qsa_buf_arena, s.qsa_bufs);

    s.moe_arena = take(moe_buffers_bytes(g, k));
    moe_buffers_init(g, k, s.moe_arena, s.moe);
    s.block_arena = take(block_buffers_bytes(g));
    block_buffers_init(g, s.block_arena, s.block);
    s.ple_hist = (float*) take(ple_hist_bytes(g));
    s.R = s.block.R;
    return used;
}

void session_set_layers(SessionState& s, const ModelGeometry& g, int64_t layer_lo, int64_t layer_hi) {
    if (layer_hi < 0 || layer_hi > g.n_layers)
        layer_hi = g.n_layers;
    if (layer_lo < 0)
        layer_lo = 0;
    s.layer_lo = layer_lo;
    s.layer_hi = layer_hi;
    const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
    const int64_t q_n_range = layer_hi / I - layer_lo / I;
    s.qsa_ord0 = layer_lo / I;
    s.qsa_alloc = std::max<int64_t>(q_n_range, g.n_qsa_layers() > 0 ? 1 : 0);
    s.gdn_ord0 = layer_lo - layer_lo / I;
    s.gdn_alloc = std::max<int64_t>((layer_hi - layer_lo) - q_n_range, 0);
}

void session_release(SessionState& s) {
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j)
        if (s.qsa_states[j].owns_rope) {
            strata::kernels::rope_table_release(s.qsa_states[j].cos_tab);
            s.qsa_states[j].owns_rope = false;
        }
}

void session_zero(SessionState& s, const ModelGeometry& g, const float* R_init, void* stream) {
    cudaStream_t cs = (cudaStream_t) stream;
    if (R_init != nullptr) {
        for (int64_t c = 0; c < residual_streams(g); ++c)
            gpu::copy_async(s.block.R + (size_t) c * g.n_embd, R_init, (size_t) g.n_embd * 4,
                            cudaMemcpyDeviceToDevice, cs);
    } else {
        gpu::set_bytes_async(s.block.R, 0, (size_t) residual_floats(g) * 4, cs);
    }
    if (s.gdn_state != nullptr)
        gpu::set_bytes_async(s.gdn_state, 0, (size_t) s.gdn_alloc * gdn_state_floats(g) * 4, cs);
    for (int64_t j = 0; j < s.qsa_alloc; ++j)
        qsa_state_zero(s.qsa_states[s.qsa_ord0 + j], g, stream);
    gpu::set_bytes_async(s.ple_hist, 0, (size_t) ple_hist_bytes(g), cs);
    s.ple_prev[0] = -1;
    s.ple_prev[1] = -1;
    s.ple_token = -1;
}

}  // namespace strata::core
