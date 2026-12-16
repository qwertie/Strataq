// src/models/qwen38/residual.cpp - the residual around each half of a layer (residual.hpp).
#include "strata/models/qwen38/residual.hpp"

#include "strata/common/kernels/elementwise.hpp"
#include "strata/models/qwen38/kernels/fused_gr.hpp"
#include "strata/models/qwen38/kernels/verify_kernels.hpp"
#include "strata/models/qwen38/native_dense.hpp"

namespace strata::core {

namespace {
constexpr float kRmsEps = 1e-6f;

bool find_hc_weights(const WeightTable& tables, int64_t layer, ResidualHalf half, void* stream, ResidualWeights& out,
                     std::string& err);
bool find_plain_weights(const WeightTable& tables, int64_t layer, ResidualHalf half, ResidualWeights& out,
                        std::string& err);
}  // namespace

bool find_residual_weights(const WeightTable& tables, const ModelGeometry& g, int64_t layer, ResidualHalf half,
                           void* stream, ResidualWeights& out, std::string& err) {
    out = {};
    return g.has_hyper_connections() ? find_hc_weights(tables, layer, half, stream, out, err)
                                     : find_plain_weights(tables, layer, half, out, err);
}

void residual_read_rows(const ModelGeometry& g, const ResidualWeights& w, const float* R, int64_t T,
                        const strata::kernels::GrWorkspace& ws, float* mixed, float* inject, void* stream) {
    if (g.has_hyper_connections()) {
        // without the multi-row scratch, gr_read_multi runs gr_read row by row: one token's read is gr_read's
        strata::kernels::gr_read_multi(R, w.norm, w.down, w.up, w.inject, kRmsEps, residual_gr_shapes(g), ws, nullptr,
                                       nullptr, nullptr, mixed, inject, (int) T, stream);
        return;
    }
    strata::kernels::plain_residual_rows(R, nullptr, nullptr, w.norm, g.n_embd, (int) T, kRmsEps, mixed, nullptr,
                                         stream);
}

bool residual_write_read_rows(const ModelGeometry& g, const ResidualWeights& w, float* R, int64_t T,
                              const float* block_out, const float* inject_prev, const strata::kernels::GrWorkspace& ws,
                              float* mixed, float* inject, void* q8_out, void* stream) {
    if (g.has_hyper_connections()) {
        if (block_out != nullptr)
            residual_write_rows(g, R, block_out, inject_prev, T, stream);
        residual_read_rows(g, w, R, T, ws, mixed, inject, stream);
        return false;
    }
    strata::kernels::plain_residual_rows(R, R, block_out, w.norm, g.n_embd, (int) T, kRmsEps, mixed, q8_out, stream);
    return q8_out != nullptr;
}

void residual_write_rows(const ModelGeometry& g, float* R, const float* block_out, const float* inject, int64_t T,
                         void* stream) {
    // (one token's write is gr_write's: gr_write_multi takes its multi-row kernel only for two or more)
    if (g.has_hyper_connections())
        strata::kernels::gr_write_multi(R, block_out, inject, residual_gr_shapes(g), R, (int) T, stream);
    else
        strata::kernels::add_inplace(R, block_out, T * g.n_embd, stream);
}

void residual_init_rows(const ModelGeometry& g, const float* emb, float* R, int64_t T, void* stream) {
    strata::kernels::broadcast_streams(emb, R, g.n_embd, (int) residual_streams(g), (int) T, stream);
}

bool residual_fusable(const ModelGeometry& g) {
    // fused_gr_supported alone is not enough: a compiled shape without hyper-connections has hc = 0 too
    return g.has_hyper_connections() && strata::kernels::fused_gr_supported(g.n_embd, g.hc, g.hc_lr);
}

namespace {

bool find_hc_weights(const WeightTable& tables, int64_t layer, ResidualHalf half, void* stream, ResidualWeights& out,
                     std::string& err) {
    if (half == ResidualHalf::Head) {
        const WeightRef* wn = tables.find("output_hc_norm.weight");
        const WeightRef* wd = tables.find("output_hc_down.weight");
        const WeightRef* wu = tables.find("output_hc_up.weight");
        if (!wn || !wd || !wu) {
            err = "lm_head: an output_hc_* weight is missing";
            return false;
        }
        if (wn->kind != WeightKind::F32 || wd->kind != WeightKind::Bf16InF32 || wu->kind != WeightKind::Bf16InF32) {
            err = "lm_head: the output_hc_* weights have the wrong engine forms";
            return false;
        }
        out.norm = (const float*) wn->data;
        out.down = (const uint16_t*) wd->data;
        out.up = (const uint16_t*) wu->data;
        return true;
    }
    // Both halves have the same four names with a different prefix.
    const LayerView v(tables, layer);
    const std::string pre = half == ResidualHalf::Mixer ? "hc_attn_" : "hc_ffn_";
    const WeightRef* wn = v.get((pre + "norm.weight").c_str());
    const WeightRef* wd = v.get((pre + "down.weight").c_str());
    const WeightRef* wu = v.get((pre + "up.weight").c_str());
    const WeightRef* wi = v.get((pre + "inject.weight").c_str());
    if (!wn || !wd || !wu || !wi) {
        err = v.name((pre + "{norm,down,up,inject}.weight").c_str()) + " is missing";
        return false;
    }
    // The GR weights are BF16 and the arena holds them re-rounded to 2 B/elem.  `gr_read` wants exactly
    // that; handing it f32 bytes would walk 2x the tensor inside the arena without faulting.
    if (wd->kind != WeightKind::Bf16InF32 || wu->kind != WeightKind::Bf16InF32 || wi->kind != WeightKind::Bf16InF32 ||
        wn->kind != WeightKind::F32) {
        err = v.name(pre.c_str()) + "has the wrong engine forms (norm must be F32, the other three bf16)";
        return false;
    }
    out.norm = (const float*) wn->data;
    out.down = NativeDense::hc_bf16_view(*wd, stream, 0, 1);
    out.up = NativeDense::hc_bf16_view(*wu, stream, 1, 1);
    out.inject = (const uint16_t*) wi->data;
    out.s_down = wd->q8_scale;
    out.s_up = wu->q8_scale;
    return true;
}

bool find_plain_weights(const WeightTable& tables, int64_t layer, ResidualHalf half, ResidualWeights& out,
                        std::string& err) {
    const LayerView v(tables, layer);
    const char* suffix = half == ResidualHalf::Mixer ? "attn_norm.weight" : "post_attention_norm.weight";
    const WeightRef* wn = half == ResidualHalf::Head ? tables.find("output_norm.weight") : v.get(suffix);
    const std::string name = half == ResidualHalf::Head ? std::string("output_norm.weight") : v.name(suffix);
    if (!wn) {
        err = name + " is missing";
        return false;
    }
    if (wn->kind != WeightKind::F32) {
        err = name + " has the wrong engine form (must be F32)";
        return false;
    }
    out.norm = (const float*) wn->data;
    return true;
}

}  // namespace

}  // namespace strata::core
