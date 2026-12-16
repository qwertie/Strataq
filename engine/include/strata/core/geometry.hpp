// include/strata/core/geometry.hpp - the model's geometry: one struct for the shape a model file declares and
// the shapes the kernels are compiled for.
//
// A model file's geometry is read from its own metadata (`strata::read_geometry`, gguf_reader.hpp), and the
// engine passes that struct everywhere it needs a dimension.  The CUDA/HIP kernels fix most of these numbers at
// compile time: each Qwen-only kernel is a template on a compiled shape (`CompiledShapes` below), and its launcher
// picks the instance of the loaded model's shape with `with_kernel_shape`.  A model file whose sizes no compiled
// shape has is refused at load with the metadata key that differs (`strata::geometry_unsupported`) instead of
// mis-running.  A kernel that other engines share is a template on the sizes it fixes instead (`template <int H, int
// FF>`): its launcher takes those sizes as arguments and picks the instance with `with_compiled_sizes`, so it never
// depends on which model loaded.
//
// Dependency-free on purpose: the kernels include it.
#pragma once

#include "strata/common/artifact/model_family.hpp"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strata::core {

/// The gate that closes a GDN layer, `y = rms_norm(o) * gamma * gate(z)`: Flash-Next and Qwen4 (qwen4exp) take
/// sigmoid(z), Qwen3.6 (qwen35moe) takes silu(z) = z * sigmoid(z).  The kernels take it as a template argument
/// (`with_gdn_out_gate`), so the sigmoid instances are the kernels they were.
enum class GdnOutGate { Sigmoid, Silu };

/// Every field is a number a kernel depends on, so a change to the compiled values is a change to a kernel
/// contract and not a tuning knob.  The defaults are Qwen3.8-Flash-Next's (qwen4exp, the compiled shape
/// `FlashNext`); the GGUF key each field is read from is named beside it.
struct ModelGeometry {
    int64_t n_embd = 2560;          ///< embedding_length
    int64_t n_layers = 48;          ///< block_count (the trunk; an in-file MTP block is counted in n_mtp_layers)
    int64_t qsa_interval = 4;       ///< full_attention_interval: every 4th layer is full attention, 3, 7, ... 47
    int64_t n_vocab = 248320;       ///< the length of tokenizer.ggml.tokens
    double rms_eps = 1e-6;          ///< attention.layer_norm_rms_epsilon

    // GDN (36 layers)
    int64_t ssm_state_size = 128;        ///< ssm.state_size: the key head width, and the value head width
    int64_t ssm_k_heads = 16;            ///< ssm.group_count
    int64_t ssm_v_heads = 48;            ///< ssm.time_step_rank
    int64_t ssm_d_conv = 4;              ///< ssm.conv_kernel
    int64_t ssm_conv_channels = 10240;   ///< 2*128*16 + 128*48, derived
    int64_t ssm_value_dim = 6144;        ///< ssm.inner_size, 128 * 48

    // QSA (12 layers)
    int64_t n_head = 24;            ///< attention.head_count
    int64_t n_head_kv = 2;          ///< attention.head_count_kv
    int64_t head_dim = 256;         ///< attention.key_length (= attention.value_length)
    int64_t n_rot = 64;             ///< rope.dimension_count: the rotated slice of head_dim and of idx_key_dim
    int64_t idx_q_heads = 4;        ///< attention.indexer.head_count
    int64_t idx_key_dim = 128;      ///< attention.indexer.key_length
    int64_t idx_block = 4;          ///< the non-zero attention.compress_ratios entry: one pooled key per 4 cells
    int64_t idx_top_k = 2048;       ///< attention.indexer.top_k: cells of selection budget

    // gated residual, on every layer
    int64_t hc = 4;                 ///< hyper_connection.count
    int64_t hc_lr = 320;            ///< hyper_connection.low_rank

    // MoE, on every layer
    int64_t n_expert = 512;         ///< expert_count; pruned variants (GSQ-RCO Coder) ship fewer
    int64_t n_expert_used = 10;     ///< expert_used_count
    int64_t n_ff = 640;             ///< expert_feed_forward_length (= expert_shared_feed_forward_length)

    // appended for the model families (Qwen3.6 = qwen35moe); the defaults keep Flash-Next's values
    int64_t n_ff_shexp = 640;       ///< the shared expert's FFN width (qwen4exp: equal to n_ff, read_geometry checks)
    ModelFamily family = ModelFamily::Qwen4Exp;
    int64_t n_mtp_layers = 0;       ///< nextn_predict_layers: MTP blocks in the file after the trunk (blk.40 of 41)

    constexpr bool has_indexer() const { return idx_q_heads > 0; }              ///< false: dense attention only
    constexpr bool has_hyper_connections() const { return hc > 0; }             ///< false: plain pre-norm residual
    constexpr GdnOutGate gdn_out_gate() const {                                  ///< the GDN layer's output gate
        return family == ModelFamily::Qwen35Moe ? GdnOutGate::Silu : GdnOutGate::Sigmoid;
    }
    constexpr int64_t hc_dim() const { return hc * n_embd; }
    /// `layer % qsa_interval == qsa_interval - 1` is full attention.  Derived, not a second list.
    constexpr int64_t n_qsa_layers() const { return n_layers / qsa_interval; }
    constexpr int64_t n_gdn_layers() const { return n_layers - n_qsa_layers(); }
};

}  // namespace strata::core

#include "strata/core/geometries/flash_next.hpp"
#include "strata/core/geometries/qwen4_35b.hpp"

namespace strata::core {

/// A list of compiled shapes: types with a `static constexpr ModelGeometry g` (the sizes) and a `name`.
template <class... Shapes> struct ShapeList {};

/// The shapes the kernels are compiled for: a kernel that fixes a size has one instance per shape (a shared kernel:
/// one per distinct value of the sizes it fixes).  The first runs until `set_kernel_shape` picks another.
using CompiledShapes = ShapeList<FlashNext, Qwen4_35B>;

namespace detail {
template <class... S> constexpr std::array<ModelGeometry, sizeof...(S)> get_geometries(ShapeList<S...>) {
    return {S::g...};
}
template <class... S> constexpr std::array<const char*, sizeof...(S)> get_names(ShapeList<S...>) {
    return {S::name...};
}
template <class F, class S0, class... Rest> decltype(auto) call_with_shape(int index, F& f, ShapeList<S0, Rest...>) {
    if constexpr (sizeof...(Rest) > 0)
        if (index > 0)
            return call_with_shape(index - 1, f, ShapeList<Rest...>{});
    return f.template operator()<S0>();
}
template <auto... Fields, class F, class S0, class... Rest>
decltype(auto) call_with_sizes(const char* who, const std::array<int64_t, sizeof...(Fields)>& values, F& f,
                               ShapeList<S0, Rest...>) {
    if (values == std::array<int64_t, sizeof...(Fields)>{S0::g.*Fields...})
        return f.template operator()<S0::g.*Fields...>();
    if constexpr (sizeof...(Rest) > 0) {
        return call_with_sizes<Fields...>(who, values, f, ShapeList<Rest...>{});
    } else {
        std::string sizes;
        for (int64_t v : values)
            sizes += (sizes.empty() ? "" : ", ") + std::to_string(v);
        throw std::invalid_argument(std::string(who) + ": no kernels are compiled for the sizes " + sizes);
    }
}
/// Index in CompiledShapes of the loaded model's shape; the engine runs one model per process.
inline int kernel_shape = 0;
}  // namespace detail

/// The geometries of CompiledShapes, in its order.
inline constexpr auto kCompiledGeometries = detail::get_geometries(CompiledShapes{});
/// The names of CompiledShapes, in its order.
inline constexpr auto kCompiledShapeNames = detail::get_names(CompiledShapes{});

namespace detail {
/// The running shape's sizes, less the parts the loaded model lacks (set_kernel_shape).
inline ModelGeometry kernel_geometry = kCompiledGeometries[0];
}  // namespace detail

/// Makes the shape at `index` in CompiledShapes the one whose kernel instances run, for the loaded model `model`.
/// A model without hyper-connections or an indexer (Qwen3.6) runs on a shape that has them: get_kernel_geometry then
/// reports them absent, so host code sizes the residual and the indexer by the model.
inline void set_kernel_shape(int index, const ModelGeometry& model) {
    detail::kernel_shape = index;
    ModelGeometry g = kCompiledGeometries[index];
    g.family = model.family;
    if (!model.has_hyper_connections())
        g.hc = g.hc_lr = 0;
    if (!model.has_indexer())
        g.idx_q_heads = g.idx_key_dim = 0;   // idx_block stays: the page pool's unit is counted in it
    detail::kernel_geometry = g;
}
/// Gets the sizes of the shape whose kernel instances run, less the parts the loaded model lacks; the reference
/// stays valid for the whole program.
inline const ModelGeometry& get_kernel_geometry() { return detail::kernel_geometry; }

/// Calls the template lambda `f` with the shape type (FlashNext, ...) whose kernel instances run, and returns its
/// result.  A launcher wraps its body in it: `with_kernel_shape([&]<class Shape>() { kernel<Shape><<<...>>>(...); })`.
template <class F> decltype(auto) with_kernel_shape(F&& f) {
    return detail::call_with_shape(detail::kernel_shape, f, CompiledShapes{});
}

/// Calls the template lambda `f` with `gate` as a template argument and returns its result.  A launcher wraps its
/// body in it: `with_gdn_out_gate(gate, [&]<GdnOutGate G>() { kernel<G><<<...>>>(...); })`.
template <class F> decltype(auto) with_gdn_out_gate(GdnOutGate gate, F&& f) {
    if (gate == GdnOutGate::Silu)
        return f.template operator()<GdnOutGate::Silu>();
    return f.template operator()<GdnOutGate::Sigmoid>();
}

/// Checks whether some compiled shape has `values` in the ModelGeometry fields `Fields`, in order.
template <auto... Fields> constexpr bool has_compiled_sizes(const std::array<int64_t, sizeof...(Fields)>& values) {
    for (const ModelGeometry& g : kCompiledGeometries)
        if (std::array<int64_t, sizeof...(Fields)>{g.*Fields...} == values)
            return true;
    return false;
}

/// Calls the template lambda `f` with `values`, the run-time values of the ModelGeometry fields `Fields`, as template
/// arguments, and returns its result.  A shared launcher wraps its body in it:
/// `with_compiled_sizes<&ModelGeometry::n_expert_used>("who", {k}, [&]<int K>() { kernel<K><<<...>>>(...); })`.
/// Only the values of some compiled shape have kernel instances: other values throw std::invalid_argument naming
/// `who`, so a caller that has another way checks `has_compiled_sizes` first.
template <auto... Fields, class F>
decltype(auto) with_compiled_sizes(const char* who, const std::array<int64_t, sizeof...(Fields)>& values, F&& f) {
    return detail::call_with_sizes<Fields...>(who, values, f, CompiledShapes{});
}

/// Calls `f` on <int H, int FF>, the expert's input/output width n_embd and intermediate width n_ff.
template <class F> decltype(auto) with_expert_widths(const char* who, int64_t n_embd, int64_t n_ff, F&& f) {
    return with_compiled_sizes<&ModelGeometry::n_embd, &ModelGeometry::n_ff>(who, {n_embd, n_ff}, f);
}

/// Finds the compiled shape that can run a model: the index in CompiledShapes of the first shape for which
/// `get_mismatch(that shape's geometry)` returns "", or -1 with `why` naming, for each shape, what it returned.
template <class F> int find_compiled_shape(F&& get_mismatch, std::string& why) {
    why.clear();
    for (size_t i = 0; i < kCompiledGeometries.size(); ++i) {
        const std::string mismatch = get_mismatch(kCompiledGeometries[i]);
        if (mismatch.empty()) {
            why.clear();
            return int(i);
        }
        const std::string shape = kCompiledGeometries.size() > 1 ? kCompiledShapeNames[i] + std::string(": ") : "";
        why += (why.empty() ? "" : "; ") + shape + mismatch;
    }
    return -1;
}

/// Checks a fixed kernel dimension against every compiled shape.
constexpr bool all_shapes_have(int64_t ModelGeometry::*field, int64_t value) {
    for (const ModelGeometry& g : kCompiledGeometries)
        if (g.*field != value)
            return false;
    return true;
}

/// True for the full-attention layers.  `docs/semantics.md` gives this twice over - `full_attention_interval
/// = 4` and an explicit `attention.compress_ratios` array - and `read_geometry` checks that the two agree.
inline bool is_qsa_layer(const ModelGeometry& g, int64_t layer) {
    return layer % g.qsa_interval == g.qsa_interval - 1;
}

}  // namespace strata::core

#include "strata/core/geometry_checks.hpp"
