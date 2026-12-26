// include/strata/models/glimmer/read_geometry.hpp - reads a Muse Glimmer model's shape (geometry.hpp) from its GGUF
// metadata and checks it against the sizes this engine's kernels take.
#pragma once

#include "strata/common/artifact/gguf_reader.hpp"
#include "strata/models/glimmer/geometry.hpp"

#include <cstdint>
#include <string>

namespace strata::glimmer {

/// Fills `g` from the metadata shard `f`.  Returns "" or the first problem, naming its key: every key is required, and
/// one with a value this engine has no kernels for is refused.
inline std::string read_geometry(const GgufFile& f, Geometry& g) {
    const std::string prefix = "muse-glimmer.";
    g = Geometry{};
    const MetaValue* arch = f.get("general.architecture");
    if (!arch)
        return "missing general.architecture";
    if (arch->s != "muse-glimmer")
        return "architecture is '" + arch->s + "', this engine requires 'muse-glimmer'";

    // the kernels are compiled for these sizes, which are Geometry's defaults
    const struct {
        const char* key;
        int64_t compiled;
    } sizes[] = {
        {"attention.head_count", g.n_head},
        {"attention.head_count_kv", g.n_head_kv},
        {"attention.key_length", g.head_dim},
        {"attention.value_length", g.head_dim},
    };
    std::string err;
    for (const auto& size : sizes) {
        int64_t value = 0;
        if (!read_positive_int(f, prefix + size.key, value, true, err))
            return err;
        if (value != size.compiled)
            return prefix + size.key + " = " + std::to_string(value) + ", the kernels take " +
                   std::to_string(size.compiled);
    }
    int64_t layers = 0;
    if (!read_positive_int(f, prefix + "block_count", layers, true, err) ||
        !read_positive_int(f, prefix + "embedding_length", g.n_embd, true, err) ||
        !read_positive_int(f, prefix + "feed_forward_length", g.n_ff, true, err) ||
        !read_positive_int(f, prefix + "attention.sliding_window", g.window, true, err))
        return err;
    if (g.n_embd % 256 != 0 || g.n_ff % 256 != 0)
        return prefix + "embedding_length and feed_forward_length must be multiples of 256";

    const struct {
        const char* key;
        double* out;
    } numbers[] = {{"rope.freq_base", &g.rope_base},
                   {"attention.layer_norm_rms_epsilon", &g.rms_eps},
                   {"logit_scale", &g.logit_scale},
                   {"final_logit_softcapping", &g.logit_cap}};
    for (const auto& number : numbers) {
        const MetaValue* v = f.get(prefix + number.key);
        if (!v || !v->is_num() || !(v->num() > 0))
            return prefix + number.key + " must be a positive number";
        *number.out = v->num();
    }
    if (f.get(prefix + "rope.freq_base_swa"))
        return prefix + "rope.freq_base_swa is set: this engine turns every layer's heads by one base";
    if (f.get(prefix + "rope.scaling.type"))
        return prefix + "rope.scaling.type is set, which this engine does not have";

    const MetaValue* pattern = f.get(prefix + "attention.sliding_window_pattern");
    if (!pattern || pattern->type != MetaType::ARRAY || (int64_t) pattern->items.size() != layers)
        return prefix + "attention.sliding_window_pattern must list one entry for each of the " +
               std::to_string(layers) + " blocks";
    for (const MetaValue& item : pattern->items)
        g.is_windowed.push_back(item.u != 0);
    return {};
}

}  // namespace strata::glimmer
