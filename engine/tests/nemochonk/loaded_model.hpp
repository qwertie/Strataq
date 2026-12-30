// tests/nemochonk/loaded_model.hpp - a NemoChonk Model with its experts in GPU memory and a conversation's state,
// without the paged engine's pools, for the tools that compare what it computes.
#pragma once

#include "../gpu_test.hpp"
#include "strata/common/experts/expert_files.hpp"
#include "strata/models/nemochonk/model.hpp"

#include <functional>
#include <numeric>
#include <string>
#include <vector>

namespace nemochonk_test {

using namespace strata::nemochonk;
using strata::prefill::ExpertPlace;

/// Copies the experts of layers [lb, le) of `weights`' files to the current GPU, into `memory`, and gets their
/// places, per layer * n_expert + expert; `keep(layer, experts)` gets the bytes of each layer's.  Empty (and `err`)
/// when it cannot.
inline std::vector<ExpertPlace> load_experts(const Weights& weights, int64_t lb, int64_t le,
                                             gpu_test::Uploads& memory,
                                             const std::function<void(size_t, std::vector<uint8_t>&&)>& keep,
                                             std::string& err) {
    const std::vector<strata::core::ExpertFileLayout>& layouts = weights.get_expert_files();
    const size_t n_expert = (size_t) weights.geometry().n_expert;
    strata::core::ExpertFiles files;
    if (!files.open(weights.get_file_paths(), layouts, err))
        return {};
    std::vector<ExpertPlace> places(layouts.size() * n_expert);
    for (size_t l = (size_t) lb; l < (size_t) le; ++l) {
        if (layouts[l].n_exp == 0)
            continue;
        const size_t blob = (size_t) layouts[l].blob;
        std::vector<uint8_t> experts(n_expert * blob);
        std::vector<int32_t> layer(n_expert, (int32_t) l), expert(n_expert);
        std::iota(expert.begin(), expert.end(), 0);
        std::vector<uint8_t*> to;
        for (size_t e = 0; e < n_expert; ++e)
            to.push_back(&experts[e * blob]);
        if (!files.copy_blobs(layer.data(), expert.data(), to.data(), n_expert)) {
            err = "the experts of layer " + std::to_string(l) + " could not be read";
            return {};
        }
        const uint8_t* const on_gpu = memory.add(experts);
        for (size_t e = 0; e < n_expert; ++e)
            places[l * n_expert + e].at = on_gpu + e * blob;
        keep(l, std::move(experts));
    }
    return places;
}

/// Makes the empty state of layers [lb, le) for a conversation of up to `cells` tokens, in `memory` on the current GPU.
inline ConversationState make_state(const Geometry& g, int64_t lb, int64_t le, size_t cells,
                                    gpu_test::Uploads& memory) {
    ConversationState s;
    s.gdp.resize(g.layers.size());
    s.mqa.resize(g.layers.size());
    for (size_t l = (size_t) lb; l < (size_t) le; ++l)
        if (g.layers[l].mixer == Mixer::Gdp) {
            s.gdp[l].state = memory.add(std::vector<float>((size_t) g.gdp_state_floats()));
            s.gdp[l].history = memory.add(std::vector<float>((size_t) (g.gdp_conv_channels() * (g.gdp_taps - 1))));
        } else {
            s.mqa[l].kv.base = memory.add(std::vector<uint8_t>(cells * MqaCache::kKvBytes));
            s.mqa[l].kv.bytes = MqaCache::kKvBytes;
            s.mqa[l].index.base = memory.add(std::vector<uint8_t>(cells * MqaCache::kIndexBytes));
            s.mqa[l].index.bytes = MqaCache::kIndexBytes;
        }
    return s;
}

}  // namespace nemochonk_test
