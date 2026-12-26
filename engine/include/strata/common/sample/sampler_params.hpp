// include/strata/common/sample/sampler_params.hpp - a request's sampling as the sampler's kernels take it.
#pragma once

#include "strata/common/kernels/sampler.hpp"
#include "strata/common/serve/request.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>

namespace strata::sample {

/// Gets the sampler's parameters for a request, with a seed from the clock when it names none and counter 0.
inline kernels::SamplerParams get_sampler_params(const serve::Sampling& s) {
    kernels::SamplerParams sp;
    sp.greedy = s.temperature <= 0.0f;
    sp.temperature = s.temperature;
    sp.top_p = s.top_p;
    sp.top_k = s.top_k;
    sp.seed = s.seed ? s.seed : (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count();
    sp.min_p = std::clamp(s.min_p, 0.0f, 1.0f);
    sp.penalty_last_n = std::max(s.penalty_last_n, 0);
    sp.penalty_repeat = s.penalty_repeat;
    sp.penalty_freq = s.penalty_freq;
    sp.penalty_present = s.penalty_present;
    sp.counter = 0;
    return sp;
}

}  // namespace strata::sample
