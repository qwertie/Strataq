// include/strata/models/nemochonk/kernels/request.hpp - the way of routed experts' inputs from one GPU to another.
#pragma once

#include <cstdint>

namespace strata::nemochonk {

/// What another GPU needs to compute experts: tokens' inputs, and per entry the weight and the expert.  Each GPU can
/// reach one in its own memory and one in page-locked host memory.
struct ExpertRequest {
    float *x = nullptr, *weights = nullptr;
    int32_t* ids = nullptr;
};

/// Copies `n_x` input values and `n_entries` entries in one launch.
void copy_request(const ExpertRequest& from, const ExpertRequest& to, int n_x, int n_entries, void* stream);

}  // namespace strata::nemochonk
