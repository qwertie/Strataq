// include/strata/models/qwen38/kernels/qsa_cells.hpp - which cells a query's attention reads.
//
// With an indexer (Flash-Next, Qwen4) a query reads the cells its selection lists: `ids[0 .. width)`, `width` being
// `step[kStepWidth]`.  With dense attention (no indexer, Qwen3.6) it reads every cell up to its own: cells
// `0 .. width)`, where the width is the query's `n_kv`, and there is no list (`ids` is null).
//
// The attention kernels take the choice as a template parameter (ALL_CELLS), so neither form has a run-time branch
// in its loops and the list form compiles to what it always did; the launchers pick the instance once, by whether
// `ids` is null (`with_kernel_shape_and_cells`).
#pragma once

#include "strata/core/geometry.hpp"

#include <cstdint>

namespace strata::kernels {

/// `core::with_kernel_shape` that also passes ALL_CELLS = (ids == nullptr): calls
/// `f.template operator()<Shape, ALL_CELLS>()` and returns its result.
template <class F> decltype(auto) with_kernel_shape_and_cells(const int32_t* ids, F&& f) {
    return core::with_kernel_shape([&]<class Shape>() -> decltype(auto) {
        if (ids == nullptr) return f.template operator()<Shape, true>();
        return f.template operator()<Shape, false>();
    });
}

/// Row `row` of a `[rows][cap]` selection, or null (all cells) when there is no selection.
inline const int32_t* get_selection_row(const int32_t* ids, int64_t row, int64_t cap) {
    return ids != nullptr ? ids + row * cap : nullptr;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
/// Entry `i` of a query's selection: `ids[i]`, or `i` itself with ALL_CELLS (then `ids` is not read).
template <bool ALL_CELLS> __device__ __forceinline__ int cell_id(const int32_t* __restrict__ ids, int i) {
    if constexpr (ALL_CELLS) return i;
    else return ids[i];
}
/// The same through the read-only cache (`__ldg`), for the kernels that read their list that way.
template <bool ALL_CELLS> __device__ __forceinline__ int cell_id_ldg(const int32_t* __restrict__ ids, int i) {
    if constexpr (ALL_CELLS) return i;
    else return __ldg(ids + i);
}
#endif

}  // namespace strata::kernels
