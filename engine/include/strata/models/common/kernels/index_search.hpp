// include/strata/models/common/kernels/index_search.hpp - how many cached positions each query of a call searches and
// how many it keeps, for the kernels of index_search.cuh.
#pragma once

#include <cstdint>

namespace strata::models {

/// Per-query sizes, by value - or (gen > 0, a chunk of any length) made on the device from the query's position: query
/// t at position p0 + t searches nn = (p0 + t + 1) / R rows (a row for every R tokens) and has cb = min(ccap,
/// ceil(nn / blk)) candidate blocks;
///          gen 1: n = nn, k = min(kcap, nn)         (the indexer's scores and their top-k)
///          gen 2: n = nn, k = cb                    (index_score_kernel over the candidates)
///          gen 3: n = cb * blk, k = min(kcap, nn)   (the top-k of the candidates' scores)
///          gen 4: n = ceil(nn / blk), k = kcap      (the candidate blocks' top-k)
struct QuerySizes {
    static constexpr int kMaxQueries = 16;   ///< with gen 0; no limit otherwise
    int n[kMaxQueries];
    int k[kMaxQueries];
    int gen = 0, R = 1, kcap = 0, ccap = 0, blk = 1;
    long long p0 = 0;
    const int64_t* p0_ptr = nullptr;   // non-null: read p0 from device (*p0_ptr) when gen > 0
};

}  // namespace strata::models
