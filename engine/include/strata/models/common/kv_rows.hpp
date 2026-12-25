// include/strata/models/common/kv_rows.hpp - where the rows of a conversation's caches lie: kernels and host code find
// a row's address with it.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_KV_ROWS_HD __host__ __device__
#else
#define STRATA_KV_ROWS_HD
#endif

namespace strata::models {

/// Where one cache's rows lie on a device: back to back from `base` (a cache that holds the whole context), or in the
/// page pool's blocks of `per_block` rows each, anywhere (a conversation's per_block regions,
/// docs/MEMORY_MANAGER_PLAN.md step D2).  A row never crosses a block.  Kernels take it by value.
struct KvRows {
    uint8_t* base = nullptr;                 ///< row 0 when `blocks` is null
    uint8_t* const* blocks = nullptr;        ///< device memory: each block's first row; null: the rows are at `base`
    uint8_t* const* host_blocks = nullptr;   ///< `blocks` copied to host memory, for the addresses host code computes
    uint32_t per_block = 1;                  ///< rows in each of the `blocks`
    uint32_t bytes = 0;                      ///< size of one row

    /// Tells whether the device keeps these rows.
    STRATA_KV_ROWS_HD explicit operator bool() const { return base != nullptr || blocks != nullptr; }

    /// Gets row r's device address.  A kernel reads the block's address from `blocks`, host code from `host_blocks`.
    STRATA_KV_ROWS_HD uint8_t* row(int64_t r) const {
        if (blocks == nullptr)
            return base + (size_t) r * bytes;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        uint8_t* const* table = blocks;
#else
        uint8_t* const* table = host_blocks;
#endif
        return table[(uint32_t) r / per_block] + (size_t) ((uint32_t) r % per_block) * bytes;
    }

    /// Calls f(offset, n_bytes, at) for each part of rows [r0, r0 + n) that lies in one block (all of them in one
    /// call when the rows are at `base`), `at` its device address and `offset` the bytes of the rows before it, until
    /// f returns false.  Returns whether every call returned true.
    template <class F>
    bool for_each_run(int64_t r0, int64_t n, F&& f) const {
        for (int64_t done = 0; done < n;) {
            const int64_t k = blocks == nullptr ? n - done
                                                : std::min<int64_t>(n - done, per_block - (r0 + done) % per_block);
            if (!f((size_t) done * bytes, (size_t) k * bytes, row(r0 + done)))
                return false;
            done += k;
        }
        return true;
    }
};

}  // namespace strata::models
