// include/strata/models/qwen38/ngram/row_read_ahead.hpp - reads a prompt's n-gram rows from the SSD ahead of its read.
//
// Each token of a prompt needs 16 rows of a table on the SSD (ngram.hpp), at layer 1.  A thread reads them into the
// table's row cache from the moment the prompt is known, while the engine still makes room for it, and then while the
// GPU reads the chunk before.
#pragma once

#include "strata/models/qwen38/kernels/ngram.hpp"

#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::ngram {

class RowReadAhead {
public:
    /// `table` outlives this object.
    RowReadAhead(kernels::PleTable& table, const kernels::PleConsts& consts) : table_(table), consts_(consts) {}
    ~RowReadAhead() { stop(); }
    RowReadAhead(const RowReadAhead&) = delete;
    RowReadAhead& operator=(const RowReadAhead&) = delete;

    /// Starts reading the rows of ids[from, to), giving up what is left of an earlier start.  It stays within a quarter
    /// of the table's cache beyond the last `wait`, and reads nothing where that holds less than a chunk of the prompt.
    void start(const std::vector<int64_t>& ids, int64_t from, int64_t to);
    /// Waits until the rows of the tokens before `position` that `start` was asked for are in the cache.
    void wait(int64_t position);
    /// Gives up what is left.
    void stop();

private:
    void read();

    kernels::PleTable& table_;
    const kernels::PleConsts consts_;
    std::vector<int32_t> tokens_;     ///< from two before `at_` (kernels::TOKEN_NULL where there is none)
    std::mutex mutex_;
    std::condition_variable moved_;   ///< at_, wanted_ or stopped_ changed
    int64_t at_ = 0, end_ = 0;        ///< the rows of the tokens up to at_ are read; end_: where the thread ends
    int64_t wanted_ = 0;              ///< the last `wait`'s position
    int64_t most_ahead_ = 0;          ///< tokens beyond that
    bool stopped_ = false;
    std::thread thread_;
};

}  // namespace strata::ngram
