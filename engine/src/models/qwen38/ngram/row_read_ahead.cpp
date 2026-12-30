// src/models/qwen38/ngram/row_read_ahead.cpp - see include/strata/models/qwen38/ngram/row_read_ahead.hpp.
#include "strata/models/qwen38/ngram/row_read_ahead.hpp"

#include "strata/base/platform/aux_cpus.hpp"

#include <algorithm>

namespace strata::ngram {
namespace {
constexpr int64_t kLargestChunk = 8192;   // tokens the prompt path asks for at once, by default on most cards
constexpr int64_t kSlice = 256;           // tokens a request: a decode step's rows wait behind one, and so does `stop`
}  // namespace

void RowReadAhead::start(const std::vector<int64_t>& ids, int64_t from, int64_t to) {
    stop();
    to = std::min<int64_t>(to, (int64_t) ids.size());
    most_ahead_ = (int64_t) (table_.get_cached_rows() / kernels::PLE_N_HEADS / 4);
    if (from >= to || most_ahead_ < std::min(to - from, kLargestChunk))
        return;
    tokens_.assign((size_t) (to - from + 2), kernels::TOKEN_NULL);
    for (int64_t t = std::max<int64_t>(from - 2, 0); t < to; ++t)
        tokens_[(size_t) (t - from + 2)] = (int32_t) ids[(size_t) t];
    at_ = wanted_ = from;
    end_ = to;
    stopped_ = false;
    thread_ = std::thread([this] {
        strata::aux_cpus::pin_current_thread();
        read();
    });
}

void RowReadAhead::wait(int64_t position) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (!thread_.joinable())
        return;
    wanted_ = std::max(wanted_, position);
    moved_.notify_all();
    moved_.wait(lock, [&] { return stopped_ || at_ >= std::min(position, end_); });
}

void RowReadAhead::stop() {
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        stopped_ = true;
    }
    moved_.notify_all();
    if (thread_.joinable())
        thread_.join();
}

void RowReadAhead::read() {
    const int64_t first = at_;
    std::vector<uint32_t> rows((size_t) kSlice * kernels::PLE_N_HEADS);
    std::vector<int32_t> previous((size_t) kSlice * 2);
    for (int64_t t = first; t < end_;) {
        const int64_t n = std::min(kSlice, end_ - t);
        {
            std::unique_lock<std::mutex> lock(mutex_);
            moved_.wait(lock, [&] { return stopped_ || t + n <= wanted_ + most_ahead_; });
            if (stopped_)
                return;
        }
        const int32_t* tokens = tokens_.data() + (t - first);   // the two before token t, then the slice
        for (int64_t i = 0; i < n; ++i) {
            previous[(size_t) (2 * i)] = tokens[i];
            previous[(size_t) (2 * i + 1)] = tokens[i + 1];
        }
        kernels::ngram_rows(tokens + 2, previous.data(), (int) n, consts_, rows.data());
        const bool ok = table_.warm_rows(rows.data(), (size_t) n);
        t += n;
        const std::lock_guard<std::mutex> lock(mutex_);
        at_ = t;
        stopped_ = stopped_ || !ok;   // (the prompt path's own read of the rows reports the error)
        moved_.notify_all();
        if (stopped_)
            return;
    }
}

}  // namespace strata::ngram
