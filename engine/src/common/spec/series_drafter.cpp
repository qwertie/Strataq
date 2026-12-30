// src/common/spec/series_drafter.cpp - see include/strata/common/spec/series_drafter.hpp.
#include "strata/common/spec/series_drafter.hpp"

#include <algorithm>
#include <cstdlib>

namespace strata::spec {
namespace {

constexpr int kMostStride = 256;   // tokens of a block, which bounds the search
constexpr int kMostCycle = 4;      // blocks after which a field may start over
constexpr size_t kMostDigits = 9;

/// Continues the blocks of `stride` tokens that `text` ends with.
class Series {
public:
    Series(const std::vector<int32_t>& text, const NumberTokens& numbers, int stride)
        : end_(text.data() + text.size()),
          size_((int) std::min<size_t>(text.size(), (size_t) (2 * kMostCycle * kMostStride))), numbers_(numbers),
          stride_(stride) {}

    /// Tells whether the last three blocks agree in at least half of their tokens.
    bool has_layout() const {
        int changes = 0;
        for (int i = 1; i <= stride_; ++i)
            if ((end_[-i] != end_[-i - stride_] || end_[-i] != end_[-i - 2 * stride_]) && ++changes > stride_ / 2)
                return false;
        // a field that grew by a token shifts all that follows, which the text's end shows first
        return end_[-1] == end_[-1 - stride_] || end_[-2] == end_[-2 - stride_];
    }

    /// Writes up to `most` guesses to `out`, up to the first field that follows no rule; gets how many.
    int guess(int most, int32_t* out) const {
        int n = 0;
        while (n < most) {
            const int32_t* const last = end_ - stride_ + n % stride_;   // the field in the last block
            const int ahead = n / stride_ + 1;
            const int digits = guess_digits(last, ahead, most - n, out + n);
            if (digits < 0)
                break;
            if (digits > 0) {
                n += digits;
                continue;
            }
            int32_t token = guess_cycle(last, ahead);
            if (token < 0)
                token = guess_count(last, ahead);
            if (token < 0)
                break;
            out[n++] = token;
        }
        return n;
    }

private:
    /// Continues a field that starts over after 1 to kMostCycle blocks, which the text must show twice (a field that
    /// stays the same: three times).
    int32_t guess_cycle(const int32_t* last, int ahead) const {
        for (int cycle = 1; cycle <= kMostCycle; ++cycle) {
            const int blocks = std::max(3, 2 * cycle);
            if (blocks * stride_ > size_)
                break;
            int j = cycle;
            while (j < blocks && last[-j * stride_] == last[(cycle - j) * stride_])
                ++j;
            if (j == blocks)
                return last[((ahead - 1) % cycle + 1 - cycle) * stride_];
        }
        return -1;
    }

    /// Continues a number of one token that changes in equal steps.
    int32_t guess_count(const int32_t* last, int ahead) const {
        long long values[3];
        for (int block = 0; block < 3; ++block) {
            const std::string* const text = numbers_.find_text(last[-block * stride_]);
            if (!text || (text->size() > 1 && text->front() == '0'))
                return -1;
            values[block] = std::atoll(text->c_str());
        }
        const std::string next = get_next(values, ahead);
        return next.empty() ? -1 : numbers_.find_token(next);
    }

    /// Continues a number that is written with a token per digit, from the digit at `last` on; gets how many digits.
    /// Whole numbers, as a carry changes digits that stayed the same before.  0: it is no such number, -1: one that gets
    /// longer or shorter, which moves all that follows.
    int guess_digits(const int32_t* last, int ahead, int most, int32_t* out) const {
        if (!is_digit(*last))
            return 0;
        const int32_t *first = last, *end = last + 1;
        while (first - 2 * stride_ > end_ - size_ && is_digit(first[-1]))
            --first;
        while (end < end_ && is_digit(*end))
            ++end;
        const size_t width = (size_t) (end - first);
        if (width < 2 || width > kMostDigits || end == end_ || first - 2 * stride_ == end_ - size_)
            return 0;
        long long values[3];
        for (int block = 0; block < 3; ++block) {
            const int32_t* const digits = first - block * stride_;
            std::string text;
            for (size_t i = 0; i < width; ++i) {
                if (!is_digit(digits[i]))
                    return 0;
                text += *numbers_.find_text(digits[i]);
            }
            if (is_digit(digits[-1]) || is_digit(digits[width]) || text.front() == '0')
                return 0;
            values[block] = std::atoll(text.c_str());
        }
        const std::string next = get_next(values, ahead);
        if (next.size() != width)
            return next.empty() ? 0 : -1;
        const int count = std::min(most, (int) (end - last));
        for (int i = 0; i < count; ++i)
            if ((out[i] = numbers_.find_token(std::string(1, next[(size_t) (last - first + i)]))) < 0)
                return 0;
        return count;
    }

    /// Gets the number `ahead` blocks after values[0], which followed values[1] and [2]; empty when they do not change
    /// in equal steps.
    static std::string get_next(const long long (&values)[3], int ahead) {
        const long long step = values[0] - values[1], next = values[0] + step * ahead;
        return step == values[1] - values[2] && next >= 0 ? std::to_string(next) : std::string();
    }

    bool is_digit(int32_t token) const {
        const std::string* const text = numbers_.find_text(token);
        return text && text->size() == 1;
    }

    const int32_t* const end_;   ///< of the text
    const int size_;             ///< the tokens before it that are looked at
    const NumberTokens& numbers_;
    const int stride_;
};

}  // namespace

void NumberTokens::add(int32_t token, const std::string& text) {
    if (text.empty() || text.size() > kMostDigits || text.find_first_not_of("0123456789") != std::string::npos)
        return;
    texts_.emplace(token, text);
    tokens_.emplace(text, token);
}

const std::string* NumberTokens::find_text(int32_t token) const {
    const auto it = texts_.find(token);
    return it == texts_.end() ? nullptr : &it->second;
}

int32_t NumberTokens::find_token(const std::string& text) const {
    const auto it = tokens_.find(text);
    return it == tokens_.end() ? -1 : it->second;
}

int propose_series(const std::vector<int32_t>& text, const NumberTokens& numbers, int most, int32_t* out) {
    if (most <= 0)
        return 0;
    std::vector<int32_t> guesses((size_t) std::max(most, kLeastSeries));   // (a short window takes the first ones)
    for (int stride = 2; stride <= kMostStride && 3 * (size_t) stride <= text.size(); ++stride) {
        const Series series(text, numbers, stride);
        if (!series.has_layout())
            continue;
        if (const int n = series.guess((int) guesses.size(), guesses.data()); n >= kLeastSeries) {
            std::copy_n(guesses.begin(), std::min(n, most), out);
            return std::min(n, most);
        }
    }
    return 0;
}

}  // namespace strata::spec
