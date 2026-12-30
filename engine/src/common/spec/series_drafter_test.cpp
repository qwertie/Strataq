// src/common/spec/series_drafter_test.cpp - propose_series: does it continue texts with a repeating layout, and stay out
// of others?
#include "strata/common/spec/series_drafter.hpp"

#include <algorithm>
#include <cstdio>

using namespace strata::spec;

namespace {

int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-90s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

/// A vocabulary of single characters, and also of the numbers up to 999 when `whole_numbers`.
class Tokenizer {
public:
    explicit Tokenizer(bool whole_numbers) : whole_numbers_(whole_numbers) {
        for (int i = 0; i < (whole_numbers ? 1000 : 10); ++i)
            numbers.add(1000 + i, std::to_string(i));
        numbers.add(5, "x7");   // (no number)
    }
    std::vector<int32_t> read(const std::string& text) const {
        std::vector<int32_t> tokens;
        for (size_t i = 0, end = 0; i < text.size(); i = end) {
            end = i + 1;
            while (whole_numbers_ && is_digit(text[i]) && end < text.size() && is_digit(text[end]))
                ++end;
            tokens.push_back(is_digit(text[i]) ? 1000 + std::stoi(text.substr(i, end - i)) : text[i]);
        }
        return tokens;
    }
    NumberTokens numbers;

private:
    static bool is_digit(char c) { return c >= '0' && c <= '9'; }
    const bool whole_numbers_;
};

std::string get_object(int id) {
    static const char* const names[]{"alpha", "bravo", "gamma", "delta"};
    return "{\"id\": " + std::to_string(id) + ", \"name\": \"" + names[id % 4] + "\", \"value\": " +
           std::to_string(7 * id) + ", \"even\": " + (id % 2 ? "0" : "1") + "}, ";
}

/// Writes 200 objects, taking the guesses that hold, 15 at a time; gets the share of tokens that were guessed, and in
/// `wrong` the windows with a guess that did not hold.
double write_objects(const Tokenizer& tokenizer, int& windows, int& wrong) {
    std::string text;
    for (int id = 1; id <= 200; ++id)
        text += get_object(id);
    const std::vector<int32_t> all = tokenizer.read(text);
    std::vector<int32_t> written;
    size_t guessed = 0;
    while (written.size() < all.size()) {
        int32_t out[15];
        const int n = propose_series(written, tokenizer.numbers, 15, out);
        int kept = 0;
        while (kept < n && written.size() + (size_t) kept < all.size() && out[kept] == all[written.size() + (size_t) kept])
            ++kept;
        guessed += (size_t) kept;
        windows += n > 0;
        wrong += kept < n && written.size() + (size_t) kept < all.size();
        const size_t end = std::min(written.size() + (size_t) kept + 1, all.size());
        written.assign(all.begin(), all.begin() + (std::ptrdiff_t) end);
    }
    return (double) guessed / (double) all.size();
}

}  // namespace

int main() {
    std::printf("series_drafter_test\n");
    for (const bool whole_numbers : {false, true}) {
        const Tokenizer tokenizer(whole_numbers);
        int windows = 0, wrong = 0;
        const double share = write_objects(tokenizer, windows, wrong);
        std::printf("  numbers as %s: %.0f%% of the tokens guessed, %d of %d windows with a wrong guess\n",
                    whole_numbers ? "one token" : "digits", 100 * share, wrong, windows);
        check(share > 0.8 && wrong * 5 < windows, "a JSON array with counting and cycling fields is mostly guessed");
    }
    const Tokenizer digits(false);
    int32_t out[40];
    const std::vector<int32_t> table = digits.read("a 97;b 5|a 98;b 5|a 99;b 5|");
    check(propose_series(table, digits.numbers, 15, out) == 0, "a number that gets longer is not guessed");
    const std::vector<int32_t> prose = digits.read("The quick brown fox jumps over the lazy dog and runs into the woods.");
    check(propose_series(prose, digits.numbers, 15, out) == 0, "no guesses in prose");
    check(propose_series(digits.read("abcabcabc"), digits.numbers, 3, out) == 3 && out[2] == 'c' &&
              propose_series(digits.read("abcabcabc"), digits.numbers, 0, out) == 0, "a small window takes the first");
    const std::vector<int32_t> list = digits.read("[item 97 is new] [item 98 is new] [item 99 is new] ");
    check(propose_series(list, digits.numbers, 15, out) == 0, "guesses end before a number that gets longer");
    const std::vector<int32_t> early = digits.read("[the next item: 97] [the next item: 98] [the next item: 99] ");
    check(propose_series(early, digits.numbers, 40, out) == 16, "and those before it are made");
    const std::vector<int32_t> repeat = digits.read("abcabcabc");
    check(propose_series(repeat, digits.numbers, 40, out) == 40 && out[0] == 'a' && out[39] == 'a',
          "a plain repeat goes on as far as asked");
    check(propose_series({}, digits.numbers, 15, out) == 0 && propose_series({1, 1}, digits.numbers, 15, out) == 0,
          "short texts");
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
