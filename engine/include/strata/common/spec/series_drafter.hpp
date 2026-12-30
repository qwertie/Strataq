// include/strata/common/spec/series_drafter.hpp - guesses how a text with a repeating layout goes on: a table, or the
// objects of a JSON array.  Its fields may stay the same, take turns (alpha, beta, gamma, alpha, ..) or count in equal
// steps (7, 14, 21, ..).  It needs no weights and takes microseconds; the model checks the guesses.
//
// After {"id": 7, "ok": true}, {"id": 8, "ok": false}, {"id": 9, "ok": true}, it guesses {"id": 10, "ok": false}, ..,
// where a search for an earlier repeat of the text (suffix_drafter.hpp) would find the wrong numbers.
//
// The method is Basalt-Ampere's SuffixDrafter::propose_series (MIT).
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::spec {

/// The tokens of a vocabulary that are whole numbers without a sign, such as "7" or "128".
class NumberTokens {
public:
    /// Adds `token` if its text is a number.
    void add(int32_t token, const std::string& text);
    /// Gets the text of `token`, or null when it is no number.
    const std::string* find_text(int32_t token) const;
    /// Gets the token of a number, or -1.
    int32_t find_token(const std::string& text) const;

private:
    std::unordered_map<int32_t, std::string> texts_;
    std::unordered_map<std::string, int32_t> tokens_;
};

/// How far a series must go on to be believed: a shorter one is often a coincidence.
inline constexpr int kLeastSeries = 8;

/// Writes up to `most` guesses of the tokens after `text` to `out` and gets how many; 0 unless there are kLeastSeries.
/// The last three blocks of some length (at most 256 tokens) must agree in at least half of their tokens.
int propose_series(const std::vector<int32_t>& text, const NumberTokens& numbers, int most, int32_t* out);

}  // namespace strata::spec
