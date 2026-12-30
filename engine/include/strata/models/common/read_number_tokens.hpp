// include/strata/models/common/read_number_tokens.hpp - the numbers among a model file's tokens, for the lookups that
// continue series (strata/common/spec/series_drafter.hpp).
#pragma once

#include "strata/common/artifact/gguf_reader.hpp"
#include "strata/common/spec/series_drafter.hpp"

#include <exception>
#include <string>

namespace strata::models {

/// Gets them from the GGUF file at `path`; none when it has no list of tokens (a series then may not count).
inline spec::NumberTokens read_number_tokens(const std::string& path) {
    spec::NumberTokens numbers;
    try {
        GgufFile(path).visit_texts("tokenizer.ggml.tokens", [&](uint64_t token, const std::string& text) {
            numbers.add((int32_t) token, text);
        });
    } catch (const std::exception&) {   // (whoever needs the file for more reports it)
    }
    return numbers;
}

}  // namespace strata::models
