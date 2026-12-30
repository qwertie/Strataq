// include/strata/models/nemochonk/prompt_chunks.hpp - how a prompt's run is cut into the chunks that take the kernels
// together.
#pragma once

#include <algorithm>
#include <vector>

namespace strata::nemochonk {

/// Splits `n` tokens into chunks of at most `most`, one of which ends after each of `ends` (rising, from 1 to n): as
/// few as that allows, and between two of the ends of about the same size, as a small chunk takes the GPU longer a token.
/// Gets their sizes.
inline std::vector<int> split_into_chunks(int n, int most, std::vector<int> ends) {
    ends.push_back(n);
    std::vector<int> chunks;
    int at = 0;
    for (const int end : ends)
        for (int left = (end - at + most - 1) / most; left > 0; --left) {
            chunks.push_back((end - at + left - 1) / left);
            at += chunks.back();
        }
    return chunks;
}

}  // namespace strata::nemochonk
