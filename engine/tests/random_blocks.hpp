// tests/random_blocks.hpp - random weights in the GGUF block formats for the kernels' tests, by ggml type number.
//
// Random bytes are valid codes in every format here (every grid index is in range); only the block scales are set, to
// finite values small enough that the products of a test's inputs stay finite in a q8_1 block's fp16 scale.
#pragma once

#include "strata/common/kernels/iq_kernels.hpp"

#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace random_blocks {

inline std::string get_name(int type) {
    switch (type) {
        case 6: return "Q5_0";
        case 7: return "Q5_1";
        case 8: return "Q8_0";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        case 29: return "IQ1_M";
        case 39: return "MXFP4";
        case 42: return "Q2_0";
        default: return "type " + std::to_string(type);
    }
}

/// Gets how many values one block of `type` holds.
inline int get_block_values(int type) {
    switch (type) {
        case 2: case 3: case 6: case 7: case 8: case 20: case 39: return 32;
        case 42: return 64;
        default: return 256;
    }
}

/// Makes `rows` rows of `n` values.
inline std::vector<uint8_t> make_rows(int type, int64_t rows, int64_t n, std::mt19937& rng) {
    using strata::kernels::iq_row_bytes;
    const size_t block = iq_row_bytes(type, get_block_values(type));
    std::vector<uint8_t> w((size_t) rows * iq_row_bytes(type, n));
    std::uniform_int_distribution<int> byte(0, 255), exponent(2, 8), mantissa(0, 1023), sign(0, 1);
    const auto make_half = [&](int e) {
        return (uint16_t) ((sign(rng) ? 0x8000 : 0) | (e << 10) | mantissa(rng));
    };
    for (uint8_t& b : w)
        b = (uint8_t) byte(rng);
    const bool has_sub_scales = type == 12 || type == 13 || type == 14;   // they multiply the scale by up to 63 or 127
    for (size_t at = 0; at < w.size(); at += block) {
        if (type == 29) {
            // the fp16 scale is the top nibbles of the four scale words (bytes 48..55), the sign and the exponent's top
            // bits in the last: 0x1 / 0x2 there (0x9 / 0xA negative) keeps it in 2^-11 .. 2^-3
            const uint8_t nibble = (uint8_t) ((sign(rng) ? 0x8 : 0x0) | (1 + (byte(rng) & 1)));
            w[at + 55] = (uint8_t) ((w[at + 55] & 0x0F) | (nibble << 4));
        } else if (type == 39) {
            w[at] = (uint8_t) (112 + exponent(rng));   // the power of two, biased by 127: 2^-13 .. 2^-7
        } else {
            // an fp16 scale (2^-13 .. 2^-6, or 2^-14 .. 2^-11 with sub-scales), which Q6_K has at the block's end
            const uint16_t scale = make_half(has_sub_scales ? 1 + exponent(rng) % 4 : exponent(rng));
            std::memcpy(&w[at + (type == 14 ? block - 2 : 0)], &scale, 2);
            if (type == 12 || type == 13 || type == 7) {   // Q4_K, Q5_K: dmin; Q5_1: m
                const uint16_t offset = make_half(type == 7 ? exponent(rng) : 1 + exponent(rng) % 4);
                std::memcpy(&w[at + 2], &offset, 2);
            }
        }
    }
    return w;
}

}  // namespace random_blocks
