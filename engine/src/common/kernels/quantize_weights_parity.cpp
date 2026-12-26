// src/common/kernels/quantize_weights_parity.cpp - quantize_weights_q8_0 against ggml's quantize_row_q8_0_ref, byte for
// byte, on random BF16 weights with ties, zeros and small values: no model, needs a GPU.
#include "../../../tests/gpu_test.hpp"
#include "strata/common/kernels/bf16_bits.hpp"
#include "strata/common/kernels/quantize_weights.hpp"

#include "ggml.h"

#include <cstdint>

using namespace gpu_test;

int main() {
    const size_t n_blocks = 100003, n = n_blocks * 32, row = 34;
    std::mt19937 rng(11);
    std::normal_distribution<float> normal(0.0f, 0.02f);
    std::vector<uint16_t> weights;
    std::vector<float> values;
    for (size_t i = 0; i < n; ++i) {
        float v = normal(rng);
        switch (i / 32 % 4) {
            case 1: v = i % 32 == 0 ? 127.0f / 64 : (float) ((int) (rng() % 255) - 127) / 128; break;   // ties
            case 2: v = 0.0f; break;
            case 3: v *= std::ldexp(1.0f, -(int) (rng() % 30)); break;
            default: break;
        }
        weights.push_back(strata::kernels::bf16_from_f32(v));
        values.push_back(strata::kernels::f32_from_bf16(weights.back()));
    }
    std::vector<uint8_t> want(n_blocks * row);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, values.data(), want.data(), 0, (int64_t) n_blocks, 32, nullptr);
    Uploads gpu;
    uint8_t* const out = gpu.add(std::vector<uint8_t>(want.size()));
    strata::kernels::quantize_weights_q8_0(gpu.add(weights), out, (int64_t) n_blocks, nullptr);
    check(same_bits(download(out, want.size()), want), "quantize_weights_q8_0 gives ggml's bytes");
    return report("quantize_weights_parity");
}
