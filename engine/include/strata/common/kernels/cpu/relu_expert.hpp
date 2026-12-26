// include/strata/common/kernels/cpu/relu_expert.hpp - routed experts without a gate matrix (Mistral 5 NemoChonk's) on
// the CPU: out = down * h, h = relu(limit * tanh(up * x / limit))^2, as kernels::native_expert_grouped computes them
// on a GPU for a layout of native_relu_expert_layout.
#pragma once

#include "strata/common/kernels/cpu/pool.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::kernels::cpu {

/// The rows of a matrix in a GGUF format, and the format their activations take.
struct CpuMatrix {
    int type = 0, n_in = 0, n_out = 0;
    size_t row_bytes = 0, act_bytes = 0;
};

struct CpuReluExpert {
    CpuMatrix up, down;
    size_t down_off = 0;   ///< where down's rows start in an expert's weights, [up rows | down rows]
    float limit = 0.0f;
};
/// Describes experts of `n_embd` inputs and outputs and `n_ff` inner values, whose weight rows have `up_row` and
/// `down_row` bytes; false (and `err`) when no CPU kernel takes a type.
bool describe_relu_expert(int up_type, int down_type, int n_embd, int n_ff, size_t up_row, size_t down_row, float limit,
                          CpuReluExpert& e, std::string& err);

/// One expert and the tokens it computes.
struct ReluExpertJob {
    const uint8_t* weights = nullptr;
    std::vector<int> tokens;       ///< rows of the call's `x`
    std::vector<float*> out;       ///< per token: where its n_embd values go
};
/// Computes `jobs` on the threads of `pool`; token t's input is the `n_embd` floats at x + t * n_embd.
void compute_relu_experts(ExpertPool& pool, const CpuReluExpert& e, const float* x, int n_tok,
                          const std::vector<ReluExpertJob>& jobs);

}  // namespace strata::kernels::cpu
