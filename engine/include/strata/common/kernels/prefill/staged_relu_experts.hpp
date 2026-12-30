// include/strata/common/kernels/prefill/staged_relu_experts.hpp - a prompt's routed experts without a gate matrix
// (Mistral 5 NemoChonk's) on NVIDIA's int8 tensor cores: MXFP4 ones through moe_mxfp4_i8.hpp, others through
// llama.cpp's MMQ kernels (moe_mmq.hpp).
//
// Each expert that the tokens use is read once and multiplied with all of its tokens: in the GPU's pool, or after a
// copy from RAM into a staging buffer, which runs beside the products of earlier experts.  (native_expert_grouped reads an
// expert's weights again for every token, over PCIe when they are in RAM.)
#pragma once

#include "strata/common/kernels/iq_kernels.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::prefill {

/// Where the GPU can read an expert's weights.
struct ExpertPlace {
    const uint8_t* at = nullptr;   ///< null: nowhere
    bool in_ram = false;           ///< in page-locked host memory, over the GPU's link
};

class StagedReluExperts {
public:
    StagedReluExperts();
    ~StagedReluExperts();
    StagedReluExperts(const StagedReluExperts&) = delete;
    StagedReluExperts& operator=(const StagedReluExperts&) = delete;

    /// Tells whether this build and the GPUs have the kernels for experts of `layout`.
    static bool takes(const kernels::NativeExpertLayout& layout);

    /// Makes the buffers on the current GPU for up to `max_tokens` tokens of `k` experts each, whose layouts are
    /// `layouts` (alike in their widths), out of `n_expert` a layer; `any_in_ram`: some of them may be in RAM.
    bool init(const std::vector<kernels::NativeExpertLayout>& layouts, int max_tokens, int k, int n_expert,
              bool any_in_ram, std::string& err);
    uint64_t get_gpu_bytes() const;

    /// Queues the experts of `n_tok` tokens on `stream`.  Entry t * k + j is token t's j-th expert, ids[t * k + j] on
    /// the host; `places`: where each of the layer's `n_expert` experts is.  On the GPU: `x`, [n_tok][n_embd], the
    /// entries' `weights` and `sums`, [n_tok][n_embd], which gets the weighted sum of each token's outputs, without the
    /// experts that are nowhere.  The order in which they are added up depends on where the experts are.
    void run(const kernels::NativeExpertLayout& layout, const int32_t* ids, int n_tok, int k, const ExpertPlace* places,
             int n_expert, const float* x, const float* weights, float* sums, void* stream);

private:
    struct Buffers;
    std::unique_ptr<Buffers> b_;
};

}  // namespace strata::prefill
