// include/strata/models/nemochonk/lent_experts.hpp - the routed experts of one GPU's layers that another GPU's pool
// holds (PagedCard::lent) and computes, while the layers' own GPU runs the mixer, the shared expert and its own
// experts.
//
// Only the tokens' latent inputs, their routing and the sums go over the GPUs' links: 3 KB a token each way, where an
// expert has 3.3 MB.  Both GPUs reach them in the same page-locked memory, and wait for each other without the host.
#pragma once

#include "strata/common/kernels/expert_groups.hpp"
#include "strata/common/kernels/prefill/staged_relu_experts.hpp"
#include "strata/models/nemochonk/geometry.hpp"
#include "strata/models/nemochonk/kernels/request.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::nemochonk {

/// How many of a step's experts a GPU computes side by side (native_expert_grouped's grid_groups).  With places for all
/// that a step can need, most stayed empty and cost time: an RTX 3080 takes 52 us instead of 64 for a layer's first
/// matrices and an RTX 3060 59 instead of 84; 4 to 8 are equally fast.
constexpr int64_t kExpertsAtOnce = 6;

class LentExperts {
public:
    LentExperts() = default;
    ~LentExperts();
    LentExperts(const LentExperts&) = delete;
    LentExperts& operator=(const LentExperts&) = delete;

    /// Tells whether a GPU can lend experts of these `layouts` (per layer; empty where a layer has none).
    static bool takes(const std::vector<kernels::NativeExpertLayout>& layouts);
    /// Makes the buffers on GPU `lender` for up to `max_tokens` tokens a request and `step_tokens` in a step, with
    /// experts of `layouts`, for layers of the current GPU.
    bool init(const Geometry& g, const std::vector<kernels::NativeExpertLayout>& layouts, int lender, int max_tokens,
              int step_tokens, std::string& err);
    /// Sets where the lender's pool has each expert (layer * n_expert + expert) from now on; null: nowhere.  No request
    /// may be under way.
    bool set_addresses(std::vector<const uint8_t*> at, std::string& err);
    bool lends(size_t layer) const { return layer < lends_.size() && lends_[layer]; }

    /// Queues the way of a request to the lender on `stream` of the layer's GPU: `n` tokens' inputs ([n][latent_dim]),
    /// experts and weights ([n][n_expert_used]).  They are the request's from token `first` on, which has the tokens of
    /// the calls before it too.
    void send(const ExpertRequest& request, int first, int n, void* stream);
    /// Queues the lent experts of `layer` for the request's `n` tokens on the lender.  `host_ids`: a prompt's experts
    /// on the host; null for a step.
    void compute(size_t layer, int n, const int32_t* host_ids);
    /// Queues the wait for the answer on `stream`, and adds the weighted sums of the `n` tokens from `first` on to the
    /// rows of `out`.
    void add_answer(float* out, int first, int n, void* stream);

private:
    template <class T> bool add_buffer(T*& p, size_t count);

    int device_ = -1, k_ = 0, dim_ = 0, n_expert_ = 0;
    std::vector<kernels::NativeExpertLayout> layouts_;
    std::vector<const uint8_t*> at_;
    void* host_at_ = nullptr;              ///< page-locked: what set_addresses copies to addresses_
    std::vector<bool> lends_;              ///< per layer: at_ has one of its experts
    void* stream_ = nullptr;               ///< the lender's
    void *asked_ = nullptr, *answered_ = nullptr;   ///< events: the request and the answer are complete
    void* host_ = nullptr;                 ///< page-locked: the request, then the answer
    ExpertRequest sent_;                   ///< host_'s, as the GPUs address it
    float* sums_ = nullptr;
    // on the lender
    std::vector<void*> buffers_;
    ExpertRequest got_;
    unsigned long long* addresses_ = nullptr;
    kernels::ExpertGroups groups_;
    uint8_t *x_q8_ = nullptr, *scratch_ = nullptr;
    float* out_ = nullptr;           ///< a step's outputs, a row an entry
    float* prompt_sums_ = nullptr;   ///< a prompt's answer, on its way to sums_
    prefill::StagedReluExperts staged_;
};

}  // namespace strata::nemochonk
