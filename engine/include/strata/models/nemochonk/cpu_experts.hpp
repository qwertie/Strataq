// include/strata/models/nemochonk/cpu_experts.hpp - the routed experts that the GPU cannot read, computed on the CPU
// (strata/models/common/cpu_lane.hpp): the GPU publishes a layer's routing, computes the experts it can read, and waits
// for the sum of the others where it needs it.
#pragma once

#include "strata/common/kernels/cpu/relu_expert.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/models/common/cpu_lane.hpp"
#include "strata/models/nemochonk/weights.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::nemochonk {

class CpuExperts {
public:
    CpuExperts() = default;
    ~CpuExperts() {
        if (box_.ready())   // or the GPU would wait forever for an answer still due, after an error
            box_.release();
        lane_.stop();
    }
    CpuExperts(const CpuExperts&) = delete;
    CpuExperts& operator=(const CpuExperts&) = delete;

    /// Starts the service for the experts of `weights`, read from `source`, for requests of up to `max_tokens` tokens
    /// of the current GPU `device`.  False (and `err`) when the CPU has no kernel for them or memory lacks.
    bool start(const Weights& weights, core::ExpertSource& source, int max_tokens, int device, std::string& err);

    /// Queues layer `layer`'s request: `x` (latent rows), the routing `ids` and `w`, and which experts the GPU
    /// computes itself (`on_gpu`, per expert of the layer: at least 0).
    void publish(int layer, const float* x, const int32_t* ids, const float* w, const int32_t* on_gpu, int n_tok,
                 void* stream);
    /// Queues the wait for the answer to the last request, and adds each token's sum to its row of `out`.
    void add_answer(float* out, int n_tok, void* stream);

    /// Gets how many experts it has computed, each (layer, expert) once a request.
    int64_t get_computed() const { return computed_.load(std::memory_order_relaxed); }

private:
    void serve(const models::LaneRequest& request, models::LaneAnswer& answer);

    int n_expert_ = 0, k_ = 0, dim_ = 0;
    std::vector<kernels::cpu::CpuReluExpert> experts_;   ///< per layer
    core::ExpertSource* source_ = nullptr;
    std::unique_ptr<kernels::cpu::ExpertPool> pool_;
    std::vector<float> rows_;
    std::atomic<int64_t> computed_{0};
    models::LaneMailbox box_;
    uint32_t seq_ = 0;
    models::CpuExpertLane lane_;   ///< (last: its thread uses the others)
};

}  // namespace strata::nemochonk
