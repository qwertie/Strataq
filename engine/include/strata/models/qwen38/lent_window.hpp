// include/strata/models/qwen38/lent_window.hpp - the routed experts of a verify window that another GPU's pool holds
// (PagedCard::lent) and computes, while the GPU that runs the layers computes its own and the CPU the rest.
//
// The lender runs a graph of its own beside each window.  For every layer it waits for the request that the window
// publishes for the CPU lane (LaneMailbox, in page-locked RAM), computes the entries whose experts it holds and
// answers with their weighted sum, which the window adds to its own.  So the GPUs need no way to reach each other, and
// the host does nothing during a window.
#pragma once

#include "strata/models/common/cpu_lane.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace strata::qwen38 {

/// The slots of the experts that each GPU computes in the next window (layer * n_expert + expert).
struct ExpertShares {
    std::vector<int32_t> main;                 ///< the GPU that runs the layers: its slot, kOnHelper or kNotResident
    std::vector<std::vector<int32_t>> lent;    ///< per lender: those it computes, else kNotResident
};

/// Shares the experts out by where the pools hold them, each to one GPU: the one that runs the layers when it holds the
/// expert, else the first lender that does.  `own` are the slots in the pool of the GPU that runs the layers
/// (the trunk's experts first), `lent` those in each lender's (empty: none).
ExpertShares share_experts(const std::vector<int32_t>& own, const std::vector<const std::vector<int32_t>*>& lent);

class LentWindow {
public:
    LentWindow() = default;
    ~LentWindow();
    LentWindow(const LentWindow&) = delete;
    LentWindow& operator=(const LentWindow&) = delete;

    /// Tells whether a GPU can lend this model's experts.
    static bool takes_experts();
    /// Makes the buffers and the stream on GPU `lender` for windows of up to `max_rows` rows with `k` experts each.
    bool init(int lender, int max_rows, int k, std::string& err);
    /// Answers the requests in `box` as its helper `helper` (LaneSlot::helpers), before the first launch.
    void set_mailbox(const strata::models::LaneMailbox& box, int helper) { box_ = &box, helper_ = helper; }
    /// Sets where the lender's pool has each expert (layer * n_expert + expert) from the next window on; null: nowhere.
    bool set_addresses(std::vector<const uint8_t*> at, std::string& err);
    bool holds(int64_t layer, int32_t expert) const {
        const size_t i = (size_t) (layer * n_expert_ + expert);
        return i < at_.size() && at_[i] != nullptr;
    }
    /// Queues the lender's part of a window of `rows` rows, before the window itself is launched.
    bool launch(int rows, std::string& err);
    int device() const { return device_; }

private:
    template <class T> bool add_buffer(T*& p, size_t count);
    bool capture(int rows, cudaGraphExec_t& graph, std::string& err);
    void record_layer(int64_t layer, int rows);

    int device_ = -1, max_rows_ = 0, k_ = 0, dim_ = 0, helper_ = 0;
    int64_t n_layers_ = 0, n_expert_ = 0;
    const strata::models::LaneMailbox* box_ = nullptr;
    cudaStream_t stream_ = nullptr;
    std::map<int, cudaGraphExec_t> graphs_;   ///< by the window's rows
    std::vector<const uint8_t*> at_;
    // on the lender
    std::vector<void*> buffers_;
    int32_t* place_ = nullptr;                ///< per expert: its index in address_, or -1
    unsigned long long* address_ = nullptr;
    int32_t *ids_ = nullptr, *plan_ = nullptr;
    float *weights_ = nullptr, *rows_ = nullptr;
    uint8_t *x_q8_ = nullptr, *scratch_ = nullptr;
};

}  // namespace strata::qwen38
