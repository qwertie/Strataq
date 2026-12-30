// src/models/qwen38/lent_window.cpp - see include/strata/models/qwen38/lent_window.hpp.
#include "strata/models/qwen38/lent_window.hpp"

#include "strata/base/gpu/managed_memory.hpp"
#include "strata/base/gpu/on_device.hpp"
#include "strata/base/gpu/runtime_calls.hpp"
#include "strata/common/kernels/cpu/expert_layout.hpp"
#include "strata/common/kernels/iq_kernels.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/models/common/kernels/cpu_lane_kernels.hpp"
#include "strata/models/qwen38/kernels/verify_kernels.hpp"

#include <algorithm>
#include <stdexcept>

namespace strata::qwen38 {
namespace {
/// How many experts the lender computes side by side (native_expert_grouped's grid_groups).
constexpr int64_t kExpertsAtOnce = 6;
}  // namespace

ExpertShares share_experts(const std::vector<int32_t>& own, const std::vector<const std::vector<int32_t>*>& lent) {
    ExpertShares shares{own, {}};
    for (const std::vector<int32_t>* slots : lent) {
        std::vector<int32_t>& computed = shares.lent.emplace_back(slots->size(), strata::core::kNotResident);
        for (size_t i = 0; i < slots->size(); ++i)
            if ((*slots)[i] != strata::core::kNotResident && shares.main[i] == strata::core::kNotResident) {
                computed[i] = (*slots)[i];
                shares.main[i] = strata::kernels::kOnHelper;
            }
    }
    return shares;
}

LentWindow::~LentWindow() {
    const strata::core::OnDevice on(device_);
    if (stream_)
        (void) gpu::synchronize_stream(stream_);
    for (const auto& [rows, graph] : graphs_)
        if (graph)
            (void) cudaGraphExecDestroy(graph);
    for (void* p : buffers_)
        (void) strata::core::release_device(p);
    if (stream_)
        (void) gpu::destroy_stream(stream_);
}

bool LentWindow::takes_experts() {
    const auto& layout = strata::kernels::cpu::expert_layout();
    return layout.native && layout.n_embd % 256 == 0 &&
           std::none_of(layout.fmt.begin(), layout.fmt.end(), [](const auto& f) { return f.had_gu || f.had_d; });
}

bool LentWindow::init(int lender, int max_rows, int k, std::string& err) {
    const auto& layout = strata::kernels::cpu::expert_layout();
    device_ = lender;
    max_rows_ = max_rows;
    k_ = k;
    dim_ = (int) layout.n_embd;
    n_layers_ = layout.n_layers;
    n_expert_ = layout.n_expert;
    int64_t n_ff = layout.n_ff;
    for (const auto& f : layout.fmt)
        n_ff = std::max<int64_t>(n_ff, f.n_ff);
    const strata::core::OnDevice on(lender);
    const size_t rows = (size_t) max_rows, entries = rows * (size_t) k, experts = (size_t) (n_layers_ * n_expert_);
    if (gpu::create_stream_with_flags(&stream_, cudaStreamNonBlocking) == cudaSuccess && add_buffer(place_, experts) &&
        add_buffer(address_, experts) && add_buffer(ids_, entries) && add_buffer(weights_, entries) &&
        // (resident_plan's: 4 counts, `start`, `dst`, `tok`, the addresses of both lists and the second `start`)
        add_buffer(plan_, 4 + (entries + 1) + 2 * entries + 1 + 4 * entries + (entries + 1)) &&
        add_buffer(rows_, entries * (size_t) dim_) &&
        add_buffer(x_q8_, rows * strata::models::LaneSlot::get_q8_row_bytes(dim_)) &&
        add_buffer(scratch_, strata::kernels::native_expert_scratch_bytes((int64_t) entries, n_ff)))
        return set_addresses(std::vector<const uint8_t*>(experts), err);
    err = "GPU " + std::to_string(lender) + " has no room for the buffers of the experts it lends";
    return false;
}

template <class T> bool LentWindow::add_buffer(T*& p, size_t count) {
    if (strata::core::allocate_device((void**) &p, count * sizeof(T),
                                      {"other", "Device allocations", "Lent experts"}) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    buffers_.push_back(p);
    return true;
}

bool LentWindow::set_addresses(std::vector<const uint8_t*> at, std::string& err) {
    at.resize((size_t) (n_layers_ * n_expert_));
    if (at == at_)
        return true;
    at_ = std::move(at);
    std::vector<int32_t> place(at_.size(), strata::core::kNotResident);
    for (size_t i = 0; i < at_.size(); ++i)
        if (at_[i])
            place[i] = (int32_t) i;
    const strata::core::OnDevice on(device_);
    // (the null stream's own copies; the window before this has ended)
    if (gpu::copy(place_, place.data(), place.size() * sizeof(place[0]), cudaMemcpyHostToDevice) == cudaSuccess &&
        gpu::copy(address_, at_.data(), at_.size() * sizeof(at_[0]), cudaMemcpyHostToDevice) == cudaSuccess &&
        gpu::synchronize_stream(nullptr) == cudaSuccess)
        return true;
    err = "the table of the lent experts' places could not be written";
    return false;
}

bool LentWindow::launch(int rows, std::string& err) {
    const strata::core::OnDevice on(device_);
    cudaGraphExec_t& graph = graphs_[rows];
    if (!graph && !capture(rows, graph, err))
        return false;
    const cudaError_t e = cudaGraphLaunch(graph, stream_);
    (void) gpu::query_stream(stream_);   // (WDDM: submits it)
    if (e == cudaSuccess)
        return true;
    err = std::string("the lent experts' launch: ") + cudaGetErrorString(e);
    return false;
}

bool LentWindow::capture(int rows, cudaGraphExec_t& graph, std::string& err) {
    if (cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "the lent experts' capture could not begin";
        return false;
    }
    std::string why;
    try {
        for (int64_t l = 0; l < n_layers_; ++l)
            record_layer(l, rows);
    } catch (const std::exception& e) {
        why = e.what();
    }
    cudaGraph_t captured = nullptr;
    const cudaError_t ended = cudaStreamEndCapture(stream_, &captured);
    if (why.empty() && ended == cudaSuccess && cudaGraphInstantiate(&graph, captured, 0) == cudaSuccess) {
        (void) cudaGraphDestroy(captured);
        return true;
    }
    if (captured)
        (void) cudaGraphDestroy(captured);
    graph = nullptr;
    err = "the lent experts' graph for " + std::to_string(rows) + " rows: " + (why.empty() ? "no room" : why);
    return false;
}

void LentWindow::record_layer(int64_t layer, int rows) {
    using namespace strata::kernels;
    const uint32_t seq = (uint32_t) layer + 1;
    const strata::models::LaneSlot slot = box_->device(seq);
    const auto& f = strata::kernels::cpu::expert_layout().fmt[(size_t) layer];
    const int entries = rows * k_;
    const int64_t cap = (int64_t) max_rows_ * k_;
    const size_t first = (size_t) (layer * n_expert_);
    strata::models::lane_take(slot, seq, place_ + first, (int) n_expert_, rows, k_, dim_, ids_, weights_, x_q8_,
                              stream_);
    resident_plan(ids_, entries, k_, place_ + first, (int) n_expert_, nullptr, address_, 0, plan_, cap, nullptr, 0,
                  stream_, nullptr, true);
    const int32_t *start = plan_ + 4, *entry = start + cap + 1, *token = entry + cap;
    const int64_t addresses = ((4 + (cap + 1) + 2 * cap) + 1) & ~1ll;
    native_expert_grouped(native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff),
                          (const unsigned long long*) (plan_ + addresses), start, plan_, entry, token, entries, entries,
                          x_q8_, scratch_, rows_, stream_, std::min<int64_t>(kExpertsAtOnce, entries));
    strata::models::lane_help(slot, helper_, seq, ids_, weights_, rows_, rows, k_, dim_, stream_);
}

}  // namespace strata::qwen38
