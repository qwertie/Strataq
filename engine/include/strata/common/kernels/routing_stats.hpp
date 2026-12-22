#pragma once
// The decode steps' routing, counted on the GPU for the Monitor's experts/token and PRES (the paged engine's `status`
// line), and a record of which experts they reach (the paged engine's record_experts), process-wide like
// strata/base/gpu/traffic.hpp's counts.  The totals live in host-mapped memory, so the GPU
// adds to them and the CPU reads them without a copy or a wait.  There is one per layer: a layer's passes run in
// order on one stream, so no two writers meet.

#include "strata/base/gpu/runtime.hpp"
#include <cstdint>
#include <cstring>
#include <new>

namespace strata::kernels {

/// Totals of routing: each row's trips to experts, and the distinct experts each pass of rows reached; both count
/// the shared experts too.
struct RoutingCounts {
    int64_t routings = 0, experts = 0;
};

namespace routing_detail {
/// The switches the kernels read through a pointer, so that graphs captured once see them change.
struct Switches {
    int64_t counting = 0;    ///< set_routing_counting's
    int64_t recording = 0;   ///< record_routed_experts'
};
/// per layer, then the Switches, then per layer the record's words (a bit per expert)
inline RoutingCounts* host = nullptr;
inline RoutingCounts* device = nullptr;   ///< host as the GPU addresses it
inline int layers = 0, experts = 0, shared = 0;
/// Gets the bitmap storage each layer needs.
inline int get_words() { return (experts + 31) / 32; }
/// Finds the controls stored after the per-layer totals.
inline Switches* get_switches(RoutingCounts* base) { return reinterpret_cast<Switches*>(base + layers); }
/// Finds the expert bitmaps stored after the controls.
inline uint32_t* get_record(RoutingCounts* base) { return reinterpret_cast<uint32_t*>(get_switches(base) + 1); }
}  // namespace routing_detail

/// Allocates the totals of `n_layers` layers of `n_experts` routed experts, each row also running `n_shared`; a
/// paged model calls it once, before its first decode step.
inline void init_routing_counts(int n_layers, int n_experts, int n_shared) {
    using namespace routing_detail;
    layers = n_layers;
    experts = n_experts;
    shared = n_shared;
    const size_t bytes = sizeof(RoutingCounts) * n_layers + sizeof(Switches) +
                         sizeof(uint32_t) * n_layers * get_words();
    void* view = nullptr;
    host = static_cast<RoutingCounts*>(strata::core::gpu_host_alloc_mapped(bytes, &view));
    if (!host)
        throw std::bad_alloc();
    std::memset(host, 0, bytes);
    device = static_cast<RoutingCounts*>(view);
}

/// Turns counting on during decode steps and off otherwise (DeepSeek reads short prompts through the same
/// routing).  Kernels already queued see the change when they run.
inline void set_routing_counting(bool on) {
    if (routing_detail::host)
        routing_detail::get_switches(routing_detail::host)->counting = on;
}

/// Turns the counts and the record (set_routing_counting, record_routed_experts) off while it lives, then puts both
/// switches back: for GPU work whose routing belongs to no step (strata-qwen4's undone early window).
class RoutingPause {
public:
    RoutingPause() {
        if (routing_detail::host) {
            saved_ = *routing_detail::get_switches(routing_detail::host);
            *routing_detail::get_switches(routing_detail::host) = {};
        }
    }
    ~RoutingPause() {
        if (routing_detail::host)
            *routing_detail::get_switches(routing_detail::host) = saved_;
    }
    RoutingPause(const RoutingPause&) = delete;
    RoutingPause& operator=(const RoutingPause&) = delete;

private:
    routing_detail::Switches saved_;
};

/// Starts (`on`, forgetting what an earlier record saw) or stops a record of which experts the steps and the prompt
/// reads through the same routing reach; the paged engine's record_experts.  Call it between steps.
inline void record_routed_experts(bool on) {
    using namespace routing_detail;
    if (!host)
        return;
    if (on)
        std::memset(get_record(host), 0, sizeof(uint32_t) * layers * get_words());
    get_switches(host)->recording = on;
}

/// Tells whether the record (record_routed_experts) saw expert `expert` of `layer` routed.
inline bool was_routed(int layer, int expert) {
    using namespace routing_detail;
    return host && layer >= 0 && layer < layers && expert >= 0 && expert < experts &&
           (get_record(host)[layer * get_words() + expert / 32] >> (expert % 32) & 1u);
}

/// Gets the totals so far; callable from any thread at any time (a pass may be half added).
inline RoutingCounts get_routing_counts() {
    RoutingCounts sum;
    for (int l = 0; l < routing_detail::layers; ++l) {
        sum.routings += routing_detail::host[l].routings;
        sum.experts += routing_detail::host[l].experts;
    }
    return sum;
}

/// Queues the count and the record of `layer`'s picks on `stream`, `rows` rows of `k` expert ids `stride` ids apart;
/// nothing before init_routing_counts.
void count_routing(const int32_t* ids, int rows, int k, int stride, int layer, void* stream);

}  // namespace strata::kernels
