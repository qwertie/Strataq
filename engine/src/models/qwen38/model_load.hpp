// src/models/qwen38/model_load.hpp - what Model::load's phases hand each other, and the loader's helpers that model.cpp
// and model_split.cpp share.
#pragma once

#include "strata/common/kernels/expert_nibble.hpp"
#include "strata/models/qwen38/model.hpp"

#include <cstdint>
#include <numeric>
#include <set>
#include <string>
#include <vector>

namespace strata::qwen38 {
namespace nib = strata::core::nibble;

/// What one of Model::load's phases finds and a later one uses; it lives while load() runs.
struct Model::LoadState {
    /// The devices of the helper GPUs' expert caches (--expert-cache-remote): CUDA1..3 on one GPU; with a layer split,
    /// the visible GPUs no stage runs on, in order
    int remote_dev[3] = {1, 2, 3};
    /// The model file's rope keys (llama.cpp's names under the arch prefix), when it carries any - the artifact today
    /// ships none, so this is a no-op defaults channel for future fine-tunes.
    std::string gguf_rope_type;
    double gguf_rope_base = 0, gguf_rope_factor = 0, gguf_rope_orig_ctx = 0;
    strata::kernels::PleConsts ple_consts_run;   ///< the model file's PLE hash constants when it has them
    /// STRATA_MMQ_DIRECT: the room each sized expert slot keeps after its blob (0 unless it is on: the slot costs and
    /// the arena are then today's, byte for byte)
    int64_t slot_guard = 0;
    /// STRATA_EARLY_REMOTE_CONTEXTS=1: create EVERY secondary context early, like CUDA1's.  Under WSL2 the driver's
    /// pinned/mapped host budget (dxg gpadl, ~1 GiB) is spent by CUDA0's weights and MTP before the later loop runs,
    /// and a new context then fails with cudaErrorMemoryAllocation (CUDA2: "cudaSetDevice(2) failed: out of memory").
    bool early_remote = false;
    std::set<std::string> skip;   ///< the canonical tensors CUDA0's weight arena leaves out
    /// `--layer-split auto`: the cards' layer weights load after the split search (load_late_weights)
    bool late_weights = false;
    /// The canonical tensors a later stage's model-wide arena leaves out: every layer's and `card_skip`
    std::set<std::string> wide_skip;
    /// `--layer-split auto`: the device memory each layer's weights take on CUDA0 and on a later card
    std::vector<uint64_t> cuda0_layer_bytes, stage_layer_bytes;
    uint64_t stage_wide_bytes = 0;   ///< ... and a later card's model-wide tensors

    /// Gets the device memory card `i` (0: CUDA0) takes for its weights when it runs layers [lb, le), beyond what it
    /// holds.
    uint64_t carve_bytes(int i, int64_t lb, int64_t le) const {
        const std::vector<uint64_t>& per_layer = i == 0 ? cuda0_layer_bytes : stage_layer_bytes;
        return std::accumulate(per_layer.begin() + lb, per_layer.begin() + le,
                               i == 0 ? (uint64_t) 0 : stage_wide_bytes);
    }
};

/// Gets the host-to-device bandwidth of the current GPU's link in GB/s, or < 0 when the probe cannot run; `samples`
/// (when given) gets each burst's reading.
double probe_pcie_h2d_gbps(std::string* samples = nullptr);
/// Gets the PCIe share of the missed experts for a link measured at `gbps` GB/s, from `base`, the share of an x16 link.
double pcie_frac_for_gbps(double gbps, double base);
/// Gets the largest slot an expert cache can hold for this pack.
uint64_t nibble_max_slot_bytes();
/// Prints the cards' free and total memory and the other programs that hold some, after a failure to start for lack of
/// GPU memory.
void print_startup_gpu_report(const std::vector<int>& devices);
}  // namespace strata::qwen38
