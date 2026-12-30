#include "strata/base/gpu/runtime_calls.hpp"
#include "strata/models/qwen38/conversation_snapshot.hpp"
#include "conversation_checked.hpp"
#include "conversation_copy.hpp"
#include "strata/common/state/progress.hpp"
#include "strata/common/state/state_layout.hpp"

#include <algorithm>
#include <array>

namespace strata::core {
namespace {
using conversation_detail::add;
using conversation_detail::product;

/// The geometry's sizes in a snapshot's header.  Every one must be positive, except the layer count (index 1), the
/// indexer sizes of a model without an indexer and the hyper-connection sizes of a model without them.
std::array<int64_t, 18> geometry_key(const ModelGeometry& g) {
    return {g.n_embd, g.n_layers, g.qsa_interval, g.ssm_state_size, g.ssm_k_heads,
            g.ssm_v_heads, g.ssm_d_conv, g.ssm_conv_channels, g.ssm_value_dim,
            g.n_head, g.n_head_kv, g.head_dim, g.idx_q_heads, g.idx_key_dim,
            g.hc, g.hc_lr, g.n_expert, g.n_ff};
}

/// Whether geometry_key(g)[i] may be zero.
bool may_be_zero(const ModelGeometry& g, size_t i) {
    return i == 1 || ((i == 12 || i == 13) && !g.has_indexer()) ||    // idx_q_heads, idx_key_dim
           ((i == 14 || i == 15) && !g.has_hyper_connections());     // hc, hc_lr
}

bool fail(std::string& error, const char* message) {
    error = std::string("conversation snapshot: ") + message;
    return false;
}

bool sync(std::string& error) {
    const auto status = gpu::synchronize_device();
    if (status == cudaSuccess) return true;
    error = std::string("conversation snapshot synchronize: ") + cudaGetErrorString(status);
    return false;
}

/// Copies the running state from one place to another through the private copy stream (conversation_copy.hpp),
/// complete on return.
bool copy_running_state(const StateLayout& layout, const StateBuffers& from, const StateBuffers& to,
                        std::string& error) {
    cudaStream_t s = nullptr;
    if (conversation_detail::private_stream(s) != cudaSuccess || !copy_state(layout, from, to, 0, s) ||
        gpu::synchronize_stream(s) != cudaSuccess)
        return fail(error, "running-state copy failed");
    core::progress_beat();
    return true;
}

// The session's carve (#216): `qsa_states` keeps global ordinals and holds the owned ones
// [qsa_ord0, qsa_ord0 + qsa_alloc); `gdn_state` holds `gdn_alloc` rows. A whole-model session owns every layer.
size_t owned_qsa(const SessionState& ss) { return (size_t) std::max<int64_t>(ss.qsa_alloc, 0); }
const QsaState& owned(const SessionState& ss, size_t j) { return ss.qsa_states[(size_t) ss.qsa_ord0 + j]; }

/// Describes the running state a session owns as fixed regions: its GDN rows, the PLE history (none when the
/// session has none), then per owned QSA layer the indexer tail, dead row and block position.
StateLayout describe_running_state(const SessionState& ss, const ConversationStateSizes& z) {
    StateLayout layout;
    layout.add(RegionKind::fixed, z.gdn, 1, 1, "Recurrent state");
    layout.add(RegionKind::fixed, ss.ple_hist ? z.ple : 0);
    for (size_t j = 0; j < owned_qsa(ss); ++j)
        for (size_t bytes : {z.tail, z.dead, z.block_pos})
            layout.add(RegionKind::fixed, bytes);
    return layout;
}

/// Gets where a session keeps the regions describe_running_state lists.
StateBuffers get_running_state(const SessionState& ss) {
    StateBuffers b{{(uint8_t*) ss.gdn_state, (uint8_t*) ss.ple_hist}};
    for (size_t j = 0; j < owned_qsa(ss); ++j) {
        const QsaState& st = owned(ss, j);
        b.at.insert(b.at.end(), {(uint8_t*) st.idx_tail, (uint8_t*) st.idx_dead, (uint8_t*) st.idx_block_pos});
    }
    return b;
}

/// Puts running state `from` into session `ss`, whose conversation holds `tokens` tokens: its regions, and its dead
/// rows into the pooled rows the next token fills too.
bool put_running_regions(const StateBuffers& from, SessionState& ss, size_t tokens, const ModelGeometry& g,
                         const ConversationStateSizes& z, std::string& error) {
    StateLayout layout = describe_running_state(ss, z);
    StateBuffers source = from, target = get_running_state(ss);
    const size_t row = tokens / strata::kernels::qsa_real_shapes().idx_block;
    for (size_t j = 0; j < owned_qsa(ss) && tokens > 0; ++j) {
        const QsaState& state = owned(ss, j);
        uint8_t* pooled = nullptr;
        if (state.units != nullptr) {
            int64_t base = 0;
            if (!gpu_copy(&base, state.units + row, sizeof base))
                return fail(error, "pooled-key unit lookup failed");
            pooled = (uint8_t*) ((uintptr_t) state.idx_pooled + (uintptr_t) base);
        } else {
            pooled = (uint8_t*) (state.idx_pooled + row * g.idx_key_dim);
        }
        layout.add(RegionKind::fixed, z.dead);
        source.at.push_back(from.at[2 + 3 * j + 1]);   // layer j's dead row, in describe_running_state's order
        target.at.push_back(pooled);
    }
    return copy_running_state(layout, source, target, error);
}

/// Puts running state `from` into session `ss` after the tokens `ids`: put_running_regions, and the PLE's token
/// window.
bool put_running_state(const StateBuffers& from, SessionState& ss, const std::vector<int32_t>& ids,
                       const ModelGeometry& g, const ConversationStateSizes& z, std::string& error) {
    if (!put_running_regions(from, ss, ids.size(), g, z, error))
        return false;
    ss.ple_prev[0] = ids.size() >= 2 ? ids[ids.size() - 2] : -1;
    ss.ple_prev[1] = ids.empty() ? -1 : ids.back();
    return true;
}

/// Describes the running state a session carved with session_set_pool_state keeps itself: describe_running_state's
/// regions with an empty GDN region (the GDN state is in the page pool).
bool describe_unpaged_state(const SessionState& ss, const ModelGeometry& g, StateLayout& layout, std::string& error) {
    ConversationStateSizes z;
    if (!conversation_session_sizes(g, ss, z, error))
        return false;
    z.gdn = 0;
    layout = describe_running_state(ss, z);
    return true;
}
} // namespace

bool conversation_state_sizes(const ModelGeometry& g, ConversationStateSizes& z, std::string& error) {
    z = {};
    const auto key = geometry_key(g);
    for (size_t i = 0; i < key.size(); ++i)
        if (key[i] < 0 || (key[i] == 0 && !may_be_zero(g, i))) return fail(error, "invalid model geometry");
    size_t recurrence = 0, convolution = 0;
    if (!product(recurrence, {(uint64_t) g.ssm_state_size, (uint64_t) g.ssm_v_heads, (uint64_t) g.ssm_state_size}) ||
        !product(convolution, {(uint64_t) g.ssm_conv_channels, (uint64_t) (g.ssm_d_conv - 1)}) ||
        !add(recurrence, convolution) ||
        !product(z.gdn, {(uint64_t) g.n_gdn_layers(), recurrence, sizeof(float)}) ||
        !product(z.ple, {strata::kernels::NG_HIST, (uint64_t) g.hc_dim(), sizeof(float)}) ||
        !product(z.tail, {(uint64_t) (strata::kernels::qsa_real_shapes().idx_block - 1),
                          (uint64_t) g.idx_key_dim, sizeof(float)}) ||
        !product(z.dead, {(uint64_t) g.idx_key_dim, sizeof(float)}))
        return fail(error, "running-state byte count overflow");
    z.block_pos = sizeof(int32_t);
    size_t total = 0;
    if (!product(total, {(uint64_t) g.n_qsa_layers(), z.tail}) ||
        !product(total, {(uint64_t) g.n_qsa_layers(), z.dead}) ||
        !product(total, {(uint64_t) g.n_qsa_layers(), z.block_pos}))
        return fail(error, "indexer byte count overflow");
    return true;
}

bool describe_conversation(const ModelGeometry& g, uint64_t kv_cell_bytes, StateLayout& layout, std::string& error) {
    ConversationStateSizes z;
    if (!conversation_state_sizes(g, z, error))
        return false;
    const uint64_t n_qsa = (uint64_t) g.n_qsa_layers();
    layout = {};
    layout.add(RegionKind::fixed, z.ple + n_qsa * (z.tail + z.dead + z.block_pos));
    layout.add(RegionKind::fixed, z.gdn, 1, 1, "Recurrent state");
    for (uint64_t j = 0; j < n_qsa; ++j)
        layout.add(RegionKind::per_block, (uint64_t) g.idx_block * kv_cell_bytes + z.dead, 1, g.idx_block,
                   "KV cache");
    return true;
}

bool conversation_session_sizes(const ModelGeometry& g, const SessionState& ss, ConversationStateSizes& z,
                                std::string& error) {
    if (!conversation_state_sizes(g, z, error)) return false;
    const int64_t n_gdn = g.n_gdn_layers(), n_qsa = g.n_qsa_layers();
    if (ss.gdn_alloc < 0 || ss.gdn_alloc > n_gdn || ss.qsa_ord0 < 0 || ss.qsa_alloc < 0 ||
        ss.qsa_ord0 > n_qsa || ss.qsa_alloc > n_qsa - ss.qsa_ord0)
        return fail(error, "invalid session layer carve");
    // z.gdn is n_gdn whole rows; the session holds gdn_alloc of them (all of them for the default full range)
    z.gdn = n_gdn > 0 ? z.gdn / (size_t) n_gdn * (size_t) ss.gdn_alloc : 0;
    return true;
}

bool conversation_unpaged_save(const SessionState& ss, const ModelGeometry& g, std::vector<uint8_t>& out,
                               std::string& error) {
    StateLayout layout;
    if (!describe_unpaged_state(ss, g, layout, error) || !sync(error))
        return false;
    out.resize(layout.bytes_for(0));
    return copy_running_state(layout, get_running_state(ss), get_host_image(layout, 0, out.data()), error);
}

bool resize_running_copy(const SessionState& ss, const ModelGeometry& g, RunningStateCopy& copy, std::string& error) {
    ConversationStateSizes z;
    StateLayout layout;
    if (!conversation_session_sizes(g, ss, z, error) || !describe_unpaged_state(ss, g, layout, error))
        return false;
    copy.gdn.resize(z.gdn);
    copy.unpaged.resize(layout.bytes_for(0));
    return true;
}

bool conversation_unpaged_restore(const std::vector<uint8_t>& saved, SessionState& ss, const ModelGeometry& g,
                                  const std::vector<int32_t>& ids, std::string& error) {
    StateLayout layout;
    if (!describe_unpaged_state(ss, g, layout, error))
        return false;
    if (saved.size() != layout.bytes_for(0))
        return fail(error, "the saved running state has the wrong size");
    auto& from = const_cast<std::vector<uint8_t>&>(saved);   // only read: StateBuffers serves as a target too
    ConversationStateSizes z;
    if (!conversation_session_sizes(g, ss, z, error))
        return false;
    z.gdn = 0;
    return sync(error) && put_running_state(get_host_image(layout, 0, from.data()), ss, ids, g, z, error);
}

bool conversation_running_save(const SessionState& ss, const ModelGeometry& g, std::vector<uint8_t>& out,
                               std::string& error) {
    ConversationStateSizes z;
    if (!conversation_session_sizes(g, ss, z, error))
        return false;
    const StateLayout layout = describe_running_state(ss, z);
    out.resize(layout.bytes_for(0));
    return copy_running_state(layout, get_running_state(ss), get_host_image(layout, 0, out.data()), error);
}

bool conversation_running_restore(const std::vector<uint8_t>& saved, SessionState& ss, const ModelGeometry& g,
                                  int64_t tokens, std::string& error) {
    ConversationStateSizes z;
    if (!conversation_session_sizes(g, ss, z, error))
        return false;
    const StateLayout layout = describe_running_state(ss, z);
    if (saved.size() != layout.bytes_for(0))
        return fail(error, "the saved running state has the wrong size");
    auto& from = const_cast<std::vector<uint8_t>&>(saved);   // only read: StateBuffers serves as a target too
    return put_running_regions(get_host_image(layout, 0, from.data()), ss, (size_t) tokens, g, z, error);
}
} // namespace strata::core
