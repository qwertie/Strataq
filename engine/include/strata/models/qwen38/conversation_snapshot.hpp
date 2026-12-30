#pragma once

#include "strata/common/state/state_layout.hpp"
#include "strata/models/qwen38/layer.hpp"
#include "strata/models/qwen38/session.hpp"

#include <string>
#include <vector>

namespace strata::core {

struct ConversationStateSizes {
    size_t gdn = 0, ple = 0, tail = 0, dead = 0, block_pos = 0;
};
/// Whole-model sizes: `gdn` covers every GDN layer, the indexer sizes are per QSA layer.
bool conversation_state_sizes(const ModelGeometry& g, ConversationStateSizes& sizes, std::string& error);
/// The same for one session's layer carve (#216): `gdn` covers its `gdn_alloc` rows; the per-QSA-layer sizes
/// apply to each owned state [qsa_ord0, qsa_ord0 + qsa_alloc).  Rejects an inconsistent carve.  The running-state
/// saves and restores below use this: a session saves and restores only the state it owns.
bool conversation_session_sizes(const ModelGeometry& g, const SessionState& session, ConversationStateSizes& sizes,
                                std::string& error);
/// Describes one conversation's state for the page pool (page_pool.hpp, docs/MEMORY_MANAGER_PLAN.md M2): a fixed
/// region with the small running state (the PLE history, then per QSA layer the indexer tail, dead row and block
/// position), a fixed region with every GDN layer's state, and per QSA layer a growing region whose block of
/// `idx_block` tokens holds their K/V cells (`kv_cell_bytes` each: kv_q8_bytes_per_cell for INT8) and their pooled
/// index key.  For the new Qwen3.8 engine; false (with `error`) for an invalid geometry.
bool describe_conversation(const ModelGeometry& g, uint64_t kv_cell_bytes, StateLayout& layout, std::string& error);
/// strata-qwen4's pausing (docs/MEMORY_MANAGER_PLAN.md, M5): copies the running state that a session carved with
/// session_set_pool_state keeps itself, beside its page-pool pages (describe_conversation's first region: the PLE
/// history, then per QSA layer the indexer's tail, dead key and block position), to `out`.  Synchronizes the device.
bool conversation_unpaged_save(const SessionState& session, const ModelGeometry& g, std::vector<uint8_t>& out,
                               std::string& error);
/// A copy of the state that reading a token changes in place, after `at` tokens.
struct RunningStateCopy {
    int64_t at = -1;
    std::vector<uint8_t> unpaged;   ///< what conversation_unpaged_save copies
    std::vector<uint8_t> gdn;       ///< the session's GDN rows
};
/// Sizes `copy` for `session`'s state, for a prompt read that fills it in as it goes past `copy.at`.
bool resize_running_copy(const SessionState& session, const ModelGeometry& g, RunningStateCopy& copy,
                         std::string& error);
/// Puts what conversation_unpaged_save copied back into `session`, whose conversation holds the tokens `ids`.
bool conversation_unpaged_restore(const std::vector<uint8_t>& saved, SessionState& session, const ModelGeometry& g,
                                  const std::vector<int32_t>& ids, std::string& error);
/// Copies everything a decode window changes in place in `session` (its GDN rows, the PLE history, and per QSA layer
/// the indexer's tail, dead key and block position) to `out`, through the private copy stream: it does not wait for
/// all device streams, so it works while a window waits at its gate. For Verifier::drop_early.
bool conversation_running_save(const SessionState& session, const ModelGeometry& g, std::vector<uint8_t>& out,
                               std::string& error);
/// Puts what conversation_running_save copied back into `session`, whose conversation holds `tokens` tokens; the
/// host's PLE hash tokens (SessionState::ple_prev) stay as they are.
bool conversation_running_restore(const std::vector<uint8_t>& saved, SessionState& session, const ModelGeometry& g,
                                  int64_t tokens, std::string& error);

} // namespace strata::core
