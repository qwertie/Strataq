// Host-only checks of the conversation state's sizes and page-pool layout. CUDA is linked but never initialized.
#include "strata/models/qwen38/conversation_snapshot.hpp"
#include "strata/models/qwen38/kernels/kv_q8.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

using namespace strata::core;
namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

/// Checks the running-state sizes of a small model, whole and carved for a layer split's stage.
void sizes_fixture(int experts, bool zero_qsa) {
    ModelGeometry g;
    g.n_layers = zero_qsa ? 3 : 8; g.n_expert = experts;
    g.ssm_state_size = 2; g.ssm_v_heads = 2; g.ssm_conv_channels = 8;
    g.n_head_kv = 1; g.head_dim = 64; g.idx_key_dim = 8;
    std::string error;
    ConversationStateSizes z;
    check(conversation_state_sizes(g, z, error), "checked canonical/pruned/zero-QSA sizing");
    if (!zero_qsa) {
        // #216's carve: a split stage owning layers [4, 8) holds GDN rows 3..5 and QSA ordinal 1 only
        SessionState stage;
        stage.layer_lo = 4; stage.layer_hi = g.n_layers; stage.gdn_alloc = 3; stage.qsa_ord0 = 1; stage.qsa_alloc = 1;
        ConversationStateSizes zs;
        check(conversation_session_sizes(g,stage,zs,error) && zs.gdn == z.gdn / 6 * 3 && zs.tail == z.tail,
              "carved session sizes cover the owned rows only");
        stage.qsa_alloc = 2;
        check(!conversation_session_sizes(g,stage,zs,error), "carve past the last QSA ordinal rejected");
        stage.qsa_alloc = 1; stage.gdn_alloc = 7;
        check(!conversation_session_sizes(g,stage,zs,error), "carve past the GDN rows rejected");
    }
    auto bad_geometry = g; bad_geometry.ssm_state_size = std::numeric_limits<int64_t>::max();
    check(!conversation_state_sizes(bad_geometry,z,error), "running-state arithmetic overflow rejected");
    bad_geometry = g; bad_geometry.qsa_interval = 0;
    check(!conversation_state_sizes(bad_geometry,z,error), "zero layer interval rejected before division");
}
}

/// The real model's conversation in the page pool, with INT8 K/V and 2 MiB pages: 384 KiB of small running state,
/// 112 MiB of GDN state, and per QSA layer 1,768 tokens a page.
void describe_conversation_fixture() {
    const ModelGeometry g;
    StateLayout layout;
    std::string error;
    check(describe_conversation(g, strata::kernels::kv_q8_bytes_per_cell(strata::kernels::qsa_real_shapes()), layout,
                                error) && layout.regions.size() == 2 + 12, "the real model's layout");
    check(layout.regions[0].bytes_for(0) == 9 * 10240 * 4 + 12 * (3 * 128 * 4 + 128 * 4 + 4) &&
              layout.regions[1].bytes_for(0) == 36ull * (128 * 48 * 128 + 10240 * 3) * 4,
          "the fixed regions: the small running state and the GDN state");
    check(layout.regions[2].kind == RegionKind::per_block && layout.regions[2].tokens_in(2 << 20) == 1768 &&
              layout.regions[13].bytes_for(1768) == 442 * (4 * 1056 + 512),
          "a QSA layer's page holds 1,768 tokens' INT8 K/V and pooled keys");
}

int main() {
    describe_conversation_fixture();
    for (int experts : {256,512})
        for (bool zero_qsa : {false,true}) sizes_fixture(experts,zero_qsa);
    std::printf("conversation_validation_test: %d host-only checks passed\n", checks);
}
