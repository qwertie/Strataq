// include/strata/core/geometries/qwen4_35b.hpp - Qwen4-35B-A3B (qwen4exp), a compiled shape (geometry.hpp).
#pragma once

namespace strata::core {

/// Qwen4-35B-A3B's sizes.
struct Qwen4_35B {
    static constexpr const char* name = "qwen4_35b";
    static constexpr ModelGeometry g = [] {
        ModelGeometry m;
        m.n_embd = 2048;
        m.n_layers = 40;
        m.n_head = 16;
        m.n_head_kv = 2;
        m.ssm_v_heads = 32;
        m.ssm_conv_channels = 2 * m.ssm_state_size * m.ssm_k_heads + m.ssm_state_size * m.ssm_v_heads;
        m.ssm_value_dim = m.ssm_state_size * m.ssm_v_heads;
        m.hc_lr = 256;
        m.n_expert = 256;
        m.n_expert_used = 8;
        m.n_ff = 512;
        m.n_ff_shexp = 512;
        return m;
    }();
};

}  // namespace strata::core
