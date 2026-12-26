// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file.
// src/ds4/ds4_gguf_cpu.hpp - a GGUF's experts on the CPU lane of maya-ds4: the MXFP4 ones (shared code, mxfp4_rows.hpp;
// the format: ds4_gguf.cuh) and those of the other low-bit types.
#pragma once

#include "strata/common/kernels/cpu/mxfp4_rows.hpp"
#include "strata/common/kernels/cpu/q8f.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::ds4::gguf {

using kernels::cpu::mx_act_bytes;
using kernels::cpu::mx_act_scale;
using kernels::cpu::mx_act_value;
using kernels::cpu::mx_cpu_rows;
using kernels::cpu::mx_quant;
using kernels::cpu::mx_quant_blocks;
using kernels::cpu::mx_quant_blocks_scalar;
using kernels::cpu::mx_rows;
using kernels::cpu::mx_rows_tier;
using kernels::cpu::mx_tier;
using kernels::cpu::mx_tier_name;
using kernels::cpu::mx_tier_ok;
using kernels::cpu::mx_tier_report;
using kernels::cpu::q8_round;
using enum kernels::cpu::MxTier;
using kernels::cpu::kMxCpuMaxN;

/// A GGUF's low-bit experts (ds4_iq.cuh's types) on the CPU lane - the i-quant and K-quant rows (ds4_gg_cpu.cpp) or
/// the trellis rows (ds4_tq_cpu.cpp), chosen by ds4_iq_cpu.cpp: an activation quantized once to the type its rows take,
/// each row one dot.
struct IqCpu {
    int tg = 0, td = 0, n_embd = 0, n_ff = 0;
    int gu_act = 0, d_act = 0;                 // the activations' types: kActQ8F or a ggml type
    size_t gu_row = 0, d_row = 0;              // bytes a weight row
    size_t act_bytes = 0, h_bytes = 0;         // bytes of x (n_embd) and of h (n_ff) as those
};
/// IqCpu::gu_act / d_act of an activation rounded as the device rounds it (ds4_gguf.cu's q8_quant: int8 with an F32
/// scale per 32 values), in the Q8F layout of q8f.hpp: what the trellis rows and the ggml block rows take, so those
/// experts give the same sums on either lane up to their order.  Not a ggml type id.
constexpr int kActQ8F = strata::kernels::cpu::kQ8fAct;
/// The layer's geometry; false (err) when this build or ggml-cpu cannot take it.
bool iq_cpu_fmt(int tg, int td, int n_embd, int n_ff, IqCpu& f, std::string& err);
/// x (k values) as the activation type `act` (f.gu_act / f.d_act) into dst (ds4_gg_cpu.cpp).
void iq_cpu_quant(int act, const float* x, int k, void* dst);
/// ff[t][r] = clamped swiglu(gate_r . a[t], up_r . a[t]) for rows [r0, r1) (limit 0: no clamp), nt tokens.
void iq_cpu_gate_up(const IqCpu& f, const uint8_t* gate, const uint8_t* up, const void* const* act, int nt,
                    float* const* ff, int r0, int r1, float limit);
/// out[t][r] = down_r . hq[t] for rows [r0, r1).
void iq_cpu_down(const IqCpu& f, const uint8_t* down, const void* const* hq, int nt, float* const* out, int r0, int r1);
/// The trellis types (ds4_iq.cuh's is_tq; ds4_tq_cpu.cpp, Strata's tq_cpu kernels): the same calls, reached from the
/// iq_cpu_* ones above for those types (their activations: kActQ8F).
bool tq_cpu_type(int type);
bool tq_cpu_fmt(int tg, int td, int n_embd, int n_ff, IqCpu& f, std::string& err);
void tq_cpu_gate_up(const IqCpu& f, const uint8_t* gate, const uint8_t* up, const void* const* act, int nt, float* const* ff,
                    int r0, int r1, float limit);
void tq_cpu_down(const IqCpu& f, const uint8_t* down, const void* const* hq, int nt, float* const* out, int r0, int r1);

/// ggml block types on the CPU lane (ds4_gg_cpu.cpp): the i-quants and K-quants through the Q8F rows (q8f.hpp) where
/// the CPU has AVX2, through ggml-cpu's row dots on older CPUs.
bool gg_cpu_type(int type);
/// One row of a GGUF block type (Q4_K / Q5_K / Q6_K / Q8_0 / any type ggml has a to_float for) -> k values as BF16
/// (round to nearest even), the host embedding's format.  False: ggml has no decode for this type.
bool gg_row_to_bf16(int type, const uint8_t* row, int k, uint16_t* out);
bool gg_cpu_fmt(int tg, int td, int n_embd, int n_ff, IqCpu& f, std::string& err);
void gg_cpu_gate_up(const IqCpu& f, const uint8_t* gate, const uint8_t* up, const void* const* act, int nt, float* const* ff,
                    int r0, int r1, float limit);
void gg_cpu_down(const IqCpu& f, const uint8_t* down, const void* const* hq, int nt, float* const* out, int r0, int r1);

}  // namespace strata::ds4::gguf
