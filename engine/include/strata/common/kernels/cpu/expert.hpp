// include/strata/common/kernels/cpu/expert.hpp - P2.S3: the CPU expert path.
//
// This is the Q2_0 expert kernel promoted out of `bench/micro/cpu_s2.cpp`, which is the instrument that
// measured `c` (Memory/LEDGER.md L9/L10: 15.03 ms for one token's full routed set on 6 cores, DRAM-bound at
// 44.14 GB/s) and whose P0.T2 parity passes at 1.461e-06.
//
// IT IS THE SAME CODE, NOT A COPY.  Keeping a second implementation next to a validated one is how a project
// ends up with two answers and no way to say which is right, so `cpu_s2.cpp` is expected to become a thin
// benchmark over these functions.  (Until it is, the two exist side by side and this header says so.)
//
// WHAT MAKES IT FAST, and each of the three was paid for once:
//
//   * `vpdpbusd` (AVX512-VNNI) does four int8 MACs per instruction.  The scalar loop it replaces ran at
//     9.89 GB/s on one core; VNNI is the reason the 6-core figure is 42.55 GB/s.
//   * `vpmultishiftqb` (AVX512-VBMI) unpacks the 2-bit codes eight at a time.  Its ARGUMENT ORDER is
//     (control, data) and was determined empirically - the Intel guide states the opposite, and following the
//     guide produced 43 of 64 wrong codes.
//   * The row accumulator stays a FLOAT VECTOR and is reduced ONCE at the end of the row.  Reducing per
//     64-weight block cost more than the dot products themselves: it made the kernel compute-bound at
//     21 GB/s instead of DRAM-bound at 32.
//
// THE CONTRACT THAT MATTERS, because collapsing it is invisible and cannot match ggml's logits: one Q2_0
// WEIGHT block is QK=64 weights with one fp16 scale, while one ACTIVATION chunk is QKA=32 elements with
// its OWN scale.  So a weight block spans TWO activation chunks with two different scales.  Using one scale
// per weight block is the natural-looking mistake.
#pragma once

#include "strata/core/geometry.hpp"

#include <cstdint>
#include <cstddef>

namespace strata::kernels::cpu {

// ---- geometry, all of it fixed by the artifact (tools/verify_q2_0_geometry.py: 202/202 tensors at QK=64) ----
inline constexpr int QK = 64;       // QK2_0: weights per fp16 scale
inline constexpr int QKA = 32;      // QK8_1/QK8_0: ACTIVATION elements per scale
inline constexpr int BB = 18;       // bytes per 64-weight Q2_0 block: 2 fp16-scale + 16 codes

/// Gets the largest value of a size among the compiled shapes, for an array that must hold any of them.
constexpr int get_largest_compiled(int64_t core::ModelGeometry::*field) {
    int64_t m = 0;
    for (const core::ModelGeometry& g : core::kCompiledGeometries) m = g.*field > m ? g.*field : m;
    return (int) m;
}
inline constexpr int kMaxH = get_largest_compiled(&core::ModelGeometry::n_embd);
inline constexpr int kMaxFF = get_largest_compiled(&core::ModelGeometry::n_ff);
inline constexpr int MAXC = kMaxH / QKA;         // 80 activation chunks across the widest reduction in Flash-Next

/// The sizes of one expert in the Strata Q2_0 form (a Q2_0 pack's blob); the comments give Flash-Next's values.
/// The kernels below take them (ExpertLayout::get_q2_sizes has the loaded model's); H and FF are at most kMaxH and
/// kMaxFF, which expert_layout_load checks.
struct Q2Sizes {
    int H;                                      // hidden width, 2560
    int FF;                                     // expert intermediate width, 640
    int ROW_GU = H * 2 / 8;                     // 640 B of codes per gate/up row
    int ROW_D = FF * 2 / 8;                     // 160 B of codes per down row
    int SC_GU = H / QK;                         // 40 weight blocks per gate/up row
    int SC_D = FF / QK;                         // 10 weight blocks per down row
    size_t BLOB = 3ull * (H * FF * BB / QK);    // 1,382,400

    // ---- the blob's internal layout (one expert) ----
    size_t O_GU_CODES = 0;
    size_t O_D_CODES = 2ull * FF * ROW_GU;
    size_t O_GU_SCALES = O_D_CODES + 1ull * H * ROW_D;
    size_t O_D_SCALES = O_GU_SCALES + 2ull * FF * SC_GU * 2;

    constexpr Q2Sizes(int64_t n_embd, int64_t n_ff) : H((int) n_embd), FF((int) n_ff) {}
};

/// One activation in Strata's planar storage: `QKA` elements per chunk.
/// The default legacy quantizer uses FP32 scales and half-away rounding. It is
/// not the pinned ggml CPU Q8_0 contract; expert_set_oracle_q8_0 selects that
/// experimental contract (FP16-rounded scales and x86 nearest-even codes).
///
/// The historical function name `act_quant_q8_1` does not describe a native
/// ggml block layout. One 64-weight block always spans two 32-element chunks.
///
/// `hx[k] = scale[k] * sum[k]` is the weight-independent correction the Q2_0 identity needs
/// (`sum (c-1) d_w xhat d_x = d_w (d_x*sum(c*xhat) - d_x*sum(xhat))`), precomputed once per layer rather than
/// once per row: 640 rows would otherwise recompute it 640 times.
struct ActQ {
    alignas(64) int8_t q[kMaxH];
    float scale[MAXC];
    int32_t sum[MAXC];
    float hx[MAXC];
    int nchunks;
    /// The AVX-2 "bit-plane" image of `q` (src/common/kernels/cpu/q2_avx2.cpp explains it), filled only by
    /// `act_quant_q8_1_avx2` with STRATA_Q2_BITPLANE=1 and read only by `q2_0_gguf_rows_multi_avx2`.  Per pair p of 64-value blocks:
    /// `qp[128p + 32k + 16h + i] = q[128p + 64h + 4i + k]`, `psum[8p + 4h + m]` = the sum of q[128p + 64h + 16m ..
    /// + 16), `pscale[8p + 2c + e] = scale[4p + c]`.  `bp_pairs` is 0 when the image is absent (n % 128 != 0).
    alignas(32) int8_t qp[kMaxH];
    alignas(32) int32_t psum[kMaxH / 16];
    alignas(32) float pscale[kMaxH / 16];
    int bp_pairs = 0;
};

/// Per-worker scratch.  Owned by the caller and passed in, so the token path performs NO allocations
/// (P2.T10) - the kernel itself allocates nothing.
struct ExpertScratch {
    ActQ a1;
    ActQ a2;
    alignas(64) float ff[kMaxFF];
};

/// Runtime CPU feature check.  The kernel uses AVX512-VNNI + AVX512-VBMI + AVX512VL, and code compiled with
/// `/arch:AVX512` can emit AVX-512 anywhere in its translation unit, so a machine without them must be
/// REFUSED rather than silently run.  `s2_expert_scalar` is the fallback and exists for tests.
struct CpuFeatures {
    bool avx512f = false;
    bool avx512bw = false;
    bool avx512vl = false;
    bool avx512_vnni = false;
    bool avx512_vbmi = false;
    bool usable() const { return avx512f && avx512bw && avx512vl && avx512_vnni && avx512_vbmi; }
    /// A one-line description of what is missing, or "ok".
    const char* reason() const;
};
CpuFeatures cpu_features();

/// Exits with a clear message if the CPU cannot run `s2_expert_vnni`.  Called once at startup, so a user on an
/// older CPU learns why at second zero instead of seeing an illegal instruction at token 4000.
void cpu_require_expert_support();

/// Select the pinned x86 Q8_0 activation contract at BOTH expert quantization
/// boundaries and the pinned generic CPU Q2_0 dot reduction in all projections.
/// Default false preserves the legacy quantizer and eight-lane FP32 reduction.
/// Configure before starting worker threads and do not change during a request.
/// GPU expert-cache parity is not established for this mode; the driver must
/// reject combining it with that cache. No allocation occurs in either mode.
void expert_set_oracle_q8_0(bool enabled);

/// `x` -> `a` in the configured contract. The function name is historical;
/// `n` must be a multiple of QKA and at most kMaxH. No allocation occurs.
void act_quant_q8_1(const float* x, int n, ActQ& a);

inline constexpr int MAXT = 8;
bool expert_oracle_q8_0_enabled();

/// Plan v0.3 P6: rows [r0, r1) of a Q2_0 matrix in the GGUF block layout (18 bytes per 64 weights, `row_bytes`
/// per row, `nblocks` blocks each) against `nt` activations: out[t][r].
void q2_0_gguf_rows_multi(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt,
                          float* const* out, int r0, int r1);
/// The same two for CPUs without AVX-512 (src/common/kernels/cpu/q2_avx2.cpp, compiled for AVX2 only).
void q2_0_gguf_rows_multi_avx2(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt,
                               float* const* out, int r0, int r1);
/// STRATA_Q2_BITPLANE=1 (read once): the AVX-2 Q2_0 kernel reads the bit-plane image instead of the legacy one.
bool q2_bitplane_enabled();
/// The pre-bit-plane AVX-2 kernel (the default), kept for A/B and parity.
void q2_0_gguf_rows_multi_avx2_legacy(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt,
                                      float* const* out, int r0, int r1);
/// The same rows with AVX-VNNI on or off, not as cpu_avxvnni_ok() says (tests and benches; on only where it holds).
void q2_0_gguf_rows_multi_avx2_v(bool vnni, const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a,
                                 int nt, float* const* out, int r0, int r1);
void act_quant_q8_1_avx2(const float* x, int n, ActQ& a);
/// The same for CPUs with AVX but no AVX2 (src/common/kernels/cpu/q2_avx1.cpp, the third rung of q2_rows_any /
/// act_quant_any, issue #1699): same arithmetic, 128-bit integer lanes, mul+add instead of FMA (last bits),
/// software fp16 conversion.  Called only behind cpu_avx1_ok() && !cpu_avx2_ok().
void q2_0_gguf_rows_multi_avx1(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt,
                               float* const* out, int r0, int r1);
void q2_0_gguf_rows_multi_avx1_legacy(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt,
                                      float* const* out, int r0, int r1);
void act_quant_q8_1_avx1(const float* x, int n, ActQ& a);

}  // namespace strata::kernels::cpu
