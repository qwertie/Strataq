// src/common/kernels/cpu/portable.cpp - the CPU kernel symbols on a non-x86 build (aarch64).
//
// Replaces expert.cpp, q2_avx2.cpp, iq_avx2.cpp, iq_avx512.cpp and kq_avx2.cpp, which are AVX-only.
// What a native (GGUF) pack needs from this file is the activation quantizer (expert.cpp's scalar loop, bitwise
// the same as its AVX-512 version).  The i-quant / k-quant multi-token kernels
// report themselves unsupported, so native_expert.cpp takes ggml-cpu's vec_dot, which has NEON paths.  The
// canonical Q2_0 pack (its own blob layout) is refused: those kernels are AVX-512 only.  A native pack's Q2_0
// rows are not routed here: q2_native_kernels() is false when cpu_avx2_ok() is, so they use ggml-cpu too.
// Local port of the approach in https://github.com/Niko1221/Strata/pull/1077 onto main e8ca9af.
#include "strata/common/kernels/cpu/expert.hpp"
#include "strata/common/kernels/cpu/iq_avx2.hpp"
#include "strata/common/kernels/cpu/iq_avx512.hpp"
#include "strata/common/kernels/cpu/kq_avx2.hpp"
#include "strata/common/kernels/cpu/iq_avx1.hpp"
#include "strata/common/kernels/cpu/nvfp4_avx2.hpp"
#include "strata/common/kernels/cpu/nvfp4_avx512.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels::cpu {
namespace {

std::atomic<bool> oracle_q8_0{false};

[[noreturn]] void unsupported(const char* what) {
    std::fprintf(stderr,
                 "error: strata: %s is x86-only (AVX2/AVX-512) and this build has no portable version.\n"
                 "        On this CPU use a native GGUF pack (IQ2_XS, IQ3_S, IQ4_NL, Q4_K, ...).\n",
                 what);
    std::abort();
}

}  // namespace





void act_quant_q8_1(const float* x, int n, ActQ& a) {
    // The Q8_0 oracle contract (expert.cpp's quantize_oracle_q8_0) is an AVX rounding.  The legacy scalar loop
    // below is what the engine uses; the oracle flag would silently quantize differently here.
    if (oracle_q8_0.load(std::memory_order_relaxed)) unsupported("the Q8_0 oracle activation quantizer");
    // expert.cpp's scalar loop: round half away from zero, clamp to +-127.
    a.nchunks = n / QKA;
    for (int k = 0; k < a.nchunks; ++k) {
        const float* xb = x + k * QKA;
        float amax = 0.f;
        for (int j = 0; j < QKA; ++j) amax = std::fmax(amax, std::fabs(xb[j]));
        const float s = amax > 0.f ? amax / 127.f : 0.f;
        const float inv = s > 0.f ? 1.f / s : 0.f;
        int32_t sum = 0;
        int8_t* q = a.q + k * QKA;
        for (int j = 0; j < QKA; ++j) {
            const float t = xb[j] * inv;
            const float r = t + (t >= 0.f ? 0.5f : -0.5f);
            int v = (int) r;
            v = v < -127 ? -127 : (v > 127 ? 127 : v);
            q[j] = (int8_t) v;
            sum += v;
        }
        a.scale[k] = s;
        a.sum[k] = sum;
        a.hx[k] = s * (float) sum;
    }
}

void act_quant_q8_1_avx2(const float* x, int n, ActQ& a) { act_quant_q8_1(x, n, a); }

void s2_expert_vnni(const Q2Sizes&, const uint8_t*, const float*, float*, ExpertScratch&) {
    unsupported("the Q2_0 expert kernel");
}
void s2_expert_vnni_q(const Q2Sizes&, const uint8_t*, const ActQ&, float*, ExpertScratch&) {
    unsupported("the Q2_0 expert kernel");
}
void s2_expert_gu_rows(const Q2Sizes&, const uint8_t*, const ActQ&, float*, int, int) {
    unsupported("the Q2_0 expert kernel");
}
void s2_expert_down_rows(const Q2Sizes&, const uint8_t*, const ActQ&, float*, int, int) {
    unsupported("the Q2_0 expert kernel");
}
void s2_expert_gu_rows_multi(const Q2Sizes&, const uint8_t*, const ActQ* const*, int, float* const*, int, int) {
    unsupported("the Q2_0 expert kernel");
}
void s2_expert_down_rows_multi(const Q2Sizes&, const uint8_t*, const ActQ* const*, int, float* const*, int, int) {
    unsupported("the Q2_0 expert kernel");
}
void s2_expert_vnni_multi(const Q2Sizes&, const uint8_t*, const ActQ* const*, int, float* const*, ExpertScratchMulti&) {
    unsupported("the Q2_0 expert kernel");
}
void q2_0_gguf_rows_multi(const uint8_t*, size_t, int, const ActQ* const*, int, float* const*, int, int) {
    unsupported("the Q2_0 GGUF row kernel");
}
void q2_0_gguf_rows_multi_avx2(const uint8_t*, size_t, int, const ActQ* const*, int, float* const*, int, int) {
    unsupported("the Q2_0 GGUF row kernel");
}
bool q2_bitplane_enabled() { return false; }
void q2_0_gguf_rows_multi_avx2_legacy(const uint8_t*, size_t, int, const ActQ* const*, int, float* const*, int, int) {
    unsupported("the Q2_0 GGUF row kernel");
}
void q2_0_gguf_rows_multi_avx2_v(bool, const uint8_t*, size_t, int, const ActQ* const*, int, float* const*, int, int) {
    unsupported("the Q2_0 GGUF row kernel");
}
void s2_expert_scalar(const Q2Sizes&, const uint8_t*, const float*, float*,
                      bool) { unsupported("the Q2_0 scalar oracle"); }

void q50_512_down_rows(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {
    unsupported("the AVX-512 Q5_0 down kernel");
}
bool q2_rows_512_ok() { return false; }
int iq256_variant() noexcept { return 0; }
int iq256_variants() noexcept { return 0; }
void iq4nl256_down_rows_v(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {
    unsupported("the AVX-2 IQ4_NL kernel");
}
void iq4nl256_down_rows(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {
    unsupported("the AVX-2 IQ4_NL kernel");
}
void q8k_quant_avx2(const float*, void*, int64_t) { unsupported("the AVX-2 Q8_K quantizer"); }
void kq256_rows(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {
    unsupported("the AVX-2 k-quant kernel");
}

// aarch64 has none of the x86 kernels: these names are referenced by shared code but reached only behind
// the x86 feature checks (all of them report unsupported here).
[[noreturn]] static void cpu_kernel_unreachable(const char* name) {
    std::fprintf(stderr, "error: strata: %s is an x86 kernel and cannot run on this CPU\n", name);
    std::abort();
}
void act_quant_q8_1_avx1(const float* x, int n, ActQ& a) { cpu_kernel_unreachable("act_quant_q8_1_avx1"); }
void iq128_down_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt, float* const* out, int r0, int r1) { cpu_kernel_unreachable("iq128_down_rows"); }
bool iq128_down_supported(int ggml_type) noexcept { return false; }
void iq128_gu_rows(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt, float* const* ff, int r0, int r1) { cpu_kernel_unreachable("iq128_gu_rows"); }
bool iq128_supported(int ggml_type) noexcept { return false; }
bool nvfp4_256_fits(int n) { return false; }
void nvfp4_256_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt, float* const* ff, int r0, int r1, float s_gate, float s_up) { cpu_kernel_unreachable("nvfp4_256_gu_rows"); }
void nvfp4_256_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0, int r1, float scale) { cpu_kernel_unreachable("nvfp4_256_rows"); }
bool nvfp4_512_fits(int n) { return false; }
void nvfp4_512_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt, float* const* ff, int r0, int r1, float s_gate, float s_up) { cpu_kernel_unreachable("nvfp4_512_gu_rows"); }
void nvfp4_512_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0, int r1, float scale) { cpu_kernel_unreachable("nvfp4_512_rows"); }
void q2_0_gguf_rows_multi_avx1_legacy(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt, float* const* out, int r0, int r1) { cpu_kernel_unreachable("q2_0_gguf_rows_multi_avx1_legacy"); }
void q2_0_gguf_rows_multi_avx1(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt, float* const* out, int r0, int r1) { cpu_kernel_unreachable("q2_0_gguf_rows_multi_avx1"); }
void q8k_quant_avx1(const float* x, void* y, int64_t n) { cpu_kernel_unreachable("q8k_quant_avx1"); }
// (the trellis rows are tq_cpu.cpp's: its scalar kernel runs here)

}  // namespace strata::kernels::cpu
