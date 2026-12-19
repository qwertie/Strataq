// Strata. The prompt sets of ds4_iq.cu on the gfx12 (RDNA4, R9700 = gfx1201) matrix cores: v_wmma_f32_16x16x16_f16, F16 operands,
// F32 accumulation.  Included by ds4_iq.cu inside its anonymous namespace (it uses its Ty, decode<>, load_tab<>, swiglu, SetArgs).
//
// The idea is the CUDA prompt tiles' (set_h16ws_kernel on f-dsv41-cuk-int2): a block-tile of the expert's rows x weight rows, K in
// steps of 64; each i-quant block is decoded ONCE into shared memory as F16 (code * the sub-block's scale: the product is exact up
// to the F16 rounding of the scale and the product) and then shared by every row of the tile; x as F16 rows next to it, both
// double-buffered, one barrier a step.  The F32 FMA tile of today (set_kernel) decodes the weights once per 64 rows and does
// scalar FMAs.  Default ON for gfx12, STRATA_DS4_HIPK=0 switches it off (gfx12 only, the types below, experts of more than 16 rows).
#pragma once
#if defined(STRATA_USE_HIP)

namespace hipk {
// test hooks: force_mode -1 = the default rules, 0 = never, 1 = on wherever the device has the WMMA tiles (gfx11 / gfx12); launches counts the tiles taken
inline std::atomic<int>& force_mode() { static std::atomic<int> f{-1}; return f; }
inline std::atomic<long long>& launches() { static std::atomic<long long> n{0}; return n; }
constexpr int kStH = 72;   // halves a shared row: 64 + 8 (the pad spreads the banks; rows stay 16-byte aligned)
using hv2 = _Float16 __attribute__((ext_vector_type(2)));
using hv8 = _Float16 __attribute__((ext_vector_type(8)));
using fv8 = float __attribute__((ext_vector_type(8)));

template <int T>
constexpr bool kTypes = T == kIQ2_XXS || T == kIQ2_XS || T == kIQ2_S || T == kIQ3_XXS || T == kIQ3_S || T == kIQ4_XS ||
                        T == kIQ1_S || T == kIQ1_M || T == kIQ4_NL;

__device__ __forceinline__ fv8 wmma16(hv8 a, hv8 b, fv8 c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    return c;
#endif
}
using hv16 = _Float16 __attribute__((ext_vector_type(16)));
// RDNA3 / RDNA3.5 (gfx11): the same v_wmma_f32_16x16x16_f16 on wave32, but a lane holds ALL 16 k of its row / column (the two
// half-waves the same values) and the D rows a lane holds are 2 q + hi (gfx12: 8 hi + q).  DS4_HIPK_G11 is set in the device pass only.
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || \
    defined(__gfx1151__) || defined(__gfx1152__)
#define DS4_HIPK_G11 1
#endif
__device__ __forceinline__ fv8 wmma16g11(hv16 a, hv16 b, fv8 c) {
#if defined(DS4_HIPK_G11)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    return c;
#endif
}
__device__ __forceinline__ uint32_t as_u32(hv2 v) { return __builtin_bit_cast(uint32_t, v); }
__device__ __forceinline__ hv2 as_hv2(uint32_t v) { return __builtin_bit_cast(hv2, v); }
// 4 int8 codes (a word) -> 4 halves times the scale: 1024 + (code + 128) is exact in a half's mantissa, less 1152
__device__ __forceinline__ uint2 codes4(int w, hv2 sc) {
    const uint32_t u = (uint32_t) w ^ 0x80808080u;
    const uint32_t lo = __byte_perm(u, 0x64646464u, 0x5140), hi = __byte_perm(u, 0x64646464u, 0x5342);
    const hv2 m = {(_Float16) 1152.0f, (_Float16) 1152.0f};
    const hv2 a = (as_hv2(lo) - m) * sc, b = (as_hv2(hi) - m) * sc;
    return make_uint2(as_u32(a), as_u32(b));
}

#include "ds4_iq_hip_r.inc"

inline bool ok_device() {   // gfx12 unless STRATA_DS4_HIPK=0
    static std::atomic<int> state[16];
    static std::atomic<int> capable[16];   // 1: gfx11 / gfx12
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) return false;
    if (const int f = force_mode().load(std::memory_order_relaxed); f >= 0) {
        if (f == 0) return false;
        int c = capable[dev].load(std::memory_order_relaxed);
        if (c == 0) {
            cudaDeviceProp pr{};
            const bool g = cudaGetDeviceProperties(&pr, dev) == cudaSuccess && (std::strncmp(pr.gcnArchName, "gfx12", 5) == 0 || std::strncmp(pr.gcnArchName, "gfx11", 5) == 0);
            c = g ? 1 : 2;
            capable[dev].store(c, std::memory_order_relaxed);
        }
        return c == 1;
    }
    int v = state[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        cudaDeviceProp prop{};
        const bool ok = cudaGetDeviceProperties(&prop, dev) == cudaSuccess;
        const bool gfx12 = ok && std::strncmp(prop.gcnArchName, "gfx12", 5) == 0;
        const bool gfx11 = ok && std::strncmp(prop.gcnArchName, "gfx11", 5) == 0;
        const int hipk = strata::settings().int_or("ds4-hipk", -1);
        v = gfx12 && hipk != 0 ? 1 : 2;   // (on by default on gfx12; STRATA_DS4_HIPK=0 off)
        // gfx11: the register-weights tiles only.  On by default on gfx1151 (Strix Halo: prompts +22..29% at the same KL, measured), opt-in
        // (STRATA_DS4_HIPK=1) on the other gfx11 parts, which were not measured; STRATA_DS4_HIPK=0 turns it off everywhere
        if (gfx11) {
            const bool halo = std::strncmp(prop.gcnArchName, "gfx1151", 7) == 0;
            v = (hipk >= 0 ? hipk == 1 : halo) ? 3 : 2;
        }
        state[dev].store(v, std::memory_order_relaxed);
    }
    return v == 1 || v == 3;
}
// false: not taken (the caller's tiles do it)
template <int T, bool GU>
inline bool launch(const SetArgs& a, cudaStream_t s) {
    if constexpr (!kTypes<T>) {
        return false;
    } else {
        if (!ok_device() || a.max_rows <= 16) return false;
        const int K = GU ? a.n_embd : a.n_ff, N = GU ? a.n_ff : a.n_embd;
        if (K % 256 != 0 || N % 64 != 0 || a.ldx % 8 != 0 || a.ldo % 2 != 0) return false;
        if (((uintptr_t) (GU ? (const void*) a.xf : (const void*) a.xh) & 15) != 0) return false;
        if (a.max_rows <= 32) return runr<T, GU, 32, 4, 2>(a, s);
        if (a.max_rows <= 64) return runr<T, GU, 64, 4, 2>(a, s);
        return runr<T, GU, 128, 8, 1>(a, s);
    }
}
}  // namespace hipk

#endif
