// src/common/kernels/cpu/iq_avx2_rows.inl - the IQ4_NL down rows of iq_avx2.cpp.  Not a header: iq_avx2.cpp
// includes it twice,
//
//   STRATA_ROWS_VNNI 0   the AVX2 forms (namespace plain);
//   STRATA_ROWS_VNNI 1   the same loops with AVX-VNNI (namespace vnni, built with STRATA_AVXVNNI): vpdpbusd for
//                        maddubs + madd(ones).  Integer sums, so the same bits.
//
// Every function here is STRATA_ROWS_FN: nothing in the plain copy, GCC/Clang's target("avxvnni") in the VNNI copy, so
// the AVX-VNNI intrinsics compile in these functions only and the plain copy stays AVX2 (-mavxvnni on the whole file
// would let the compiler use the extension anywhere).  MSVC takes the intrinsics under /arch:AVX2.  The VNNI copy is
// called only where cpu_avxvnni_ok().

// Four u8 x s8 products per int32 lane.  vpdpbusd does not saturate where maddubs would, but maddubs cannot here: the
// u8 side is an IQ4_NL |w| <= 127, so a pair is at most 2 * 127 * 128.
STRATA_ROWS_FN inline __m256i dot4u(__m256i u8, __m256i s8) {
#if STRATA_ROWS_VNNI
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u8, s8);
#else
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u8, s8), _mm256_set1_epi16(1));
#endif
}

STRATA_ROWS_FN inline float ggml_hsum8(__m256 x) {
    __m128 s = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

// ---- IQ4_NL (type 20): 32-value blocks of 18 bytes (f16 d + 16 nibble bytes) against Q8_0 activations.
// ggml-cpu's own AVX-2 dot (ggml_vec_dot_iq4_nl_q8_0) is single-token: every token redoes the nibble ->
// kvalues_iq4nl pshufb decode and the |w| half of the signed x signed product.  Here both are computed once
// per block; every token then costs a sign, a maddubs, a madd and an fmadd.  The arithmetic is ggml's - only
// the order of the float additions differs.
template <int NT> STRATA_ROWS_FN
void iq4nl_rows(const uint8_t* w, size_t row_bytes, int n, const block_q8_0* const* y, float* const* out,
                int r0, int r1) {
    const __m128i values = _mm_loadu_si128((const __m128i*) kvalues_iq4nl);
    const __m128i m4b = _mm_set1_epi8(0x0f);
    const int nb = n / QK4_NL;
    const int pf = prefetch_distance();
    // The tokens' block scales as F32, converted once per call rather than once per row
    thread_local std::vector<float> yd;
    yd.resize((size_t) NT * nb);
    for (int t = 0; t < NT; ++t)
        for (int ib = 0; ib < nb; ++ib)
            yd[(size_t) t * nb + ib] = h2f(y[t][ib].d);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * row_bytes;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        // Block ib + 1 is decoded before the tokens apply block ib, as in q8f_rows: 6% less time at 3-4 tokens on a
        // Zen 3 (one thread, cached expert), the same at one token.
        const auto decode = [&](int ib, __m256i& q4, float& dx) {
            const uint8_t* blk = row + (size_t) ib * sizeof(block_iq4_nl);
            rows_ahead(blk, pf);
            const __m128i bits = _mm_loadu_si128((const __m128i*) (blk + 2));
            const __m128i lo = _mm_and_si128(bits, m4b);                      // values 0..15
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(bits, 4), m4b);    // values 16..31
            q4 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_shuffle_epi8(values, lo)),
                                         _mm_shuffle_epi8(values, hi), 1);
            dx = h2f(u16(blk));
        };
        __m256i q4n;   // the next block's codebook values and scale
        float dxn;
        decode(0, q4n, dxn);
        for (int ib = 0; ib < nb; ++ib) {
            const __m256i q4 = q4n;
            const float dx = dxn;
            if (ib + 1 < nb)
                decode(ib + 1, q4n, dxn);
            const __m256i aq = _mm256_sign_epi8(q4, q4);   // |w|: the unsigned operand of maddubs
            for (int t = 0; t < NT; ++t) {
                const __m256i q8 = _mm256_loadu_si256((const __m256i*) y[t][ib].qs);
                const __m256i p = dot4u(aq, _mm256_sign_epi8(q8, q4));
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * yd[(size_t) t * nb + ib]), _mm256_cvtepi32_ps(p),
                                          accf[t]);
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r] = hsum8(accf[t]);
    }
}

STRATA_ROWS_FN void iq4nl_nt(const uint8_t* w, size_t row_bytes, int n, const block_q8_0* const* y, int nt,
                             float* const* out, int r0, int r1) {
    switch (nt) {
        case 1: iq4nl_rows<1>(w, row_bytes, n, y, out, r0, r1); break;
        case 2: iq4nl_rows<2>(w, row_bytes, n, y, out, r0, r1); break;
        case 3: iq4nl_rows<3>(w, row_bytes, n, y, out, r0, r1); break;
        case 4: iq4nl_rows<4>(w, row_bytes, n, y, out, r0, r1); break;
        default: for (int t0 = 0; t0 < nt; t0 += 4) {
            const int k = nt - t0 < 4 ? nt - t0 : 4;
            iq4nl_nt(w, row_bytes, n, y + t0, k, out + t0, r0, r1);
        }
    }
}

#undef STRATA_ROWS_VNNI
#undef STRATA_ROWS_FN
