// src/common/kernels/cpu/kq_q8f.inl - the K-quant groups (Q2_K .. Q6_K) of the Q8F rows (q8f.hpp) in 256-bit lanes,
// for iq_avx2.cpp and iq_avx512.cpp.  Each includes it inside its own anonymous namespace, so each has a copy compiled
// for its ISA (a shared inline function would be one copy for both).  Uses the includer's h2f and u16.

/// Whether a ggml type is one of the K-quants the Q8F rows take: Q2_K (10) .. Q6_K (14).
constexpr bool is_kq(int type) { return type >= 10 && type <= 14; }

/// One 256-value group of K-quant TY decoded for the Q8F rows (q8f.cpp's decode_half in vectors).  Weight v of half h
/// is d s[2h + v / 16] codes(h)[v], minus dmin mins[2h + v / 16] where has_min.
template <int TY> struct KqGroup {
    static constexpr int bytes = TY == 10 ? 84 : TY == 11 ? 110 : TY == 12 ? 144 : TY == 13 ? 176 : 210;
    /// Q2_K, Q4_K and Q5_K subtract a min; their codes are unsigned, the others' (Q3_K, Q6_K) signed.
    static constexpr bool has_min = TY == 10 || TY == 12 || TY == 13;
    const uint8_t* b;
    float d, dmin = 0.0f;
    int16_t s[16];   // a scale per 16 values
    __m256i mins;    // has_min: the min of 16 values k in int16 lane k

    explicit KqGroup(const uint8_t* blk) : b(blk) {
        if constexpr (TY == 12 || TY == 13) {   // ggml's 6-bit scales and mins (get_scale_min_k4), all eight at once
            uint32_t u[4];
            std::memcpy(u, b + 4, 12);
            u[3] = ((u[2] >> 4) & 0x0f0f0f0fu) | (((u[1] >> 6) & 0x03030303u) << 4);
            const uint32_t mins_lo = u[1] & 0x3f3f3f3fu;
            u[1] = (u[2] & 0x0f0f0f0fu) | (((u[0] >> 6) & 0x03030303u) << 4);
            u[2] = mins_lo;
            u[0] &= 0x3f3f3f3fu;
            const __m128i pairs = _mm_setr_epi8(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
            const __m128i sm = _mm_loadu_si128((const __m128i*) u);   // the eight scales, then the eight mins
            _mm256_storeu_si256((__m256i*) s, _mm256_cvtepu8_epi16(_mm_shuffle_epi8(sm, pairs)));
            mins = _mm256_cvtepu8_epi16(_mm_shuffle_epi8(_mm_srli_si128(sm, 8), pairs));
            d = h2f(u16(b));
            dmin = h2f(u16(b + 2));
        } else if constexpr (TY == 10) {   // scales[16]: scale | min << 4
            const __m128i sm = _mm_loadu_si128((const __m128i*) b), m4 = _mm_set1_epi8(15);
            _mm256_storeu_si256((__m256i*) s, _mm256_cvtepu8_epi16(_mm_and_si128(sm, m4)));
            mins = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(sm, 4), m4));
            d = h2f(u16(b + 80));
            dmin = h2f(u16(b + 82));
        } else if constexpr (TY == 11) {   // twelve bytes of 6-bit scales, biased by 32 (ggml's kmask unpacking)
            uint32_t u[4];
            std::memcpy(u, b + 96, 12);
            const uint32_t hi = u[2];
            u[2] = ((u[0] >> 4) & 0x0f0f0f0fu) | (((hi >> 4) & 0x03030303u) << 4);
            u[3] = ((u[1] >> 4) & 0x0f0f0f0fu) | (((hi >> 6) & 0x03030303u) << 4);
            u[0] = (u[0] & 0x0f0f0f0fu) | ((hi & 0x03030303u) << 4);
            u[1] = (u[1] & 0x0f0f0f0fu) | (((hi >> 2) & 0x03030303u) << 4);
            const __m256i s6 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*) u));
            _mm256_storeu_si256((__m256i*) s, _mm256_sub_epi16(s6, _mm256_set1_epi16(32)));
            d = h2f(u16(b + 108));
        } else {   // Q6_K: int8 scales
            _mm256_storeu_si256((__m256i*) s, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*) (b + 192))));
            d = h2f(u16(b + 208));
        }
    }

    /// Gets the 32 codes of half h as int8.
    __m256i codes(int h) const {
        const __m256i m4 = _mm256_set1_epi8(15);
        const auto bits = [](__m256i v, int shift) { return _mm256_srl_epi16(v, _mm_cvtsi32_si128(shift)); };
        const auto at = [this](int off) { return _mm256_loadu_si256((const __m256i*) (b + off)); };
        if constexpr (TY == 12 || TY == 13) {
            const __m256i lo = _mm256_and_si256(bits(at((TY == 12 ? 16 : 48) + 32 * (h >> 1)), 4 * (h & 1)), m4);
            if constexpr (TY == 12)
                return lo;
            else   // bit h of qh[v] as 16 (the shift by 4 stays within each byte)
                return _mm256_or_si256(lo,
                                       _mm256_and_si256(_mm256_slli_epi16(bits(at(16), h), 4), _mm256_set1_epi8(16)));
        } else if constexpr (TY == 14) {
            const int n = h >> 2, k = h & 3;
            const __m256i lo = _mm256_and_si256(bits(at(64 * n + 32 * (k & 1)), 4 * (k >> 1)), m4);
            const __m256i hi =
                _mm256_and_si256(_mm256_slli_epi16(bits(at(128 + 32 * n), 2 * k), 4), _mm256_set1_epi8(48));
            return _mm256_sub_epi8(_mm256_or_si256(lo, hi), _mm256_set1_epi8(32));
        } else {
            const int n = h >> 2, k = h & 3;
            const __m256i q = _mm256_and_si256(bits(at((TY == 10 ? 16 : 32) + 32 * n), 2 * k), _mm256_set1_epi8(3));
            if constexpr (TY == 10)
                return q;
            else {   // minus 4 where bit 4n + k of hmask[v] is clear
                const __m256i bit = _mm256_set1_epi8((char) (1 << (4 * n + k)));
                const __m256i clear = _mm256_cmpeq_epi8(_mm256_and_si256(at(0), bit), _mm256_setzero_si256());
                return _mm256_sub_epi8(q, _mm256_and_si256(clear, _mm256_set1_epi8(4)));
            }
        }
    }
};

/// Gets the sums of each 16 int8 values of the Q8F activations act[0 .. NT) of n values, for the min terms: sums[t][k]
/// = values 16k .. 16k + 15 of act[t], in a buffer of the calling thread's that the next call reuses.
template <int NT> void kq_sums16(const void* const* act, int n, const int16_t** sums) {
    thread_local std::vector<int16_t> buf;
    buf.resize((size_t) NT * (size_t) (n / 16));
    for (int t = 0; t < NT; ++t) {
        const int8_t* q = (const int8_t*) act[t] + n / 8;
        int16_t* o = buf.data() + (size_t) t * (size_t) (n / 16);
        for (int k = 0; k < n / 16; ++k) {
            int sum = 0;
            for (int v = 0; v < 16; ++v)
                sum += q[16 * k + v];
            o[k] = (int16_t) sum;
        }
        sums[t] = o;
    }
}

/// Adds group i's min term to accm (lane h: half h's): accm = fma(dmin x the activation scales, the mins times the
/// activation's sums of 16, accm), q8f.cpp's order.
template <int TY>
inline __m256 kq_min_term(const KqGroup<TY>& g, const float* ad, const int16_t* sums, int i, __m256 accm) {
    const __m256i mt = _mm256_madd_epi16(g.mins, _mm256_loadu_si256((const __m256i*) (sums + 16 * i)));
    return _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(g.dmin), _mm256_loadu_ps(ad + 8 * i)), _mm256_cvtepi32_ps(mt),
                           accm);
}
