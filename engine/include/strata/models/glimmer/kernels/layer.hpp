// include/strata/models/glimmer/kernels/layer.hpp - the steps of a Muse Glimmer layer around its matrix products, which
// are the shared ones.  One product makes a token's queries, keys and values, a row of kAttentionInputs values:
// [32][128], [2][128] and [2][128].
#pragma once

#include "strata/models/common/kv_rows.hpp"
#include "strata/models/glimmer/geometry.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::glimmer {

inline constexpr int kHeads = 32, kKvHeads = 2, kHeadDim = 128;
inline constexpr int kAttentionWidth = kHeads * kHeadDim;   ///< the queries of a token
inline constexpr int kAttentionInputs = kAttentionWidth + 2 * kKvHeads * kHeadDim;
/// A cached cell: the keys [2][128], then the values [2][128], as FP16.
inline constexpr uint32_t kCellBytes = 2 * kKvHeads * kHeadDim * sizeof(uint16_t);

/// y = x / sqrt(mean(x^2) + eps) * weight for each of `n_tok` rows of `width` floats (`weight` null: 1); with `adds`
/// that is added to y instead.  `y` may be `x`.
void normalize(const float* x, const float* weight, float eps, int width, float* y, bool adds, int n_tok, void* stream);

/// Gets the angles of the positions `first` .. `first + n_tok - 1` as [n_tok][64] pairs of a cosine and a sine: pair i
/// of a head turns by position * base^(-2i / 128).
void append_angles(double base, int64_t first, int n_tok, std::vector<float>& angles);

/// Normalizes the queries and keys of `inputs` ([n_tok][kAttentionInputs]) by `q_norm` and `k_norm` [128], turns each
/// pair (2i, 2i + 1) of a head's elements by `angles` (append_angles; null: not at all), and writes the queries to `q`
/// [n_tok][32][128] and the keys and values to the cells from `first` on.
void prepare_attention(const float* inputs, const float* q_norm, const float* k_norm, float eps, const float* angles,
                       const models::KvRows& kv, int64_t first, float* q, int n_tok, void* stream);

/// out[t][h] = sum_c softmax_c(q[t][h] . key(c) / sqrt(128)) value(c) over the last `window` cells up to that of token
/// t, which is at `first` + t; heads 0-15 use the first key and value head, 16-31 the second.  How the tokens are cut
/// into calls does not change a bit of the results.
void attend(const models::KvRows& kv, int64_t window, int64_t first, const float* q, float* out, int n_tok,
            void* scratch, void* stream);
/// Gets the size of attend's `scratch` for calls of any number of tokens up to `max_tokens`.
size_t get_attend_scratch_bytes(int max_tokens);

/// x *= sigmoid(gate), for the attention's output `x` and the gate, both [n_tok][kAttentionWidth].
void apply_gate(float* x, const float* gate, int n_tok, void* stream);

/// out = silu(g) * u for rows `gu` [n_tok][2][width] of g, then u; `width` a multiple of 256.
void apply_swiglu(const float* gu, float* out, int width, int n_tok, void* stream);

/// x = cap * tanh(x * scale / cap) for `n` scores.
void cap_scores(float* x, int64_t n, float scale, float cap, void* stream);

}  // namespace strata::glimmer
