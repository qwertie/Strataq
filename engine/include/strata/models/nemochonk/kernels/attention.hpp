// include/strata/models/nemochonk/kernels/attention.hpp - MQA, the attention layer: 16 query heads that share one key
// and one value a token, without position encoding.
//
// A token attends to every cached token before it and itself while those are at most kTopK, and beyond that to the
// kTopK of them that a small "indexer" with keys of its own scores highest.  The matrix products around these steps
// are the shared ones (iq_mmvq).
#pragma once

#include "strata/models/common/kv_rows.hpp"
#include "strata/models/nemochonk/geometry.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::nemochonk {

inline constexpr int kTopK = 2048;   ///< Geometry::idx_top_k

/// What one attention layer keeps of a conversation, a row a token, as FP16 (BF16's 8 bits moved a layer's output by
/// 1%).
struct MqaCache {
    static constexpr uint32_t kKvBytes = 1024, kIndexBytes = 256;   ///< a row of each
    models::KvRows kv;      ///< the key [256], then the value [256]
    models::KvRows index;   ///< the indexer's key [128]
};

/// y = (x - mean(x)) / sqrt(variance(x) + eps) * weight + bias for each of `n_tok` rows of `width` floats (at most
/// 3072); `y` may be `x`.
void normalize_layer(const float* x, const float* weight, const float* bias, int width, float eps, float* y, int n_tok,
                     void* stream);

/// Rounds tokens' keys and values ([n_tok][256] each) and normalized indexer keys ([n_tok][128]) to FP16 and stores
/// them as the rows from `first` on.
void store_cells(const MqaCache& cache, int64_t first, const float* k, const float* v, const float* index_key,
                 int n_tok, void* stream);

/// Finds the cells that the tokens at positions `first` .. `first + n_tok - 1` attend to: of the rows up to its own,
/// the kTopK with the highest sum_h w[h] * relu(q[h] . key), in an order that depends on nothing else.  A token with
/// fewer rows gets them all.  `q`: the indexer's queries [n_tok][4][128]; `w`: its head weights [n_tok][4]; `ids`:
/// [n_tok][kTopK].
void find_cells(const models::KvRows& index, int64_t first, const float* q, const float* w, int32_t* ids, int n_tok,
                void* scratch, void* stream);
/// Gets the size of find_cells' `scratch` for a conversation of up to `cells` rows.
size_t get_find_cells_scratch_bytes(int64_t cells, int n_tok);

/// out[t][h] = sum_c softmax_c(q[t][h] . key(c) / 16) value(c) over the cells of token t: `ids` from find_cells, or
/// without them all rows up to its own (at most kTopK).  `q` and `out`: [n_tok][16][256].  How the tokens are cut into
/// calls of up to 16 does not change a bit of the results; more take a kernel of their own on NVIDIA cards, which rounds
/// differently, but gives a token the same bits in any call.
void attend(const models::KvRows& kv, int64_t first, const float* q, const int32_t* ids, float* out, int n_tok,
            void* scratch, void* stream);
/// Gets the size of `scratch` for calls of any number of tokens up to `max_tokens`.
size_t get_attend_scratch_bytes(int max_tokens);

}  // namespace strata::nemochonk
