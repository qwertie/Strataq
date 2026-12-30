// src/models/nemochonk/kernels/attention_parity.cpp - the attention layer's kernels (attention.hpp) against their
// formulas in double precision, on random inputs with the cache rows scattered over blocks: no model, needs a GPU.
#include "../../../../tests/gpu_test.hpp"
#include "strata/common/kernels/f16_bits.hpp"
#include "strata/models/nemochonk/kernels/attention.hpp"

#include <algorithm>
#include <functional>
#include <numeric>

using namespace strata::nemochonk;
using namespace gpu_test;
using strata::kernels::f16_from_f32;
using strata::kernels::f32_from_f16;
using strata::models::KvRows;

namespace {

using Floats = std::vector<float>;
using Ids = std::vector<int32_t>;
constexpr size_t kHeads = 16, kDim = 256, kIndexHeads = 4, kIndexDim = 128;
constexpr int64_t kCells = 5000;
constexpr size_t kStep = 16;   // the most tokens of a step
std::mt19937 rng(5);
std::normal_distribution<float> normal;

Floats make_normal(size_t n, float scale = 1.0f) {
    return make_floats(n, [=] { return scale * normal(rng); });
}

/// A cache of kCells rows whose blocks of `per_block` rows lie in reverse order.
struct Cache {
    std::vector<uint8_t*> host_blocks;
    KvRows rows;

    Cache(Uploads& gpu, uint32_t row_bytes, uint32_t per_block) {
        const size_t blocks = (kCells + per_block - 1) / per_block, block_bytes = (size_t) per_block * row_bytes;
        uint8_t* const memory = gpu.add(std::vector<uint8_t>(blocks * block_bytes));
        for (size_t b = 0; b < blocks; ++b)
            host_blocks.push_back(memory + (blocks - 1 - b) * block_bytes);
        rows.blocks = gpu.add(host_blocks);
        rows.host_blocks = host_blocks.data();
        rows.per_block = per_block;
        rows.bytes = row_bytes;
    }
    /// Gets all rows' values, one row after the other.
    std::vector<uint16_t> read() const {
        std::vector<uint16_t> all;
        rows.for_each_run(0, kCells, [&](size_t, size_t bytes, const uint8_t* at) {
            const std::vector<uint16_t> part = download((const uint16_t*) at, bytes / 2);
            all.insert(all.end(), part.begin(), part.end());
            return true;
        });
        return all;
    }
};

struct Conversation {
    Cache kv, index;
    std::vector<uint16_t> kv_bits, index_bits;   ///< what the rows should hold

    explicit Conversation(Uploads& gpu)
        : kv(gpu, MqaCache::kKvBytes, 90), index(gpu, MqaCache::kIndexBytes, 360) {
        const Floats k = make_normal(kCells * kDim), v = make_normal(kCells * kDim),
                     ik = make_normal(kCells * kIndexDim);
        for (size_t c = 0; c < (size_t) kCells; ++c) {
            for (const Floats* x : {&k, &v})
                for (size_t i = 0; i < kDim; ++i)
                    kv_bits.push_back(f16_from_f32((*x)[c * kDim + i]));
            for (size_t i = 0; i < kIndexDim; ++i)
                index_bits.push_back(f16_from_f32(ik[c * kIndexDim + i]));
        }
        const float *d_k = gpu.add(k), *d_v = gpu.add(v), *d_ik = gpu.add(ik);
        for (int64_t at = 0, n = 0; at < kCells; at += n) {   // a prompt's chunk, then windows of 1 to 7 tokens
            n = at == 0 ? 3000 : std::min<int64_t>(1 + at % 7, kCells - at);
            store_cells({kv.rows, index.rows}, at, d_k + at * kDim, d_v + at * kDim, d_ik + at * kIndexDim, (int) n,
                        nullptr);
        }
    }
};

void test_normalize_layer() {
    const size_t n_tok = 3;
    for (size_t width : {kIndexDim, (size_t) 3072}) {
        const Floats x = make_floats(n_tok * width, [] { return 2.0f + 3.0f * normal(rng); }), w = make_normal(width),
                     b = make_normal(width);
        Uploads gpu;
        float* const y = gpu.add(x);
        normalize_layer(y, gpu.add(w), gpu.add(b), (int) width, 1e-6f, y, (int) n_tok, nullptr);
        Floats want;
        for (size_t t = 0; t < n_tok; ++t) {
            const float* row = &x[t * width];
            const double mean = std::accumulate(row, row + width, 0.0) / (double) width;
            double squares = 0;
            for (size_t i = 0; i < width; ++i)
                squares += (row[i] - mean) * (row[i] - mean);
            for (size_t i = 0; i < width; ++i)
                want.push_back((float) ((row[i] - mean) / std::sqrt(squares / (double) width + 1e-6) * w[i] + b[i]));
        }
        check_close(download(y, want.size()), want, 1e-5, "normalize_layer, " + std::to_string(width) + " wide");
    }
}

/// Checks the search for `n_tok` tokens from `first` on; returns their cells.
Ids test_find_cells(const Conversation& c, int64_t first, size_t n_tok) {
    const Floats q = make_normal(n_tok * kIndexHeads * kIndexDim), w = make_normal(n_tok * kIndexHeads);
    Uploads gpu;
    int32_t* const ids = gpu.add(Ids(n_tok * kTopK, -1));
    const size_t scratch_bytes = get_find_cells_scratch_bytes(first + (int64_t) n_tok, (int) n_tok);
    void* const scratch = gpu.add(std::vector<uint8_t>(scratch_bytes));
    find_cells(c.index.rows, first, gpu.add(q), gpu.add(w), ids, (int) n_tok, scratch, nullptr);
    const Ids got = download(ids, n_tok * kTopK);

    // A cell whose exact score is within rounding of the lowest one kept may be on either side.
    bool distinct = true, best = true;
    for (size_t t = 0; t < n_tok; ++t) {
        const size_t cells = (size_t) first + t + 1, kept = std::min(cells, (size_t) kTopK);
        std::vector<bool> is_kept(cells);
        for (size_t i = 0; i < kTopK; ++i) {
            const int32_t id = got[t * kTopK + i];
            const bool ok = i < kept ? id >= 0 && id < (int32_t) cells && !is_kept[(size_t) id] : id == -1;
            distinct &= ok;
            if (ok && i < kept)
                is_kept[(size_t) id] = true;
        }
        std::vector<double> scores(cells);
        for (size_t p = 0; p < cells; ++p)
            for (size_t h = 0; h < kIndexHeads; ++h) {
                double dot = 0;
                for (size_t i = 0; i < kIndexDim; ++i)
                    dot += (double) q[(t * kIndexHeads + h) * kIndexDim + i] *
                           f32_from_f16(c.index_bits[p * kIndexDim + i]);
                scores[p] += std::max(dot, 0.0) * w[t * kIndexHeads + h];
            }
        std::vector<double> sorted = scores;
        std::nth_element(sorted.begin(), sorted.begin() + (ptrdiff_t) kept - 1, sorted.end(), std::greater<>());
        const double lowest = sorted[kept - 1];
        for (size_t p = 0; p < cells; ++p)
            best &= is_kept[p] ? scores[p] > lowest - 1e-4 : scores[p] < lowest + 1e-4;
    }
    const std::string what = "find_cells, " + std::to_string(n_tok) + " tokens from " + std::to_string(first);
    check(distinct, what + ": different cells, as many as there should be");
    check(best, what + ": the cells with the highest scores");
    return got;
}

/// Computes `attend` for one token in double precision, appending [16][256] values to `out`.
void attend_reference(const Conversation& c, const float* q, const int32_t* ids, size_t cells, Floats& out) {
    for (size_t h = 0; h < kHeads; ++h) {
        std::vector<double> p(cells), sum(kDim);
        for (size_t i = 0; i < cells; ++i) {
            const uint16_t* key = &c.kv_bits[(ids ? (size_t) ids[i] : i) * 2 * kDim];
            for (size_t j = 0; j < kDim; ++j)
                p[i] += (double) q[h * kDim + j] * f32_from_f16(key[j]) / 16.0;
        }
        const double top = *std::max_element(p.begin(), p.end());
        double total = 0;
        for (size_t i = 0; i < cells; ++i) {
            p[i] = std::exp(p[i] - top);
            total += p[i];
            const uint16_t* value = &c.kv_bits[(ids ? (size_t) ids[i] : i) * 2 * kDim + kDim];
            for (size_t j = 0; j < kDim; ++j)
                sum[j] += p[i] * f32_from_f16(value[j]);
        }
        for (double v : sum)
            out.push_back((float) (v / total));
    }
}

/// Checks `attend` for `n_tok` tokens from `first` on, whose cells are `ids` (empty: all).
void test_attend(const Conversation& c, int64_t first, size_t n_tok, const Ids& ids) {
    const size_t row = kHeads * kDim;
    const Floats q = make_normal(n_tok * row, 1.5f);
    Uploads gpu;
    const float* const d_q = gpu.add(q);
    const int32_t* const d_ids = ids.empty() ? nullptr : gpu.add(ids);
    float* const out = gpu.add(Floats(n_tok * row));
    void* const scratch = gpu.add(std::vector<uint8_t>(get_attend_scratch_bytes((int) n_tok)));
    const auto run = [&](size_t step) {
        for (size_t t = 0; t < n_tok; t += step)
            attend(c.kv.rows, first + (int64_t) t, d_q + t * row, d_ids ? d_ids + t * kTopK : nullptr, out + t * row,
                   (int) std::min(step, n_tok - t), scratch, nullptr);
        return download(out, n_tok * row);
    };
    const Floats together = run(n_tok);
    Floats want;
    for (size_t t = 0; t < n_tok; ++t)
        attend_reference(c, &q[t * row], ids.empty() ? nullptr : &ids[t * kTopK],
                         std::min((size_t) first + t + 1, (size_t) kTopK), want);
    const std::string what = "attend, " + std::to_string(n_tok) + " tokens from " + std::to_string(first) +
                             (ids.empty() ? "" : " to the cells found");
    const Floats in_steps = run(kStep);
    check_close(in_steps, want, 1e-5, what + ", in steps");
    check(same_bits(run(1), in_steps) && same_bits(run(3), in_steps), what + ": the same bits 1 or 3 at a time");
    if (n_tok <= kStep)
        return;
    check_close(together, want, 5e-3, what);   // (a prompt's kernel rounds the queries to FP16, as the keys are)
    const auto get_first_part = [&](const Floats& all) { return Floats(all.begin(), all.begin() + (kStep + 1) * row); };
    check(same_bits(get_first_part(run(kStep + 1)), get_first_part(together)),
          what + ": the same bits with fewer others");
}

/// Checks that scratch for long prompts also fits their last few tokens, which need the most of it.
void test_attend_scratch() {
    size_t most = 0;
    for (int n_tok = 1; n_tok <= 2048; ++n_tok)
        most = std::max(most, get_attend_scratch_bytes(n_tok));
    check(get_attend_scratch_bytes(2048) == most && get_attend_scratch_bytes(12) > get_attend_scratch_bytes(8),
          "attend: scratch for 2048 tokens fits every smaller call");
}

}  // namespace

int main() {
    test_attend_scratch();
    test_normalize_layer();
    Uploads gpu;
    const Conversation c(gpu);
    check(same_bits(c.kv.read(), c.kv_bits), "store_cells' keys and values");
    check(same_bits(c.index.read(), c.index_bits), "store_cells' index keys");
    test_attend(c, 0, 20, {});
    test_attend(c, 2028, 20, {});   // up to the last position that needs no search
    for (auto [first, n_tok] : {std::pair<int64_t, size_t>{2030, 40}, {4980, 20}, {4999, 1}})
        test_attend(c, first, n_tok, test_find_cells(c, first, n_tok));
    return report("nemochonk_attention_parity");
}
