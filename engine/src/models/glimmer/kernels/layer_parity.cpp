// src/models/glimmer/kernels/layer_parity.cpp - the steps of a Muse Glimmer layer (layer.hpp) against their formulas in
// double precision, on random inputs with the cache rows scattered over blocks: no model, needs a GPU.
#include "../../../../tests/gpu_test.hpp"
#include "strata/common/kernels/f16_bits.hpp"
#include "strata/models/glimmer/kernels/layer.hpp"

#include <algorithm>

using namespace strata::glimmer;
using namespace gpu_test;
using strata::kernels::f16_from_f32;
using strata::kernels::f32_from_f16;
using strata::models::KvRows;

namespace {

using Floats = std::vector<float>;
constexpr int64_t kCells = 5000, kWindow = 2048;
constexpr size_t kDim = kHeadDim, kCellValues = kCellBytes / sizeof(uint16_t);
std::mt19937 rng(5);
std::normal_distribution<float> normal;

Floats make_normal(size_t n, float scale = 1.0f) {
    return make_floats(n, [=] { return scale * normal(rng); });
}

/// A cache of kCells random rows, in blocks of 90 rows that lie in reverse order.
struct Cache {
    std::vector<uint16_t> bits;
    std::vector<uint8_t*> host_blocks;
    KvRows rows;

    explicit Cache(Uploads& gpu) {
        const size_t per_block = 90, blocks = (kCells + per_block - 1) / per_block;
        for (const float v : make_normal((size_t) kCells * kCellValues))
            bits.push_back(f16_from_f32(v));
        std::vector<uint16_t> placed(blocks * per_block * kCellValues);
        for (size_t c = 0; c < (size_t) kCells; ++c)
            std::copy_n(&bits[c * kCellValues], kCellValues,
                        &placed[((blocks - 1 - c / per_block) * per_block + c % per_block) * kCellValues]);
        uint8_t* const memory = (uint8_t*) gpu.add(placed);
        for (size_t b = 0; b < blocks; ++b)
            host_blocks.push_back(memory + (blocks - 1 - b) * per_block * kCellBytes);
        rows.blocks = gpu.add(host_blocks);
        rows.host_blocks = host_blocks.data();
        rows.per_block = (uint32_t) per_block;
        rows.bytes = kCellBytes;
    }
};

/// Gets the row x / sqrt(mean(x^2) + eps) * weight.
std::vector<double> get_normalized(const float* x, const float* weight, size_t width, double eps) {
    double squares = 0;
    for (size_t i = 0; i < width; ++i)
        squares += (double) x[i] * x[i];
    std::vector<double> y;
    for (size_t i = 0; i < width; ++i)
        y.push_back(x[i] / std::sqrt(squares / (double) width + eps) * (weight ? weight[i] : 1.0));
    return y;
}

void test_normalize() {
    const size_t n_tok = 3, width = 6656;
    const Floats x = make_normal(n_tok * width, 3.0f), weight = make_normal(width), sum = make_normal(n_tok * width);
    for (const bool adds : {false, true}) {
        Uploads gpu;
        float* const y = gpu.add(adds ? sum : x);
        normalize(adds ? gpu.add(x) : y, adds ? gpu.add(weight) : nullptr, 1e-5f, (int) width, y, adds, (int) n_tok,
                  nullptr);
        Floats want;
        for (size_t t = 0; t < n_tok; ++t) {
            const std::vector<double> row = get_normalized(&x[t * width], adds ? weight.data() : nullptr, width, 1e-5);
            for (size_t i = 0; i < width; ++i)
                want.push_back((float) (row[i] + (adds ? sum[t * width + i] : 0.0f)));
        }
        check_close(download(y, want.size()), want, 1e-5,
                    adds ? "normalize, weighted and added" : "normalize in place");
    }
}

void test_prepare_attention(const Cache& cache, bool turns) {
    const int64_t first = 4321;   // (the angles are large there)
    const size_t n_tok = 5;
    const Floats inputs = make_normal(n_tok * kAttentionInputs, 2.0f), q_norm = make_normal(kDim),
                 k_norm = make_normal(kDim);
    Floats angles;
    if (turns)
        append_angles(500000, first, (int) n_tok, angles);
    Uploads gpu;
    float* const q = gpu.add(Floats(n_tok * kAttentionWidth));
    prepare_attention(gpu.add(inputs), gpu.add(q_norm), gpu.add(k_norm), 1e-5f, turns ? gpu.add(angles) : nullptr,
                      cache.rows, first, q, (int) n_tok, nullptr);
    const std::string how = turns ? "" : ", without positions";
    Floats want_q, want_cells, got_cells;
    for (size_t t = 0; t < n_tok; ++t) {
        const float* row = &inputs[t * kAttentionInputs];
        for (size_t h = 0; h < kHeads + kKvHeads; ++h) {
            const std::vector<double> x =
                get_normalized(row + h * kDim, h < kHeads ? q_norm.data() : k_norm.data(), kDim, 1e-5);
            for (size_t i = 0; i < kDim; i += 2) {
                const double position = turns ? (double) (first + (int64_t) t) : 0.0;
                const double angle = position * std::pow(500000.0, -(double) i / kDim);
                Floats& out = h < kHeads ? want_q : want_cells;
                out.push_back((float) (x[i] * std::cos(angle) - x[i + 1] * std::sin(angle)));
                out.push_back((float) (x[i] * std::sin(angle) + x[i + 1] * std::cos(angle)));
            }
        }
        want_cells.insert(want_cells.end(), row + kAttentionWidth + kKvHeads * kDim,
                          row + kAttentionInputs);
        for (const uint16_t v : download((const uint16_t*) cache.rows.row(first + (int64_t) t), kCellValues))
            got_cells.push_back(f32_from_f16(v));
    }
    check_close(download(q, want_q.size()), want_q, 1e-5, "prepare_attention's queries" + how);
    check_close(got_cells, want_cells, 3e-3, "prepare_attention's cells, rounded to FP16" + how);
}

/// Checks `attend` for `n_tok` tokens from `first` on that see `window` cells.
void test_attend(const Cache& c, int64_t window, int64_t first, size_t n_tok) {
    const size_t row = kAttentionWidth;
    const Floats q = make_normal(n_tok * row, 1.5f);
    Uploads gpu;
    const float* const d_q = gpu.add(q);
    float* const out = gpu.add(Floats(n_tok * row));
    void* const scratch = gpu.add(std::vector<uint8_t>(get_attend_scratch_bytes((int) n_tok)));
    const auto run = [&](size_t step) {
        for (size_t t = 0; t < n_tok; t += step)
            attend(c.rows, window, first + (int64_t) t, d_q + t * row, out + t * row, (int) std::min(step, n_tok - t),
                   scratch, nullptr);
        return download(out, n_tok * row);
    };
    const Floats together = run(n_tok);
    Floats want;
    for (size_t t = 0; t < n_tok; ++t) {
        const int64_t end = first + (int64_t) t + 1, begin = std::max<int64_t>(end - window, 0);
        for (size_t h = 0; h < kHeads; ++h) {
            const size_t kv = h / (kHeads / kKvHeads) * kDim;
            std::vector<double> p, sum(kDim);
            for (int64_t cell = begin; cell < end; ++cell) {
                double dot = 0;
                for (size_t i = 0; i < kDim; ++i)
                    dot += (double) q[(t * kHeads + h) * kDim + i] *
                           f32_from_f16(c.bits[(size_t) cell * kCellValues + kv + i]);
                p.push_back(dot / std::sqrt((double) kDim));
            }
            const double top = *std::max_element(p.begin(), p.end());
            double total = 0;
            for (int64_t cell = begin; cell < end; ++cell) {
                const double w = std::exp(p[(size_t) (cell - begin)] - top);
                total += w;
                for (size_t i = 0; i < kDim; ++i)
                    sum[i] += w * f32_from_f16(c.bits[(size_t) cell * kCellValues + kKvHeads * kDim + kv + i]);
            }
            for (const double v : sum)
                want.push_back((float) (v / total));
        }
    }
    const std::string what = "attend, " + std::to_string(n_tok) + " tokens from " + std::to_string(first) +
                             ", window " + std::to_string(window);
    check_close(together, want, 1e-5, what);
    check(same_bits(run(1), together) && same_bits(run(3), together), what + ": the same bits 1 or 3 tokens at a time");
}

void test_swiglu() {
    const size_t n_tok = 3, width = 512;
    const Floats gu = make_normal(n_tok * 2 * width, 3.0f);
    Uploads gpu;
    float* const out = gpu.add(Floats(n_tok * width));
    apply_swiglu(gpu.add(gu), out, (int) width, (int) n_tok, nullptr);
    Floats want;
    for (size_t t = 0; t < n_tok; ++t)
        for (size_t i = 0; i < width; ++i) {
            const double g = gu[2 * t * width + i];
            want.push_back((float) (g / (1.0 + std::exp(-g)) * gu[(2 * t + 1) * width + i]));
        }
    check_close(download(out, want.size()), want, 1e-5, "apply_swiglu");
}

void test_gate_and_cap() {
    const size_t n_tok = 3, n = n_tok * kAttentionWidth;
    const Floats gate = make_normal(n, 2.0f), x = make_normal(n, 90.0f);
    Uploads gpu;
    float *const gated = gpu.add(x), *const capped = gpu.add(x);
    apply_gate(gated, gpu.add(gate), (int) n_tok, nullptr);
    cap_scores(capped, (int64_t) n - 5, 0.196f, 20.0f, nullptr);
    Floats want_gated, want_capped;
    for (size_t i = 0; i < n; ++i) {
        want_gated.push_back((float) (x[i] / (1.0 + std::exp(-(double) gate[i]))));
        want_capped.push_back(i < n - 5 ? (float) (20.0 * std::tanh(x[i] * (double) 0.196f / 20.0)) : x[i]);
    }
    check_close(download(gated, n), want_gated, 1e-5, "apply_gate");
    check_close(download(capped, n), want_capped, 1e-5, "cap_scores, which leaves what follows alone");
}

}  // namespace

int main() {
    test_normalize();
    test_gate_and_cap();
    test_swiglu();
    Uploads gpu;
    const Cache cache(gpu);
    test_attend(cache, kWindow, 0, 20);         // the first cells
    test_attend(cache, kWindow, 2040, 20);      // the window's start leaves the first cell
    test_attend(cache, kWindow, 4990, 3);
    test_attend(cache, 1 << 20, 2040, 20);      // all cells, where a part starts to take two chunks
    test_attend(cache, 1 << 20, 4980, 20);
    test_prepare_attention(cache, true);
    test_prepare_attention(cache, false);
    return report("glimmer_layer_parity");
}
