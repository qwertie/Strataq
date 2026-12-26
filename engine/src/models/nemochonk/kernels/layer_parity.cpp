// src/models/nemochonk/kernels/layer_parity.cpp - the small kernels between a NemoChonk layer's matrices
// (feed_forward.hpp, residual.hpp, router.hpp) against their formulas in double precision, on random inputs: no model,
// needs a GPU.
#include "../../../../tests/gpu_test.hpp"
#include "strata/models/nemochonk/geometry.hpp"
#include "strata/models/nemochonk/kernels/feed_forward.hpp"
#include "strata/models/nemochonk/kernels/residual.hpp"
#include "strata/models/nemochonk/kernels/router.hpp"

#include <algorithm>
#include <numeric>

using namespace strata::nemochonk;
using namespace gpu_test;

namespace {

using Floats = std::vector<float>;
const Geometry g;
const size_t N = (size_t) g.n_embd, S = (size_t) g.streams;
constexpr float kEps = 1e-5f;
std::mt19937 rng(3);
std::normal_distribution<float> normal;

Floats make_normal(size_t n) { return make_floats(n, [] { return normal(rng); }); }

/// Reads one token's `streams` as residual.hpp defines it, appending the row to `out`.
void read_reference(const float* streams, const Floats& weights, const Floats& norm, Floats& out) {
    std::vector<double> x(N, 0.0);
    double squares = 0;
    for (size_t i = 0; i < N; ++i) {
        for (size_t s = 0; s < S; ++s)
            x[i] += (double) weights[s] * streams[s * N + i];
        squares += x[i] * x[i];
    }
    for (size_t i = 0; i < N; ++i)
        out.push_back((float) (x[i] / std::sqrt(squares / (double) N + kEps) * norm[i]));
}

void test_residual() {
    const size_t n_tok = 5;
    const Floats embeddings = make_normal(n_tok * N), update = make_normal(n_tok * N), mix = make_normal(S * S),
                 write = make_normal(S), read1 = make_normal(S), read2 = make_normal(S), norm1 = make_normal(N),
                 norm2 = make_normal(N);
    Uploads gpu;
    float* const streams = gpu.add(make_normal(n_tok * S * N));
    residual_init(streams, gpu.add(embeddings), (int) n_tok, nullptr);
    Floats want(n_tok * S * N);
    for (size_t i = 0; i < want.size(); ++i)
        want[i] = embeddings[i / (S * N) * N + i % N];
    check(same_bits(download(streams, want.size()), want), "residual_init copies the embedding into every stream");

    // streams that differ, so that a mixed-up stream shows
    const Floats before = make_normal(n_tok * S * N);
    float* const mixed = gpu.add(before);
    float* const out1 = gpu.add(Floats(n_tok * N)), * const out2 = gpu.add(Floats(n_tok * N));
    const ResidualWrite w{gpu.add(mix), gpu.add(write), gpu.add(update)};
    const ResidualRead r1{gpu.add(read1), gpu.add(norm1), out1}, r2{gpu.add(read2), gpu.add(norm2), out2};
    residual_step(mixed, w, r1, r2, kEps, (int) n_tok, nullptr);
    Floats want1, want2;
    for (size_t t = 0; t < n_tok; ++t) {
        const float* old = &before[t * S * N];
        for (size_t s = 0; s < S; ++s)
            for (size_t i = 0; i < N; ++i) {
                double sum = (double) write[s] * update[t * N + i];
                for (size_t from = 0; from < S; ++from)
                    sum += (double) mix[s * S + from] * old[from * N + i];
                want[(t * S + s) * N + i] = (float) sum;
            }
        read_reference(&want[t * S * N], read1, norm1, want1);
        read_reference(&want[t * S * N], read2, norm2, want2);
    }
    const Floats after = download(mixed, want.size());
    check_close(after, want, 1e-5, "residual_step's write");
    check_close(download(out1, n_tok * N), want1, 1e-5, "residual_step's first read");
    check_close(download(out2, n_tok * N), want2, 1e-5, "residual_step's second read");

    float* const alone = gpu.add(Floats(n_tok * N));
    residual_step(mixed, {}, {r2.weights, r2.norm, alone}, {}, kEps, (int) n_tok, nullptr);
    check(same_bits(download(alone, n_tok * N), download(out2, n_tok * N)) &&
              same_bits(download(mixed, want.size()), after),
          "a read without a write: the same bits, and the streams stay");
}

void test_router() {
    const size_t n_tok = 11, experts = (size_t) g.n_expert, picks = (size_t) g.n_expert_used;
    Floats logits = make_normal(n_tok * experts), bias = make_floats(experts, [] { return 0.2f * normal(rng); });
    for (size_t e : {40, 7, 300})   // equal scores at the top of token 0: the lower expert first
        logits[e] = 9.0f, bias[e] = 0.5f;
    for (size_t e = 0; e < experts; ++e)   // token 1's sum is below the clamp
        logits[experts + e] = -20.0f;
    Uploads gpu;
    int32_t* const ids = gpu.add(std::vector<int32_t>(n_tok * picks));
    float* const weights = gpu.add(Floats(n_tok * picks));
    route_experts(gpu.add(logits), gpu.add(bias), g.expert_scale, ids, weights, (int) n_tok, nullptr);

    std::vector<int32_t> want_ids;
    Floats want_weights;
    const auto sigmoid = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
    for (size_t t = 0; t < n_tok; ++t) {
        const float* row = &logits[t * experts];
        std::vector<int32_t> order(experts);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            return sigmoid(row[a]) + bias[(size_t) a] > sigmoid(row[b]) + bias[(size_t) b];
        });
        order.resize(picks);
        double sum = 0;
        for (int32_t e : order)
            sum += sigmoid(row[e]);
        for (int32_t e : order) {
            want_ids.push_back(e);
            want_weights.push_back((float) (sigmoid(row[e]) / std::max(sum, 6.103515625e-5) * g.expert_scale));
        }
    }
    const std::vector<int32_t> got = download(ids, want_ids.size());
    check(got == want_ids, "route_experts picks the reference's experts, in its order");
    check(got[0] == 7 && got[1] == 40 && got[2] == 300, "of equal scores the lower expert comes first");
    check_close(download(weights, want_weights.size()), want_weights, 1e-5, "route_experts' weights");
}

void test_feed_forward() {
    const size_t n_tok = 5, n_out = (size_t) g.n_expert;
    const Floats weight = make_normal(n_out * N), x = make_normal(n_tok * N);
    Uploads gpu;
    const float *const d_weight = gpu.add(weight), *const d_x = gpu.add(x);
    float* const y = gpu.add(Floats(n_tok * n_out)), * const alone = gpu.add(Floats(n_tok * n_out));
    multiply_f32(d_weight, d_x, (int) N, (int) n_out, y, (int) n_tok, nullptr);
    Floats want;
    for (size_t t = 0; t < n_tok; ++t) {
        multiply_f32(d_weight, d_x + t * N, (int) N, (int) n_out, alone + t * n_out, 1, nullptr);
        for (size_t r = 0; r < n_out; ++r) {
            double sum = 0;
            for (size_t i = 0; i < N; ++i)
                sum += (double) weight[r * N + i] * x[t * N + i];
            want.push_back((float) sum);
        }
    }
    const Floats got = download(y, want.size());
    check_close(got, want, 1e-5, "multiply_f32");
    check(same_bits(got, download(alone, want.size())), "multiply_f32: the same bits token by token");

    apply_activation(y, (int64_t) want.size(), nullptr);
    for (size_t i = 0; i < want.size(); ++i)
        want[i] = got[i] <= 0 ? 0.0f : (float) std::pow(kReluLimit * std::tanh((double) got[i] / kReluLimit), 2);
    check_close(download(y, want.size()), want, 1e-5, "apply_activation");
}

}  // namespace

int main() {
    test_residual();
    test_router();
    test_feed_forward();
    return report("nemochonk_layer_parity");
}
