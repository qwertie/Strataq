// src/models/nemochonk/kernels/gdp_parity.cpp - gdp_scan against its formula (gdp.hpp) in double precision, on
// random inputs: no model, needs a GPU.
//
// Plausible misreadings of the formula also give outputs of the right shape and size, so the test first shows that
// its inputs tell them apart (the reference with the misreading must differ from the reference).
#include "strata/models/nemochonk/kernels/gdp.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata::nemochonk;

namespace {

const Geometry g;
const int H = (int) g.gdp_heads, K = (int) g.gdp_key_dim, V = (int) g.gdp_value_dim, U = (int) kGdpUpdates;
constexpr float kEps = 1e-5f;
int failures = 0;

enum class Misreading { None, DecayPerUpdate, SimultaneousUpdates, NormBeforeGate, KeysByHead };

/// Tokens' inputs on the host, laid out as GdpRows.
struct Inputs {
    int n_tok;
    std::vector<float> qkv, decay, beta, z, gamma, state;
};
/// What a scan leaves.
struct Result {
    std::vector<float> y, state;
};
/// How to run gdp_scan: the tokens of each call, and its `n_keep` (-1: null).
struct Run {
    std::vector<int> pieces;
    int n_keep = -1;
    bool outputs = true, write_state = true;
};

void check(bool ok, const std::string& what);
Inputs make_inputs(int n_tok, unsigned seed);
Result run_reference(const Inputs& in, int n_tok, Misreading misreading = Misreading::None);
Result run_gpu(const Inputs& in, const Run& run);
double get_error(const std::vector<float>& a, const std::vector<float>& b);
bool same_bits(const std::vector<float>& a, const std::vector<float>& b);

void test_formula() {
    const Inputs in = make_inputs(40, 1);
    const Result want = run_reference(in, in.n_tok), got = run_gpu(in, {{in.n_tok}});
    const double y_error = get_error(got.y, want.y), state_error = get_error(got.state, want.state);
    char text[128];
    std::snprintf(text, sizeof text, "40 tokens: relative error %.1e (outputs), %.1e (state)", y_error, state_error);
    check(y_error < 1e-5 && state_error < 1e-5, text);

    const std::pair<Misreading, const char*> misreadings[] = {
        {Misreading::DecayPerUpdate, "decaying at each update"},
        {Misreading::SimultaneousUpdates, "updates that all read the same state"},
        {Misreading::NormBeforeGate, "the norm before the gate"},
        {Misreading::KeysByHead, "keys ordered by head, then update"}};
    for (const auto& [misreading, name] : misreadings)
        check(get_error(run_reference(in, in.n_tok, misreading).y, want.y) > 1e-3,
              std::string("the inputs tell apart: ") + name);
}

void test_runs() {
    const Inputs in = make_inputs(16, 2);
    const Result whole = run_gpu(in, {{16}});
    const Result cut = run_gpu(in, {{1, 6, 9}});
    check(same_bits(whole.y, cut.y) && same_bits(whole.state, cut.state), "16 tokens in runs of 1, 6 and 9: same bits");

    const Result guess = run_gpu(in, {{16}, -1, true, false});
    check(same_bits(guess.y, whole.y) && same_bits(guess.state, in.state),
          "without write_state: same outputs, old state");
    for (int keep : {0, 1, 7, 16, 99}) {
        const Result kept = run_gpu(in, {{16}, keep, false, true});
        const int n = std::min(keep, 16);
        const std::vector<float> want = n ? run_gpu(in, {{n}}).state : in.state;
        check(same_bits(kept.state, want), "n_keep = " + std::to_string(keep) + ": the state after " +
                                               std::to_string(n) + " tokens");
    }
}

// ---- helpers

void check(bool ok, const std::string& what) {
    std::printf("  %-80s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    failures += !ok;
}

void check_gpu(cudaError_t e, const char* what) {
    if (e == cudaSuccess)
        return;
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}

Inputs make_inputs(int n_tok, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    const auto fill = [&](std::vector<float>& v, size_t n, auto&& make) {
        v.resize(n);
        for (float& x : v)
            x = make();
    };
    const size_t n = (size_t) n_tok, channels = (size_t) g.gdp_conv_channels();
    Inputs in{n_tok, {}, {}, {}, {}, {}, {}};
    fill(in.qkv, n * channels, [&] { return normal(rng); });
    for (size_t t = 0; t < n; ++t)   // the queries and keys are unit vectors
        for (int vec = 0; vec < H * (1 + U); ++vec) {
            float* x = &in.qkv[t * channels + (size_t) vec * K];
            double ss = 0;
            for (int i = 0; i < K; ++i)
                ss += (double) x[i] * x[i];
            for (int i = 0; i < K; ++i)
                x[i] = (float) (x[i] / std::sqrt(ss));
        }
    fill(in.decay, n * H, [&] { return -0.3f * std::abs(normal(rng)); });
    fill(in.beta, n * U * H, [&] { return 1.0f / (1.0f + std::exp(-normal(rng))); });
    fill(in.z, n * H * V, [&] { return normal(rng); });
    fill(in.gamma, (size_t) H * V, [&] { return 1.0f + 0.2f * normal(rng); });
    fill(in.state, (size_t) g.gdp_state_floats(), [&] { return normal(rng); });
    return in;
}

Result run_reference(const Inputs& in, int n_tok, Misreading misreading) {
    std::vector<double> s(in.state.begin(), in.state.end());
    Result out;
    out.y.resize((size_t) n_tok * H * V);
    const auto dot = [&](const double* row, const float* x) {
        double sum = 0;
        for (int i = 0; i < K; ++i)
            sum += row[i] * x[i];
        return sum;
    };
    for (int t = 0; t < n_tok; ++t)
        for (int h = 0; h < H; ++h) {
            const float* q = &in.qkv[(size_t) t * g.gdp_conv_channels()];
            const float* keys = q + H * K;
            const float* values = keys + U * H * K;
            const double decay = std::exp((double) in.decay[(size_t) t * H + h]);
            std::vector<double> gated((size_t) V), plain((size_t) V);
            double ss_gated = 0, ss_plain = 0;
            for (int c = 0; c < V; ++c) {
                double* row = &s[((size_t) h * V + c) * K];
                std::vector<double> before(row, row + K);
                for (int u = 0; u < U; ++u) {
                    if (u == 0 || misreading == Misreading::DecayPerUpdate)
                        for (int i = 0; i < K; ++i)
                            row[i] *= decay;
                    if (u == 0)
                        before.assign(row, row + K);
                    const float* k = keys + (misreading == Misreading::KeysByHead ? h * U + u : u * H + h) * K;
                    const double* seen = misreading == Misreading::SimultaneousUpdates ? before.data() : row;
                    const double delta =
                        (values[(u * H + h) * V + c] - dot(seen, k)) * in.beta[((size_t) t * U + u) * H + h];
                    for (int i = 0; i < K; ++i)
                        row[i] += delta * k[i];
                }
                const double z = in.z[((size_t) t * H + h) * V + c];
                plain[(size_t) c] = dot(row, q + h * K) / std::sqrt((double) K);
                gated[(size_t) c] = plain[(size_t) c] * z / (1.0 + std::exp(-z));
                ss_plain += plain[(size_t) c] * plain[(size_t) c];
                ss_gated += gated[(size_t) c] * gated[(size_t) c];
            }
            const double ss = misreading == Misreading::NormBeforeGate ? ss_plain : ss_gated;
            for (int c = 0; c < V; ++c)
                out.y[((size_t) t * H + h) * V + c] =
                    (float) (gated[(size_t) c] / std::sqrt(ss / V + kEps) * in.gamma[(size_t) h * V + c]);
        }
    out.state.assign(s.begin(), s.end());
    return out;
}

/// Runs gdp_scan on copies of `in`, one call for each of `run.pieces`.
Result run_gpu(const Inputs& in, const Run& run) {
    std::vector<void*> allocated;
    const auto upload = [&](const auto& host) {
        void* p = nullptr;
        const size_t bytes = host.size() * sizeof host[0];
        check_gpu(cudaMalloc(&p, bytes), "cudaMalloc");
        check_gpu(cudaMemcpy(p, host.data(), bytes, cudaMemcpyHostToDevice), "cudaMemcpy");
        allocated.push_back(p);
        return p;
    };
    Result out{std::vector<float>((size_t) in.n_tok * H * V, 0.0f), in.state};
    float* const state = (float*) upload(in.state);
    float* const y = (float*) upload(out.y);
    const float* const gamma = (const float*) upload(in.gamma);
    const GdpRows all{(const float*) upload(in.qkv), (const float*) upload(in.decay), (const float*) upload(in.beta),
                      (const float*) upload(in.z)};
    const int32_t* keep = run.n_keep < 0 ? nullptr : (const int32_t*) upload(std::vector<int32_t>{run.n_keep});
    int t = 0;
    for (int n : run.pieces) {
        const GdpRows rows{all.qkv + (size_t) t * g.gdp_conv_channels(), all.decay + (size_t) t * H,
                           all.beta + (size_t) t * U * H, all.z + (size_t) t * H * V};
        gdp_scan(state, rows, gamma, kEps, run.outputs ? y + (size_t) t * H * V : nullptr, n, keep, run.write_state,
                 nullptr);
        t += n;
    }
    check_gpu(cudaMemcpy(out.y.data(), y, out.y.size() * sizeof(float), cudaMemcpyDeviceToHost), "read y");
    check_gpu(cudaMemcpy(out.state.data(), state, out.state.size() * sizeof(float), cudaMemcpyDeviceToHost),
              "read state");
    for (void* p : allocated)
        check_gpu(cudaFree(p), "cudaFree");
    out.y.resize((size_t) t * H * V);
    return out;
}

/// Gets the largest difference relative to the reference's root mean square.
double get_error(const std::vector<float>& a, const std::vector<float>& reference) {
    double worst = 0, ss = 0;
    for (size_t i = 0; i < reference.size(); ++i) {
        const double d = std::abs((double) a[i] - reference[i]);
        worst = d <= worst ? worst : d;   // a NaN counts as the worst
        ss += (double) reference[i] * reference[i];
    }
    return worst / std::sqrt(ss / (double) reference.size());
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

}  // namespace

int main() {
    test_formula();
    test_runs();
    std::printf("nemochonk_gdp_parity: %s\n", failures ? "FAILED" : "PASS");
    return failures ? 1 : 0;
}
