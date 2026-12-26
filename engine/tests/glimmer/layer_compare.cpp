// tests/glimmer/layer_compare.cpp - compares each layer of the Muse Glimmer engine with llama.cpp's, whose values
// ../nemochonk/reference_dump.cpp wrote.  Every layer gets llama.cpp's own input, so that one layer's rounding does not
// spread to the next; then the engine runs on its own, and its scores of the next token are compared.
//
//     layer_compare MODEL.gguf TOKENS.txt REFERENCE_DIR [TOKENS_A_RUN]
#include "../gpu_test.hpp"
#include "strata/core/gpu_defaults.hpp"
#include "strata/models/glimmer/kernels/layer.hpp"
#include "strata/models/glimmer/model.hpp"

#include <algorithm>
#include <chrono>
#include <fstream>

using namespace strata::glimmer;
using namespace gpu_test;

namespace {

using Floats = std::vector<float>;
constexpr double kLayerLimit = 0.03;     // of a layer's output, relative to its size
constexpr size_t kScoredEvery = 64;      // reference_dump.cpp's scores follow every 64th token and the last

/// Reads `count` floats of a reference file from the `first`-th on; fewer when it ends before.
Floats read_reference(const std::string& path, size_t first, size_t count) {
    std::ifstream f(path, std::ios::binary);
    Floats v(count);
    f.seekg((std::streamoff) (first * sizeof(float)));
    f.read((char*) v.data(), (std::streamsize) (count * sizeof(float)));
    v.resize((size_t) f.gcount() / sizeof(float));
    return v;
}

/// Gets the difference of two rows of values, relative to the size of `reference`'s.
struct Difference {
    double squares = 0, reference_squares = 0;
    void add(const float* got, const float* reference, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            squares += ((double) got[i] - reference[i]) * ((double) got[i] - reference[i]);
            reference_squares += (double) reference[i] * reference[i];
        }
    }
    double get() const { return std::sqrt(squares / reference_squares); }
};

class Comparison {
public:
    Comparison(const std::string& model, const std::vector<int32_t>& tokens, std::string reference, int step)
        : tokens_(tokens), dir_(std::move(reference)), step_((size_t) step) {
        std::string err;
        if (!model_.load(model, step, err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            std::exit(1);
        }
        std::printf("loaded %.2f GiB of weights and buffers\n", (double) model_.get_gpu_bytes() / (1 << 30));
        for (size_t l = 0; l < model_.weights().layers().size(); ++l) {
            strata::models::KvRows rows;
            rows.base = memory_.add(std::vector<uint8_t>((tokens.size() + kStepTokens) * kCellBytes));
            rows.bytes = kCellBytes;
            kv_.push_back(rows);
        }
    }

    void compare_layers() {
        const size_t N = (size_t) model_.geometry().n_embd, layers = kv_.size();
        std::vector<Difference> differences(layers);
        std::vector<double> worst(layers);
        for (size_t at = 0; at < tokens_.size(); at += step_) {
            const size_t n = std::min(tokens_.size() - at, step_);
            const std::vector<Window> window = {{&kv_, (int64_t) at, (int) n}};
            model_.start(window, &tokens_[at]);
            for (size_t l = 0; l < layers; ++l) {
                model_.run_layer(window, l);
                model_.wait();
                const Floats got = download(model_.get_residual(), n * N), want = read_layer(l, at, n);
                // (the last layer's file has only the tokens that are scored, which compare_scores checks)
                for (size_t t = 0; t < want.size() / N; ++t) {
                    Difference token;
                    token.add(&got[t * N], &want[t * N], N);
                    differences[l].add(&got[t * N], &want[t * N], N);
                    worst[l] = std::max(worst[l], token.get());
                }
                if (want.size() == n * N)
                    check_gpu(cudaMemcpy(model_.get_residual(), want.data(), want.size() * sizeof(float),
                                         cudaMemcpyHostToDevice), "upload");
            }
        }
        for (size_t l = 0; l + 1 < layers; ++l) {
            char text[120];
            std::snprintf(text, sizeof text, "layer %zu (%s): differs by %.1e (the worst token by %.1e)", l,
                          model_.geometry().is_windowed[l] ? "windowed" : "all cells", differences[l].get(), worst[l]);
            check(differences[l].get() < kLayerLimit, text);
        }
    }

    /// Runs the tokens `step` at a time, or with `guesses` in steps of kStepTokens of which `step` are right, and
    /// returns the scores after every kScoredEvery-th token and the last.
    Floats run(size_t step, bool guesses) {
        const size_t vocab = (size_t) model_.geometry().n_vocab;
        Floats scores;
        const auto start = std::chrono::steady_clock::now();
        for (size_t at = 0; at < tokens_.size(); at += step) {
            const size_t n = std::min(tokens_.size() - at, step);
            std::vector<int32_t> window(tokens_.begin() + (ptrdiff_t) at, tokens_.begin() + (ptrdiff_t) (at + n));
            if (guesses)
                window.resize((size_t) kStepTokens, 7);
            model_.run({{&kv_, (int64_t) at, (int) window.size()}}, window.data());
            for (size_t t = at; t < at + n; ++t)
                if (is_scored(t)) {
                    const float* const row = model_.compute_logits((int) (t - at), 1);
                    model_.wait();
                    const Floats host = download(row, vocab);
                    scores.insert(scores.end(), host.begin(), host.end());
                }
        }
        model_.wait();
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::printf("%zu tokens, %zu at a time%s: %.1f tokens/s\n", tokens_.size(), step,
                    guesses ? " with guesses taken back" : "", (double) tokens_.size() / s);
        return scores;
    }

    void compare_scores(const Floats& got, const char* which) {
        const size_t vocab = (size_t) model_.geometry().n_vocab;
        const Floats want = read_reference(dir_ + "/logits.bin", 0, got.size());
        if (want.size() != got.size()) {
            check(false, "the reference has the scores of as many tokens");
            return;
        }
        Difference d;
        d.add(got.data(), want.data(), got.size());
        size_t same = 0;
        for (size_t row = 0; row < got.size(); row += vocab)
            same += std::max_element(&got[row], &got[row] + vocab) - &got[row] ==
                    std::max_element(&want[row], &want[row] + vocab) - &want[row];
        std::printf("on its own, %s: scores differ by %.1e; %zu of %zu tokens have the same best next token\n", which,
                    d.get(), same, got.size() / vocab);
    }

    /// Checks that two windows of the conversation give the same bits in one step as in two.
    void check_shared_step() {
        const size_t half = tokens_.size() / 2, n = kStepTokens / 2, N = (size_t) model_.geometry().n_embd;
        const auto run_windows = [&](const std::vector<Window>& windows, const std::vector<int32_t>& tokens) {
            model_.run(windows, tokens.data());
            model_.wait();
            return download(model_.get_residual(), tokens.size() * N);
        };
        std::vector<int32_t> first(&tokens_[0], &tokens_[n]), second(&tokens_[half], &tokens_[half] + n), both = first;
        both.insert(both.end(), second.begin(), second.end());
        const Window a{&kv_, 0, (int) n}, b{&kv_, (int64_t) half, (int) n};
        Floats apart = run_windows({a}, first);
        const Floats rest = run_windows({b}, second);
        apart.insert(apart.end(), rest.begin(), rest.end());
        check(same_bits(run_windows({a, b}, both), apart), "two conversations in one step: the same bits as apart");
    }

private:
    bool is_scored(size_t t) const { return t % kScoredEvery == kScoredEvery - 1 || t + 1 == tokens_.size(); }

    Floats read_layer(size_t layer, size_t first, size_t n) const {
        const size_t N = (size_t) model_.geometry().n_embd;
        if (layer + 1 == kv_.size())
            return {};
        Floats v = read_reference(dir_ + "/l_out-" + std::to_string(layer) + ".bin", first * N, n * N);
        if (v.size() == n * N)
            return v;
        std::fprintf(stderr, "error: %s has not the values of every token and layer\n", dir_.c_str());
        std::exit(1);
    }

    Uploads memory_;
    Model model_;
    std::vector<strata::models::KvRows> kv_;
    const std::vector<int32_t>& tokens_;
    const std::string dir_;
    const size_t step_;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: layer_compare MODEL.gguf TOKENS.txt REFERENCE_DIR [TOKENS_A_RUN]\n");
        return 2;
    }
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::vector<int32_t> tokens;
    std::ifstream f(argv[2]);
    for (int32_t id; f >> id;)
        tokens.push_back(id);
    const int step = argc > 4 ? std::atoi(argv[4]) : 512;
    strata::core::apply_gpu_defaults();
    Comparison c(argv[1], tokens, argv[3], step);
    c.compare_layers();
    c.compare_scores(c.run((size_t) step, false), "as a prompt");
    if (tokens.size() <= 1000) {
        const Floats scores = c.run(1, false);
        c.compare_scores(scores, "a token at a time");
        check(same_bits(c.run(3, true), scores), "with guesses that are taken back: the same bits");
        c.check_shared_step();
    }
    return report("glimmer_layer_compare");
}
