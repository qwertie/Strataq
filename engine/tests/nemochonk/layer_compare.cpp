// tests/nemochonk/layer_compare.cpp - compares each layer of the NemoChonk engine with llama.cpp's, whose values
// reference_dump.cpp wrote.  Every layer gets llama.cpp's own input, so that one layer's rounding does not spread to
// the next; then the engine runs on its own, and its scores of the next token are compared.  The layers with experts
// are compared again with every other expert on the CPU, for a model whose experts take 8 GiB at most (a file cut down
// to a few layers), as the CPU's need a copy in RAM.  Before that, two and three models on the same GPU share the
// layers, as the cards of a layer split do, and must give the scores of the one model bit for bit, also after the cuts
// between them moved.
//
//     layer_compare MODEL.gguf TOKENS.txt REFERENCE_DIR [TOKENS_A_RUN]
//
// llama.cpp's own CPU and GPU versions round differently, and a product's 8-bit activations turn a tiny difference of
// its input into one of about 5e-3.  With Q8_0 weights (gfx1151, 60 tokens), layer 17 of theirs differed by 9.4e-3, and
// this engine by 9.0e-3 from their GPU's values and 9.5e-3 from their CPU's; in the recurrent layers after it, this
// engine gave most tokens their CPU's values to 3e-7.  A file with BF16 weights adds their conversion to Q8_0, which
// llama.cpp does not do: up to 1.3e-2 a layer (600 tokens).
#include "loaded_model.hpp"
#include "strata/common/serve/split_stages.hpp"
#include "strata/core/gpu_defaults.hpp"

#include <algorithm>
#include <chrono>
#include <deque>
#include <fstream>

using namespace nemochonk_test;
using namespace gpu_test;

namespace {

using Floats = std::vector<float>;
constexpr double kLayerLimit = 2e-2;
constexpr uint64_t kMostHostBytes = 8ull << 30;

/// Reads the values of a reference file; empty when there is none.
template <class T> std::vector<T> read_reference(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    std::vector<T> v(f ? (size_t) f.tellg() / sizeof(T) : 0);
    f.seekg(0);
    f.read((char*) v.data(), (std::streamsize) (v.size() * sizeof(T)));
    return v;
}

/// Gets the difference of two rows of values, relative to the size of `reference`'s.
struct Difference {
    double squares = 0, reference_squares = 0;
    void add(float got, float reference) {
        squares += ((double) got - reference) * ((double) got - reference);
        reference_squares += (double) reference * reference;
    }
    double get() const { return std::sqrt(squares / reference_squares); }
};

/// The experts in RAM, for the CPU.
struct HostExperts final : strata::core::ExpertSource {
    std::vector<std::vector<uint8_t>> layers;
    size_t n_expert = 0;
    const uint8_t* blob(int64_t layer, int64_t expert) override {
        const std::vector<uint8_t>& experts = layers[(size_t) layer];
        return experts.data() + (size_t) expert * (experts.size() / n_expert);
    }
};

class Comparison {
public:
    Comparison(const std::string& model, const std::vector<int32_t>& tokens, std::string reference, int step)
        : tokens_(tokens), dir_(std::move(reference)), step_(step) {
        std::string err;
        const auto start = std::chrono::steady_clock::now();
        if (!model_.open(model, "", err) ||
            !model_.load(0, model_.geometry().n_layers(), step, (int64_t) tokens.size(), 0, err) ||
            !load_experts(err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            std::exit(1);
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::printf("loaded in %.1f s: %.2f GiB of dense weights and buffers, %.2f GiB of experts\n", s,
                    (double) model_.get_gpu_bytes() / (1 << 30), (double) expert_bytes_ / (1 << 30));
    }

    /// Compares each layer; `which` says where the experts are.
    void compare_layers(const char* which = "") {
        const Geometry& g = model_.geometry();
        const ConversationState state = make_state();
        const size_t N = (size_t) g.n_embd, S = (size_t) g.streams;
        std::vector<Floats> reference;
        for (size_t l = 0; l < g.layers.size(); ++l)
            reference.push_back(read_reference<float>(dir_ + "/l_out-" + std::to_string(l) + ".bin"));
        std::vector<Difference> differences(g.layers.size());
        std::vector<std::vector<double>> by_token(g.layers.size());
        for (size_t at = 0; at < tokens_.size(); at += (size_t) step_) {
            const size_t n = std::min(tokens_.size() - at, (size_t) step_);
            model_.embed(&tokens_[at], (int) n);
            for (size_t l = 0; l < g.layers.size(); ++l) {
                if (l > 0)
                    upload(model_.get_streams((int) n), get_streams(reference[l - 1], at, n));
                model_.run_layer({{&state, (int64_t) at, 0, (int) n, true}}, l);
                float* const streams = model_.get_streams((int) n);
                model_.wait();
                const Floats got = download(streams, n * S * N), want = get_streams(reference[l], at, n);
                for (size_t t = 0; t < n; ++t) {
                    Difference token;
                    for (size_t i = t * S * N; i < (t + 1) * S * N; ++i) {
                        token.add(got[i], want[i]);
                        differences[l].add(got[i], want[i]);
                    }
                    by_token[l].push_back(token.get());
                }
            }
        }
        for (size_t l = 0; l < g.layers.size(); ++l) {
            if (*which && g.layers[l].ff != FeedForward::Moe)
                continue;
            std::vector<double>& tokens = by_token[l];
            std::sort(tokens.begin(), tokens.end());
            char text[160];
            std::snprintf(text, sizeof text, "layer %zu (%s, %s%s): differs by %.1e (tokens: median %.1e, 99%% %.1e, "
                          "worst %.1e)", l,
                          g.layers[l].mixer == Mixer::Gdp ? "GDP" : "MQA",
                          g.layers[l].ff == FeedForward::Moe     ? "experts"
                          : g.layers[l].ff == FeedForward::Dense ? "dense"
                                                                 : "no feed-forward",
                          which, differences[l].get(), tokens[tokens.size() / 2], tokens[tokens.size() * 99 / 100],
                          tokens.back());
            check(differences[l].get() < kLayerLimit, text);
        }
    }

    /// Takes the odd experts' addresses from the GPU, so that the CPU computes them.
    bool leave_odd_experts_to_cpu(std::string& err) {
        for (size_t i = 1; i < places_.size(); i += 2)
            places_[i] = {};
        model_.set_cpu_experts(&cpu_, 0, true);
        return cpu_.start(model_.weights(), host_, step_, {0}, err) && model_.set_expert_places(places_, err);
    }

    /// Lets run() share the layers between models, each later one from its entry of `cuts` on.  A call has no fewer
    /// cuts than the one before.
    bool split_layers(const std::string& model, const std::vector<int64_t>& cuts, std::string& err) {
        const size_t floats = (size_t) std::max(step_, kWindowTokens) * (size_t) model_.get_hand_off_floats();
        for (size_t k = 0; k <= cuts.size(); ++k) {
            const auto [lb, le] = strata::serve::get_card_layers(cuts, k, get_layers());
            if (k < split_.size()) {
                if (!split_[k].set_layers(lb, le, err))
                    return false;
                continue;
            }
            Model& part = split_.emplace_back();
            void* on_gpu = nullptr;
            hand_offs_.push_back((float*) strata::core::gpu_host_alloc_mapped(floats * sizeof(float), &on_gpu));
            if (!hand_offs_.back() || !part.open(model, "", err) ||
                !part.load(lb, le, step_, (int64_t) tokens_.size(), 0, err) || !part.set_expert_places(places_, err))
                return false;
        }
        return true;
    }
    int64_t get_cpu_experts() const { return cpu_.get_computed(); }
    int64_t get_layers() const { return model_.geometry().n_layers(); }
    bool has_host_copies() const { return expert_bytes_ <= kMostHostBytes; }

    /// Runs the tokens `step` at a time (kept after each window when `guesses`) and returns the scores after every
    /// 64th token and the last.
    Floats run(size_t step, bool guesses) {
        std::vector<Model*> models;
        for (Model& part : split_)
            models.push_back(&part);
        if (models.empty())
            models.push_back(&model_);
        std::vector<ConversationState> states;
        for (size_t k = 0; k < models.size(); ++k)
            states.push_back(make_state());
        const auto run_window = [&](size_t at, size_t n, bool keep, const int32_t* tokens) {
            for (size_t k = 0; k < models.size(); ++k)
                if (!models[k]->run({{&states[k], (int64_t) at, 0, (int) n, keep}}, tokens, nullptr,
                                    k > 0 ? hand_offs_[k] : nullptr,
                                    k + 1 < models.size() ? hand_offs_[k + 1] : nullptr))
                    check(false, "the hand-off");
            models.back()->wait();   // (the next window writes the hand-offs again)
        };
        const size_t vocab = (size_t) model_.geometry().n_vocab;
        Floats scores;
        const auto start = std::chrono::steady_clock::now();
        for (size_t at = 0; at < tokens_.size(); at += step) {
            const size_t n = std::min(tokens_.size() - at, step);
            if (guesses && at + n < tokens_.size()) {   // a window of which only the first n tokens are kept
                std::vector<int32_t> window(tokens_.begin() + (ptrdiff_t) at, tokens_.begin() + (ptrdiff_t) (at + n));
                window.resize((size_t) kWindowTokens, 7);
                run_window(at, (size_t) kWindowTokens, false, window.data());
                for (size_t k = 0; k < models.size(); ++k)
                    models[k]->keep_tokens(states[k], (int) n);
            } else {
                run_window(at, n, true, &tokens_[at]);
            }
            for (size_t t = at; t < at + n; ++t)
                if (t % 64 == 63 || t + 1 == tokens_.size()) {
                    const float* row = models.back()->compute_logits((int) (t - at), 1);
                    models.back()->wait();
                    const Floats host = download(row, vocab);
                    scores.insert(scores.end(), host.begin(), host.end());
                }
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::printf("%zu tokens, %zu at a time%s, by %zu model(s): %.0f tokens/s\n", tokens_.size(), step,
                    guesses ? " with guesses taken back" : "", models.size(), (double) tokens_.size() / s);
        return scores;
    }

    /// Compares the scores that run() got with the reference's.
    void compare_scores(const Floats& got, const char* which) {
        const Floats want = read_reference<float>(dir_ + "/logits.bin");
        const size_t vocab = (size_t) model_.geometry().n_vocab;
        if (got.size() != want.size()) {
            check(false, "the reference has the scores of as many tokens");
            return;
        }
        Difference d;
        size_t same = 0;
        for (size_t i = 0; i < got.size(); ++i)
            d.add(got[i], want[i]);
        for (size_t row = 0; row < got.size(); row += vocab)
            same += std::max_element(&got[row], &got[row] + vocab) - &got[row] ==
                    std::max_element(&want[row], &want[row] + vocab) - &want[row];
        std::printf("on its own, %s: scores differ by %.1e; %zu of %zu tokens have the same best next token\n", which,
                    d.get(), same, got.size() / vocab);
    }

private:
    bool load_experts(std::string& err) {
        host_.n_expert = (size_t) model_.geometry().n_expert;
        host_.layers.resize(model_.weights().get_expert_files().size());
        places_ = nemochonk_test::load_experts(model_.weights(), 0, get_layers(), memory_,
                                               [&](size_t l, auto&& experts) {
            expert_bytes_ += experts.size();
            if (has_host_copies())
                host_.layers[l] = std::move(experts);
            else
                host_.layers = std::vector<std::vector<uint8_t>>(host_.layers.size());
        }, err);
        return !places_.empty() && model_.set_expert_places(places_, err);
    }

    ConversationState make_state() {
        return nemochonk_test::make_state(model_.geometry(), 0, get_layers(), tokens_.size() + kWindowTokens, memory_);
    }

    /// Gets tokens' streams [n][3][n_embd] from llama.cpp's order [n][n_embd][3].
    Floats get_streams(const Floats& reference, size_t first, size_t n) const {
        const size_t N = (size_t) model_.geometry().n_embd, S = (size_t) model_.geometry().streams;
        if (reference.size() < (first + n) * N * S) {
            std::fprintf(stderr, "error: %s has not the values of every token and layer\n", dir_.c_str());
            std::exit(1);
        }
        Floats out(n * S * N);
        for (size_t t = 0; t < n; ++t)
            for (size_t s = 0; s < S; ++s)
                for (size_t i = 0; i < N; ++i)
                    out[(t * S + s) * N + i] = reference[((first + t) * N + i) * S + s];
        return out;
    }

    void upload(float* to, const Floats& values) {
        model_.wait();
        check_gpu(cudaMemcpy(to, values.data(), values.size() * sizeof(float), cudaMemcpyHostToDevice), "upload");
    }

    Uploads memory_;
    Model model_;
    std::deque<Model> split_;         ///< split_layers' models
    std::vector<float*> hand_offs_;   ///< per model of split_: what the one before it gives it
    HostExperts host_;
    CpuExperts cpu_;
    std::vector<ExpertPlace> places_;   ///< of the experts, per layer * n_expert + expert
    uint64_t expert_bytes_ = 0;
    const std::vector<int32_t>& tokens_;
    const std::string dir_;
    const int step_;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: layer_compare MODEL.gguf TOKENS.txt REFERENCE_DIR [TOKENS_A_RUN]\n");
        return 2;
    }
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // a full model takes a minute to load
    std::vector<int32_t> tokens;
    std::ifstream f(argv[2]);
    for (int32_t id; f >> id;)
        tokens.push_back(id);
    const int step = argc > 4 ? std::atoi(argv[4]) : 512;
    strata::core::apply_gpu_defaults();
    Comparison c(argv[1], tokens, argv[3], step);
    c.compare_layers();
    const Floats prompt = c.run((size_t) step, false);
    c.compare_scores(prompt, "as a prompt");
    const bool reads_single = tokens.size() <= 1000;
    const Floats scores = reads_single ? c.run(1, false) : Floats();
    if (reads_single) {
        c.compare_scores(scores, "a token at a time");
        check(same_bits(c.run(3, true), scores), "with guesses that are taken back: the same bits");
    }
    const int64_t half = c.get_layers() / 2, last = c.get_layers() - 1;
    for (const std::vector<int64_t>& cuts : {std::vector<int64_t>{half}, {last}, {half - 1, last}, {1, half}}) {
        std::string err, name = "models that start at layers 0";
        for (int64_t cut : cuts)
            name += ", " + std::to_string(cut);
        if (!c.split_layers(argv[1], cuts, err)) {
            check(false, (name + ": " + err).c_str());
            break;
        }
        check(same_bits(c.run((size_t) step, false), prompt), (name + ", as a prompt: the same bits").c_str());
        if (reads_single)
            check(same_bits(c.run(3, true), scores), (name + ", with guesses taken back: the same bits").c_str());
    }
    if (std::string err; c.has_host_copies()) {
        check(c.leave_odd_experts_to_cpu(err), "the CPU takes the odd experts " + err);
        c.compare_layers(", half of them on the CPU");
        check(c.get_cpu_experts() > 0, "the CPU computed some");
    }
    return report("layer_compare");
}
