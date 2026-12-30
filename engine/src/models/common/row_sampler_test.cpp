// src/models/common/row_sampler_test.cpp - checks that RowSampler draws the same distribution whether or not a drafter
// guesses: the tokens at a row follow the scores there, whatever distribution the guess was drawn from, and also when
// it is a lookup's, which nobody drew.
#include "strata/models/common/row_sampler.hpp"

#include "../../../tests/gpu_test.hpp"
#include "strata/common/kernels/spec_prob.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <string>
#include <vector>

using namespace strata;
using namespace gpu_test;

namespace {

constexpr int kVocab = 8192, kTokens = 6, kDraws = 6000;
constexpr int kFirst = 40;   // the first of the tokens that have a chance

/// Gets the scores of a row whose tokens kFirst, kFirst + 1, .. have the given chances.
std::vector<float> get_scores(const std::vector<double>& chances) {
    std::vector<float> scores((size_t) kVocab, -60.0f);
    for (size_t i = 0; i < chances.size(); ++i)
        scores[(size_t) kFirst + i] = (float) std::log(chances[i]);
    return scores;
}

struct Outcome {
    std::vector<double> share = std::vector<double>(kTokens);   ///< of each token at the row that judges the guess
    double kept = 0;                                            ///< the share of guesses that the row repeated
};

/// Draws the token after a row many times, each time at another position and with a guess from `guesses` to judge, or
/// without any the first likely token, as a lookup's guess.
Outcome draw_often(const std::vector<double>& chances, const std::vector<double>& guesses, kernels::DraftRule rule) {
    models::RowSampler sampler(kVocab, 8);
    serve::Sampling sampling;
    sampling.temperature = 1.0f;
    sampling.top_k = 0;
    sampling.top_p = 1.0f;
    sampling.min_p = 0.0f;
    sampling.seed = 11;
    sampler.start_request(3, sampling);
    sampler.set_draft_rule(rule);
    std::vector<float> rows = get_scores(chances);
    rows.insert(rows.end(), rows.begin(), rows.begin() + kVocab);   // (the row after the guess)
    const std::vector<float> drafter = get_scores(guesses.empty() ? chances : guesses);
    Uploads gpu;
    const float* const scores = gpu.add(rows);
    float* const drafter_scores = gpu.add(drafter);
    kernels::SamplerParams* const params = gpu.add(std::vector<kernels::SamplerParams>(1));
    int32_t* const ints = gpu.add(std::vector<int32_t>(8 + core::kSpecQStride));
    float* const chance = gpu.add(std::vector<float>(1));
    char* const scratch = gpu.add(std::vector<char>(kernels::coupled_draft_scratch_bytes(kVocab)));
    kernels::SamplerParams p = sampler.get_sampling(3);
    p.penalty_last_n = 0;
    check_gpu(cudaMemcpy(params, &p, sizeof p, cudaMemcpyHostToDevice), "upload");
    Outcome got;
    std::string err;
    for (int pos = 0; pos < kDraws; ++pos) {
        check_gpu(cudaMemcpy(ints, &pos, sizeof pos, cudaMemcpyHostToDevice), "upload");
        kernels::spec_draft_sample(drafter_scores, kVocab, nullptr, nullptr, kVocab, params, ints + 1, 0, 0, ints,
                                   scratch, ints + 2, chance, ints + 8, false, 1, nullptr);
        int32_t guess = kFirst;
        if (!guesses.empty()) {
            check_gpu(cudaMemcpy(&guess, ints + 2, sizeof guess, cudaMemcpyDeviceToHost), "download");
            sampler.set_draft_lists(3, pos, {guess}, ints + 8);
        }
        std::vector<int32_t> picks;
        if (!sampler.pick({{3, 7, pos, -1}, {3, guess, pos + 1, 0}}, scores, picks, nullptr, err)) {
            check(false, err);
            return got;
        }
        if (picks[0] >= kFirst && picks[0] < kFirst + kTokens)
            got.share[(size_t) (picks[0] - kFirst)] += 1.0 / kDraws;
        got.kept += (picks[0] == guess) / (double) kDraws;
    }
    return got;
}

/// Gets the largest difference between the shares and the chances, in standard deviations of a share.
double get_worst_deviation(const Outcome& o, const std::vector<double>& chances) {
    double worst = 0;
    for (size_t i = 0; i < chances.size(); ++i)
        worst = std::max(worst, std::abs(o.share[i] - chances[i]) / std::sqrt(chances[i] * (1 - chances[i]) / kDraws));
    return worst;
}

}  // namespace

int main() {
    const std::vector<double> chances{0.35, 0.25, 0.2, 0.1, 0.06, 0.04}, guesses{0.2, 0.4, 0.05, 0.25, 0.05, 0.05};
    double overlap = 0, both = 0;   // what a rule keeps: min(p, q) summed, or the chance to draw the same token twice
    for (size_t i = 0; i < chances.size(); ++i) {
        overlap += std::min(chances[i], guesses[i]);
        both += chances[i] * guesses[i];
    }
    const Outcome plain = draw_often(chances, guesses, {kernels::DraftRule::Exact}),
                  judged = draw_often(chances, guesses, {kernels::DraftRule::Speculative});
    const double error = 4 * std::sqrt(0.25 / kDraws);
    std::printf("  kept %.3f by exact (%.3f expected), %.3f by speculative (%.3f)\n", plain.kept, both, judged.kept,
                overlap);
    check(get_worst_deviation(plain, chances) < 4, "exact: the tokens follow the scores");
    check(get_worst_deviation(judged, chances) < 4, "speculative: the tokens follow the scores, not the drafter's");
    check(std::abs(plain.kept - both) < error, "exact keeps the guesses that the row draws too");
    check(std::abs(judged.kept - overlap) < error, "speculative keeps as many guesses as the distributions overlap");
    for (const auto kind : {kernels::DraftRule::Exact, kernels::DraftRule::Speculative}) {
        const Outcome looked_up = draw_often(chances, {}, {kind});
        std::printf("  kept %.3f of a lookup's guesses (%.3f expected)\n", looked_up.kept, chances[0]);
        check(get_worst_deviation(looked_up, chances) < 4, "a lookup's guess: the tokens follow the scores");
        check(std::abs(looked_up.kept - chances[0]) < error, "and it is kept as often as the row would draw it");
    }
    return report("row_sampler_test");
}
