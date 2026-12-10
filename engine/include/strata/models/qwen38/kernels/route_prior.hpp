// include/strata/models/qwen38/kernels/route_prior.hpp - STRATA_ROUTE_PRIOR=lambda (opt-in, changes the output):
// cache-conditioned routing in verify windows.  See src/models/qwen38/kernels/cuda/route_prior.cu.
#pragma once

#include <cstdint>

namespace strata::kernels {

/// Picks `k` experts per token over `logits` (n_tok x n_expert), where a resident expert (`res_layer[e] >= 0`, the
/// layer's residency table) gets `lambda` added to its logit for the SELECTION; the weights are the router's own
/// probabilities (softmax over the unbiased logits) renormalised over the k picked, as the native router does.
/// `routed` (null: none) gets the k the router itself picks, without the bonus, for the counts of the experts' use.
/// Runs Qwen3.8-Flash-Next's 512 experts and 10 picks and Qwen4-35B-A3B's 256 and 8; throws std::invalid_argument
/// for other counts.
void route_prior_top_k(const float* logits, const int32_t* res_layer, float lambda, int32_t* ids, float* weights,
                       int n_tok, int n_expert, int k, void* stream, int32_t* routed = nullptr);
/// The same with the bonus read from `lambda` (device-readable, e.g. mapped host memory) when the kernel runs, so that
/// a captured graph follows its changes (strata-qwen4's MTP drafter).
void route_prior_top_k(const float* logits, const int32_t* res_layer, const float* lambda, int32_t* ids,
                       float* weights, int n_tok, int n_expert, int k, void* stream, int32_t* routed = nullptr);

}  // namespace strata::kernels
