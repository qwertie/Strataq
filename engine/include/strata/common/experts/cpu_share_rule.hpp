// include/strata/common/experts/cpu_share_rule.hpp - how many of a prompt chunk's lacked experts the idle CPU
// computes while the GPU copies the rest over its host link (the prompt path's CPU share).  No GPU needed to check.
//
// An expert the GPU lacks costs the link its blob's bytes; on the CPU it costs a little per expert and a lot per
// token row (an RTX 3060 on PCIe 3.0 x4 with a Ryzen 5 5600G, IQ3_S: 0.8 ms an expert over the link, 0.03-0.07 ms
// an expert plus 0.024 ms a row on 5 AVX2 workers).  So the CPU takes the experts with the fewest tokens first, until
// its predicted time reaches the GPU's for the rest: both then end together.  The prices are measured as the prompt
// is read, from the layers the CPU took part in, so a chunk that did not share cannot move them.  A CPU that ends
// late holds the layer up, so the CPU stops short of the GPU's time by how far the predictions missed so far (RTX 3080
// at 14 GiB, 3,072 tokens: without that margin the CPU ended ~10 ms a layer after the GPU, 2-5% slower than the old
// rule).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cmath>
#include <cstdint>

namespace strata::core::cpu_share {

/// Running least-squares fit of y = p * x1 + q * x2 (p, q >= 0) in which each new sample weighs 1 and the older ones
/// fade by `kKeep` per sample, so the fit follows a machine whose speed drifts (a busier CPU, a longer chunk).
class FadingFit {
public:
    static constexpr double kKeep = 0.97;   ///< about the last 30 samples count: a chunk's worth of layers

    void add(double x1, double x2, double y) {
        s11_ = kKeep * s11_ + x1 * x1;
        s12_ = kKeep * s12_ + x1 * x2;
        s22_ = kKeep * s22_ + x2 * x2;
        s1y_ = kKeep * s1y_ + x1 * y;
        s2y_ = kKeep * s2y_ + x2 * y;
        ++n_;
    }
    /// Tells whether any sample came in.
    bool is_known() const { return n_ > 0; }
    /// Gets the fitted p and q.  Where the samples cannot tell x1's part from x2's (they move together), or one part
    /// comes out negative, the other alone explains y.
    void get(double& p, double& q) const {
        const double det = s11_ * s22_ - s12_ * s12_;
        p = q = 0;
        if (det > 1e-9 * s11_ * s22_) {
            p = (s1y_ * s22_ - s12_ * s2y_) / det;
            q = (s11_ * s2y_ - s12_ * s1y_) / det;
            if (p >= 0 && q >= 0) return;
        }
        // one variable: the one whose own fit leaves the smaller error (sum of y^2 - (sxy)^2 / sxx)
        const double e1 = s11_ > 0 ? s1y_ * s1y_ / s11_ : 0, e2 = s22_ > 0 ? s2y_ * s2y_ / s22_ : 0;
        if (e1 >= e2 && s11_ > 0) p = std::max(0.0, s1y_ / s11_);
        else if (s22_ > 0) q = std::max(0.0, s2y_ / s22_);
    }

private:
    double s11_ = 0, s12_ = 0, s22_ = 0, s1y_ = 0, s2y_ = 0;
    int64_t n_ = 0;
};

/// One layer's prices, in ms, for count_cpu_experts.
struct Prices {
    double cpu_fixed = 0;     ///< the CPU's start: the layer's input brought to RAM and converted
    double cpu_expert = 0;    ///< the CPU's time per expert, beside its rows
    double cpu_row = 0;       ///< the CPU's time per token row, including sending the row's result to the GPU
    double gpu_fixed = 0;     ///< the GPU's expert work that does not wait for the link (the experts it holds)
    double gpu_expert = 0;    ///< the GPU's time per expert it copies over the link
    double margin = 0;        ///< the share of the GPU's time the CPU leaves free (the predictions' measured miss)
};

/// The times a layer's pick predicts (count_cpu_experts).
struct Pick {
    size_t experts = 0;   ///< how many of the candidates the CPU takes
    double cpu_ms = 0;    ///< the CPU's predicted time for them (0 when none)
    double gpu_ms = 0;    ///< the GPU's predicted time for the rest
};

/// Gets how many of a layer's lacked experts the CPU should take: the first k of `tokens` (each candidate's token
/// count, fewest first), the largest k whose CPU time still fits in the GPU's time for the `lacked` - k experts left
/// to it, less the margin.  `lacked` counts every expert the GPU would copy, including those the CPU may not take.
inline Pick count_cpu_experts(const int32_t* tokens, size_t n, int64_t lacked, const Prices& p) {
    Pick pick;
    pick.gpu_ms = p.gpu_fixed + p.gpu_expert * (double) lacked;
    double cpu = p.cpu_fixed;
    for (size_t k = 0; k < n; ++k) {
        cpu += p.cpu_expert + p.cpu_row * tokens[k];
        const double gpu = p.gpu_fixed + p.gpu_expert * (double) (lacked - (int64_t) k - 1);
        if (cpu > (1 - p.margin) * gpu)
            break;
        pick = {k + 1, cpu, gpu};
    }
    return pick;
}

/// The prices of the CPU share, learned from the layers it took part in.  Used by Qwen3.8's prompt path
/// (strata::prefill::Prefill).
class PriceBook {
public:
    /// Sets the GPU's host link (GB/s toward the card; <= 0: unknown, then the GPU's time per lacked expert is the
    /// measured one) and the expert rows' size in bytes, which the CPU's results take back over that link.
    void set_link(double to_gbps, double row_bytes) {
        link_gbps_ = to_gbps;
        row_bytes_ = row_bytes;
    }
    /// Takes one layer's reading: `tokens` in the chunk; the CPU's `experts` and their `rows`, `start_ms` of its
    /// `cpu_ms` before the first expert; the GPU's `gpu_ms` for its `copied` experts of `blob_bytes` each; and what
    /// the pick of those experts predicted (`pick.experts` 0: the experts were not picked by these prices).
    void add(int64_t tokens, int64_t experts, int64_t rows, double start_ms, double cpu_ms, int64_t copied,
             double blob_bytes, double gpu_ms, const Pick& pick) {
        if (experts <= 0 || tokens <= 0) return;
        if (pick.experts > 0 && pick.gpu_ms > 0) {   // the miss of the balance: the CPU's lateness against the GPU
            const double miss = ((cpu_ms + rows * row_ms()) - gpu_ms - (pick.cpu_ms - pick.gpu_ms)) / pick.gpu_ms;
            miss2_ = FadingFit::kKeep * miss2_ + miss * miss;
            misses_ = FadingFit::kKeep * misses_ + 1;
        }
        cpu_.add((double) experts, (double) rows, std::max(0.0, cpu_ms - start_ms));
        start_.add(1.0, (double) tokens, start_ms);
        const double link = copy_ms(blob_bytes);
        if (link > 0) gpu_.add(1.0, (double) tokens, std::max(0.0, gpu_ms - (double) copied * link));
        else if (copied > 0) gpu_.add((double) copied, 0.0, gpu_ms);
    }
    /// Tells whether a reading came in (until then the caller has no prices).
    bool is_known() const { return cpu_.is_known(); }
    /// Gets the prices for a layer of a `tokens`-token chunk whose lacked experts are `blob_bytes` each.
    Prices get(int64_t tokens, double blob_bytes) const {
        Prices p;
        double a, b;
        start_.get(a, b);
        p.cpu_fixed = a + b * (double) tokens;
        cpu_.get(p.cpu_expert, p.cpu_row);
        const double link = copy_ms(blob_bytes);
        p.cpu_row += row_ms();
        p.margin = misses_ > 0 ? std::min(0.5, std::sqrt(miss2_ / misses_)) : 0.0;
        gpu_.get(a, b);
        if (link > 0) {
            p.gpu_fixed = a + b * (double) tokens;
            p.gpu_expert = link;
        } else {
            p.gpu_expert = a;
        }
        return p;
    }

private:
    double copy_ms(double bytes) const { return link_gbps_ > 0 ? bytes / (link_gbps_ * 1e6) : 0.0; }
    double row_ms() const { return copy_ms(row_bytes_); }

    double link_gbps_ = 0, row_bytes_ = 0;
    double miss2_ = 0, misses_ = 0;   ///< faded sum of the squared misses (relative to the GPU's time), and their count
    FadingFit cpu_;     ///< ms = per expert x experts + per row x rows
    FadingFit start_;   ///< ms = fixed + per token x tokens
    FadingFit gpu_;     ///< with the link known: ms beyond the copies = fixed + per token x tokens; else per expert
};

}  // namespace strata::core::cpu_share
