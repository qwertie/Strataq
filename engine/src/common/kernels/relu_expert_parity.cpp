// src/common/kernels/relu_expert_parity.cpp - native_expert_grouped on experts without a gate matrix
// (NativeExpertLayout::relu_limit) against the same expert computed one step at a time: each matrix product by iq_mmvq,
// or on the host where iq_mmvq has no kernel (MXFP4), and the activation on the host.  Synthetic weights at Mistral 5
// NemoChonk's sizes, in the formats its packs use: no model, needs a GPU.
#include "../../../tests/gpu_test.hpp"
#include "../../../tests/random_blocks.hpp"
#include "strata/common/kernels/cpu/relu_expert.hpp"
#include "strata/common/kernels/iq_kernels.hpp"

#include <algorithm>
#include <cstdint>

namespace k = strata::kernels;
using namespace gpu_test;

namespace {

using Floats = std::vector<float>;
constexpr int64_t kWidth = 768, kInner = 4096;
constexpr float kLimit = 16.0f;
constexpr int kMxfp4 = 39;

/// Which token each entry reads, by group: three experts, one of them with a single entry.
const std::vector<int32_t> kGroupStart = {0, 3, 4, 9}, kEntryToken = {0, 2, 4, 1, 0, 1, 2, 3, 4};

/// 32 activations: value i is scale * values[i].
struct Q81Block {
    uint16_t scale, sum;
    int8_t values[32];
};

Floats run_in_steps(const k::NativeExpertLayout& L, const uint8_t* blob, const void* x_q8_1, int n_tok,
                    size_t& above);
Floats multiply(int type, const uint8_t* weights, int64_t rows, int64_t cols, const void* x_q8_1, int n_tok);
Floats multiply_on_host(int type, const uint8_t* weights, int64_t rows, int64_t cols, const void* x_q8_1, int n_tok);
double widen_half(uint16_t h);

/// Compares every entry of a grouped call with its token's row of run_in_steps.
void test_formats(int up_type, int d_type) {
    const std::string name = random_blocks::get_name(up_type) + " up, " + random_blocks::get_name(d_type) + " down";
    if (!k::native_expert_supported(up_type, d_type, kWidth, kInner)) {
        check(false, name + ": no kernels");
        return;
    }
    const k::NativeExpertLayout L = k::native_relu_expert_layout(up_type, d_type, kWidth, kInner, kLimit);
    const int n_groups = (int) kGroupStart.size() - 1, n_entries = (int) kEntryToken.size(), n_tok = 5;
    std::mt19937 rng((unsigned) (up_type * 100 + d_type));
    Uploads gpu;

    std::vector<std::vector<uint8_t>> host_blobs;
    std::vector<const uint8_t*> blobs;
    std::vector<unsigned long long> group_blob;
    for (int g = 0; g < n_groups; ++g) {
        std::vector<uint8_t> blob = random_blocks::make_rows(up_type, kInner, kWidth, rng);
        const std::vector<uint8_t> down = random_blocks::make_rows(d_type, kWidth, kInner, rng);
        blob.insert(blob.end(), down.begin(), down.end());
        if (blob.size() != L.bytes)
            check(false, name + ": the layout is not the size of up and down");
        blobs.push_back(gpu.add(blob));
        host_blobs.push_back(std::move(blob));
        group_blob.push_back((unsigned long long) blobs.back());
    }
    // inputs scaled so that some of the up products are above the limit
    std::normal_distribution<float> normal(0.0f, 60.0f);
    const Floats host_x = make_floats((size_t) (n_tok * kWidth), [&] { return normal(rng); });
    const float* const x = gpu.add(host_x);
    void* const x_q8_1 = gpu.add(std::vector<uint8_t>((size_t) (n_tok * kWidth / 32) * sizeof(Q81Block)));
    k::quantize_q8_1_rows(x, n_tok, kWidth, x_q8_1, nullptr);

    std::vector<int32_t> rows((size_t) n_entries);   // entry e goes to row n_entries - 1 - e
    for (int e = 0; e < n_entries; ++e)
        rows[(size_t) e] = n_entries - 1 - e;
    void* const scratch = gpu.add(std::vector<uint8_t>(k::native_expert_scratch_bytes(n_entries, kInner)));
    float* const out = gpu.add(Floats((size_t) (n_entries * kWidth)));
    k::native_expert_grouped(L, gpu.add(group_blob), gpu.add(kGroupStart), gpu.add(std::vector<int32_t>{n_groups}),
                             gpu.add(rows), gpu.add(kEntryToken), n_groups, n_entries, x_q8_1, scratch, out, nullptr);
    const Floats got = download(out, (size_t) (n_entries * kWidth));

    Floats want(got.size());
    size_t above = 0;
    for (int g = 0; g < n_groups; ++g) {
        const Floats products = run_in_steps(L, blobs[(size_t) g], x_q8_1, n_tok, above);
        for (int e = kGroupStart[(size_t) g]; e < kGroupStart[(size_t) g + 1]; ++e)
            std::copy_n(&products[(size_t) (kEntryToken[(size_t) e] * kWidth)], kWidth,
                        &want[(size_t) (rows[(size_t) e] * kWidth)]);
    }
    check(above > 0, name + ": some values are above the limit");
    check_close(got, want, 1e-5, name);

    // the CPU's version, whose activations have F32 scales where the GPU's have fp16 ones
    k::cpu::CpuReluExpert expert;
    std::string err;
    if (!k::cpu::describe_relu_expert(up_type, d_type, kWidth, kInner, L.gu_row, L.d_row, kLimit, expert, err)) {
        check(false, name + " on the CPU: " + err);
        return;
    }
    Floats on_cpu(got.size());
    std::vector<k::cpu::ReluExpertJob> jobs;
    for (int g = 0; g < n_groups; ++g) {
        jobs.push_back({host_blobs[(size_t) g].data(), {}, {}});
        for (int e = kGroupStart[(size_t) g]; e < kGroupStart[(size_t) g + 1]; ++e) {
            jobs.back().tokens.push_back(kEntryToken[(size_t) e]);
            jobs.back().out.push_back(&on_cpu[(size_t) (rows[(size_t) e] * kWidth)]);
        }
    }
    k::cpu::ExpertPool pool(4, false);
    k::cpu::compute_relu_experts(pool, expert, host_x.data(), n_tok, jobs);
    check_close(on_cpu, got, 2e-2, name + ", the CPU against the GPU");
}

/// Gets the expert's output for every token, a row each; adds how many inner values were above the limit to `above`.
Floats run_in_steps(const k::NativeExpertLayout& L, const uint8_t* blob, const void* x_q8_1, int n_tok,
                    size_t& above) {
    Floats h = multiply(L.gu_type, blob, kInner, kWidth, x_q8_1, n_tok);
    for (float& v : h) {
        above += v > kLimit;
        v = v > 0 ? kLimit * std::tanh(v / kLimit) : 0.0f;
        v *= v;
    }
    Uploads gpu;
    void* const h_q8_1 = gpu.add(std::vector<uint8_t>((size_t) (n_tok * kInner / 32) * sizeof(Q81Block)));
    k::quantize_q8_1_rows(gpu.add(h), n_tok, kInner, h_q8_1, nullptr);
    return multiply(L.d_type, blob + L.down_off, kWidth, kInner, h_q8_1, n_tok);
}

/// Multiplies `rows` x `cols` weights of `type` with each token's row of q8_1 activations; a row of `rows` a token.
/// The kernels of IQ2_XXS, IQ2_S and IQ3_XXS halve whole-number sums and drop the remainder (2e-4 of the result), which
/// can round an activation of the next product differently: only a product that does the same is a reference for them.
Floats multiply(int type, const uint8_t* weights, int64_t rows, int64_t cols, const void* x_q8_1, int n_tok) {
    if (type == kMxfp4)
        return multiply_on_host(type, weights, rows, cols, x_q8_1, n_tok);
    Uploads gpu;
    float* const out = gpu.add(Floats((size_t) (n_tok * rows)));
    k::iq_mmvq(type, weights, x_q8_1, out, (int) cols, (int) rows, n_tok, nullptr);
    return download(out, (size_t) (n_tok * rows));
}

Floats multiply_on_host(int type, const uint8_t* weights, int64_t rows, int64_t cols, const void* x_q8_1, int n_tok) {
    Uploads gpu;
    float* const unpacked = gpu.add(Floats((size_t) (rows * cols)));
    k::iq_dequant_f32(type, weights, rows * cols, unpacked, nullptr);
    const Floats w = download(unpacked, (size_t) (rows * cols));
    const std::vector<Q81Block> x = download((const Q81Block*) x_q8_1, (size_t) (n_tok * cols / 32));
    Floats out;
    for (int t = 0; t < n_tok; ++t)
        for (int64_t r = 0; r < rows; ++r) {
            double sum = 0;
            for (int64_t b = 0; b < cols / 32; ++b) {
                const Q81Block& block = x[(size_t) (t * cols / 32 + b)];
                double part = 0;
                for (int i = 0; i < 32; ++i)
                    part += (double) w[(size_t) (r * cols + b * 32 + i)] * block.values[i];
                sum += part * widen_half(block.scale);
            }
            out.push_back((float) sum);
        }
    return out;
}

/// Gets the value of a finite fp16 number.
double widen_half(uint16_t h) {
    const int exponent = (h >> 10) & 31, mantissa = h & 1023;
    const double magnitude = exponent ? std::ldexp(1024 + mantissa, exponent - 25) : std::ldexp(mantissa, -24);
    return h & 0x8000 ? -magnitude : magnitude;
}

}  // namespace

int main() {
    const int IQ2_XXS = 16, IQ3_XXS = 18, IQ3_S = 21, IQ2_S = 22;
    test_formats(kMxfp4, kMxfp4);   // Mistral's own and Unsloth's packs
    test_formats(IQ3_S, IQ3_XXS);   // ISTA-DASLab's IQ3_S pack
    test_formats(IQ3_XXS, IQ3_S);
    test_formats(IQ2_XXS, IQ2_S);
    return report("relu_expert_parity");
}
