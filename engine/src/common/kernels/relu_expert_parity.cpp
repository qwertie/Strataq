// src/common/kernels/relu_expert_parity.cpp - native_expert_grouped on experts without a gate matrix
// (NativeExpertLayout::relu_limit) against the same expert computed one step at a time: each matrix product by iq_mmvq,
// or on the host where iq_mmvq has no kernel (MXFP4), and the activation on the host; and a prompt's run_relu_experts
// (AMD) and StagedReluExperts (NVIDIA) against the expert in double precision.  Synthetic weights at Mistral 5
// NemoChonk's sizes, in the formats its packs use: no model, needs a GPU.
#include "../../../tests/gpu_test.hpp"
#include "../../../tests/random_blocks.hpp"
#include "strata/common/kernels/cpu/relu_expert.hpp"
#include "strata/common/kernels/elementwise.hpp"
#include "strata/common/kernels/iq_kernels.hpp"
#include "strata/common/kernels/prefill/moe_f16_relu.hpp"
#include "strata/common/kernels/prefill/staged_relu_experts.hpp"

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
/// Gets each token's sum of its entries' `rows` times their `weights`, without those of the expert `nowhere`.
Floats add_up_entries(const Floats& rows, const std::vector<int32_t>& ids, int nowhere, const Floats& weights);
Floats unpack(int type, const uint8_t* weights, int64_t n);
std::vector<double> multiply_exactly(const Floats& weights, const std::vector<double>& x);
Floats run_step_kernel(const k::NativeExpertLayout& L, const std::vector<int32_t>& ids, int n_tok, int per_token,
                       const std::vector<unsigned long long>& addresses, const Floats& x);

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

/// Compares the prompt's kernel with the experts in double precision: experts with more entries than a tile, with one
/// and with none of the GPU's; then an entry's bits with those it gets alone.
void test_prompt_kernel() {
    const k::NativeExpertLayout L = k::native_relu_expert_layout(kMxfp4, kMxfp4, kWidth, kInner, kLimit);
    if (!strata::prefill::has_relu_expert_kernels(L)) {
        std::printf("  this GPU has no prompt kernel for experts without a gate\n");
        return;
    }
    constexpr int n_tok = 70, per_token = 2, n_expert = 4, n = n_tok * per_token;
    std::mt19937 rng(9);
    std::normal_distribution<float> normal(0.0f, 60.0f);
    Uploads gpu;
    std::vector<unsigned long long> addresses;
    std::vector<Floats> up, down;   // the experts' weights
    for (int e = 0; e < n_expert; ++e) {
        std::vector<uint8_t> blob = random_blocks::make_rows(kMxfp4, kInner, kWidth, rng);
        const std::vector<uint8_t> second = random_blocks::make_rows(kMxfp4, kWidth, kInner, rng);
        blob.insert(blob.end(), second.begin(), second.end());
        const uint8_t* const at = gpu.add(blob);
        up.push_back(unpack(kMxfp4, at, kInner * kWidth));
        down.push_back(unpack(kMxfp4, at + L.down_off, kWidth * kInner));
        addresses.push_back(e == 3 ? 0 : (unsigned long long) at);   // expert 3 is left out
    }
    std::vector<int32_t> ids;   // expert 0: every token; 1: one; 2: 20; 3: the others
    for (int t = 0; t < n_tok; ++t)
        ids.insert(ids.end(), {0, t == 33 ? 1 : t % 4 == 1 && t < 80 ? 2 : 3});
    const Floats x = make_floats((size_t) (n_tok * kWidth), [&] { return normal(rng); });
    uint16_t* const halves = gpu.add(std::vector<uint16_t>(x.size()));
    k::f32_to_f16_bulk(gpu.add(x), halves, (int64_t) x.size(), nullptr);

    const auto run = [&](const std::vector<int32_t>& experts, const uint16_t* inputs, int k) {
        const size_t n = experts.size();
        const std::vector<int32_t> room(n + 1);
        const std::vector<k::ExpertTile> tiles((size_t) k::count_most_tiles((int64_t) n, n_expert));
        const k::ExpertGroups groups{gpu.add(std::vector<unsigned long long>(n)), gpu.add(room), gpu.add(room),
                                     gpu.add(room), gpu.add(room), gpu.add(tiles), gpu.add(room)};
        k::group_experts(gpu.add(experts), (int) n, k, gpu.add(addresses), n_expert, groups, nullptr);
        float* const out = gpu.add(Floats(n * (size_t) kWidth, -1.0f));
        strata::prefill::run_relu_experts(L, groups, (int) n, n_expert, inputs,
                                          gpu.add(std::vector<uint16_t>(n * (size_t) kInner)), out, nullptr);
        return download(out, n * (size_t) kWidth);
    };
    const Floats got = run(ids, halves, per_token);
    Floats want;
    for (int entry = 0; entry < n; ++entry) {
        const int e = ids[(size_t) entry];
        if (addresses[(size_t) e] == 0) {
            want.insert(want.end(), (size_t) kWidth, -1.0f);   // untouched
            continue;
        }
        const float* const row = &x[(size_t) (entry / per_token * kWidth)];
        std::vector<double> inner = multiply_exactly(up[(size_t) e], {row, row + kWidth});
        for (double& v : inner)
            v = v > 0 ? std::pow(kLimit * std::tanh(v / kLimit), 2) : 0.0;
        for (double v : multiply_exactly(down[(size_t) e], inner))
            want.push_back((float) v);
    }
    check_close(got, want, 5e-3, "the prompt's kernel, MXFP4");
    const Floats alone = run({2}, halves + 41 * kWidth, 1);
    const float* const with_others = &got[(size_t) ((41 * per_token + 1) * kWidth)];
    check(same_bits(alone, Floats(with_others, with_others + kWidth)),
          "the prompt's kernel: an entry gets the same bits alone");
}

/// Compares StagedReluExperts with the experts in double precision: more experts than a group holds, one with every
/// token, some in host memory and one that is nowhere; twice, as the second call finds the staging buffers used.  It
/// may be a little further off than native_expert_grouped, whose activations have 8 bits too.
void test_staged_experts(int up_type, int d_type) {
    const std::string name = "staged: " + random_blocks::get_name(up_type) + " up, " +
                             random_blocks::get_name(d_type) + " down";
    const k::NativeExpertLayout L = k::native_relu_expert_layout(up_type, d_type, kWidth, kInner, kLimit);
    if (!strata::prefill::StagedReluExperts::takes(L)) {
        std::printf("  %s: this build or GPU has no kernels\n", name.c_str());
        return;
    }
    constexpr int n_tok = 150, per_token = 3, n_expert = 40, nowhere = 5, n = n_tok * per_token;
    std::mt19937 rng(11);
    std::normal_distribution<float> normal(0.0f, 60.0f);
    Uploads gpu;
    std::vector<strata::prefill::ExpertPlace> places;
    std::vector<Floats> up, down;
    std::vector<void*> locked;
    for (int e = 0; e < n_expert; ++e) {
        std::vector<uint8_t> blob = random_blocks::make_rows(up_type, kInner, kWidth, rng);
        const std::vector<uint8_t> second = random_blocks::make_rows(d_type, kWidth, kInner, rng);
        blob.insert(blob.end(), second.begin(), second.end());
        const uint8_t* const at = gpu.add(blob);
        up.push_back(unpack(up_type, at, kInner * kWidth));
        down.push_back(unpack(d_type, at + L.down_off, kWidth * kInner));
        places.push_back({e == nowhere ? nullptr : at, false});
        if (e % 3 == 1) {
            void* host = nullptr;
            check_gpu(cudaHostAlloc(&host, blob.size(), cudaHostAllocMapped), "cudaHostAlloc");
            std::memcpy(host, blob.data(), blob.size());
            locked.push_back(host);
            places.back() = {(const uint8_t*) host, true};
        }
    }
    std::vector<int32_t> ids;   // every token: expert 0, one of the others, and expert `nowhere` or 7
    for (int t = 0; t < n_tok; ++t)
        ids.insert(ids.end(), {0, 8 + t % (n_expert - 8), t % 2 ? nowhere : 7});
    const Floats x = make_floats((size_t) (n_tok * kWidth), [&] { return normal(rng); });
    std::vector<unsigned long long> addresses;
    for (const strata::prefill::ExpertPlace& p : places)
        addresses.push_back((unsigned long long) p.at);
    std::uniform_real_distribution<float> uniform(0.1f, 1.0f);
    const Floats weights = make_floats(ids.size(), [&] { return uniform(rng); });
    const Floats in_step =
        add_up_entries(run_step_kernel(L, ids, n_tok, per_token, addresses, x), ids, nowhere, weights);
    Floats rows;
    for (int entry = 0; entry < n; ++entry) {
        const int e = ids[(size_t) entry];
        if (e == nowhere) {
            rows.insert(rows.end(), (size_t) kWidth, 0.0f);
            continue;
        }
        const float* const row = &x[(size_t) (entry / per_token * kWidth)];
        std::vector<double> inner = multiply_exactly(up[(size_t) e], {row, row + kWidth});
        for (double& v : inner)
            v = v > 0 ? std::pow(kLimit * std::tanh(v / kLimit), 2) : 0.0;
        for (double v : multiply_exactly(down[(size_t) e], inner))
            rows.push_back((float) v);
    }
    const Floats want = add_up_entries(rows, ids, nowhere, weights);
    const double limit = 1.5 * get_error(in_step, want);
    strata::prefill::StagedReluExperts experts;
    std::string err;
    check(experts.init({L}, n_tok, per_token, n_expert, true, err), name + ": buffers " + err);
    cudaStream_t stream = nullptr;
    check_gpu(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    for (const char* which : {"", ", again"}) {
        float* const out = gpu.add(Floats((size_t) n_tok * kWidth, -1.0f));
        const float *const inputs = gpu.add(x), *const entry_weights = gpu.add(weights);
        check_gpu(cudaStreamSynchronize(nullptr), "uploads");   // (or `stream` may read them before they arrive)
        experts.run(L, ids.data(), n_tok, per_token, places.data(), n_expert, inputs, entry_weights, out, stream);
        check_gpu(cudaStreamSynchronize(stream), "StagedReluExperts");
        check_close(download(out, (size_t) n_tok * kWidth), want, limit, name + which);
    }
    check_gpu(cudaStreamDestroy(stream), "stream");
    for (void* p : locked)
        check_gpu(cudaFreeHost(p), "cudaFreeHost");
}

/// Gets what native_expert_grouped computes for the entries `ids`, `k` a token, whose experts are at `addresses` (0:
/// nowhere; its rows stay -1).
Floats run_step_kernel(const k::NativeExpertLayout& L, const std::vector<int32_t>& ids, int n_tok, int per_token,
                       const std::vector<unsigned long long>& addresses, const Floats& x) {
    Uploads gpu;
    const size_t n = ids.size();
    const std::vector<int32_t> room(n + 1);
    const std::vector<k::ExpertTile> tiles((size_t) k::count_most_tiles((int64_t) n, (int64_t) addresses.size()));
    const k::ExpertGroups groups{gpu.add(std::vector<unsigned long long>(n)), gpu.add(room), gpu.add(room),
                                 gpu.add(room), gpu.add(room), gpu.add(tiles), gpu.add(room)};
    k::group_experts(gpu.add(ids), (int) n, per_token, gpu.add(addresses), (int) addresses.size(), groups, nullptr);
    void* const x_q8_1 = gpu.add(std::vector<uint8_t>((size_t) (n_tok * kWidth / 32) * sizeof(Q81Block)));
    k::quantize_q8_1_rows(gpu.add(x), n_tok, kWidth, x_q8_1, nullptr);
    void* const scratch = gpu.add(std::vector<uint8_t>(k::native_expert_scratch_bytes((int64_t) n, kInner)));
    float* const out = gpu.add(Floats(n * (size_t) kWidth, -1.0f));
    k::native_expert_grouped(L, groups.expert, groups.start, groups.count, groups.entry, groups.token,
                             (int64_t) std::min(n, addresses.size()), (int64_t) n, x_q8_1, scratch, out, nullptr);
    return download(out, n * (size_t) kWidth);
}

Floats add_up_entries(const Floats& rows, const std::vector<int32_t>& ids, int nowhere, const Floats& weights) {
    constexpr size_t per_token = 3, width = (size_t) kWidth;
    Floats sums(ids.size() / per_token * width);
    for (size_t entry = 0; entry < ids.size(); ++entry)
        for (size_t i = 0; ids[entry] != nowhere && i < width; ++i)
            sums[entry / per_token * width + i] += weights[entry] * rows[entry * width + i];
    return sums;
}

Floats unpack(int type, const uint8_t* weights, int64_t n) {
    Uploads gpu;
    float* const values = gpu.add(Floats((size_t) n));
    k::iq_dequant_f32(type, weights, n, values, nullptr);
    return download(values, (size_t) n);
}

std::vector<double> multiply_exactly(const Floats& weights, const std::vector<double>& x) {
    std::vector<double> y(weights.size() / x.size());
    for (size_t r = 0; r < y.size(); ++r)
        for (size_t i = 0; i < x.size(); ++i)
            y[r] += weights[r * x.size() + i] * x[i];
    return y;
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
    const Floats w = unpack(type, weights, rows * cols);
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
    test_prompt_kernel();
    test_staged_experts(kMxfp4, kMxfp4);
    test_staged_experts(IQ3_S, IQ3_XXS);
    return report("relu_expert_parity");
}
