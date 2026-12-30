// src/models/qwen38/lent_window_test.cpp - LentWindow end to end without a model: a window's requests go out through
// the CPU lane's mailbox, the last GPU computes the experts that it holds (random Q6_K and Q8_0 ones), and the sums the
// first GPU adds must be bitwise those that it computes from the same experts itself.  Some experts are in both GPUs'
// pools, whose results must be added once.  Needs two GPUs, as two graphs that wait for each other must not share one;
// with fewer it checks nothing.
#include "strata/base/gpu/device.hpp"
#include "strata/common/kernels/cpu/expert_layout.hpp"
#include "strata/common/kernels/iq_kernels.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/models/common/cpu_lane.hpp"
#include "strata/models/common/kernels/cpu_lane_kernels.hpp"
#include "strata/models/qwen38/lent_window.hpp"
#include "../../../tests/random_blocks.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {
constexpr int kLayers = 4, kExperts = 16, kK = 8, kDim = 2048, kFf = 512, kMostRows = 8;
constexpr int kTypes[kLayers] = {8, 14, 14, 14};

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

/// Copies `values` to new memory of the current GPU.
template <class T> T* upload(const std::vector<T>& values) {
    T* p = nullptr;
    check(cudaMalloc((void**) &p, values.size() * sizeof(T)), "malloc");
    check(cudaMemcpy(p, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    check(cudaStreamSynchronize(nullptr), "upload");
    return p;
}

/// Has the process use a pack of these experts.
void load_layout() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "strataq-lent-window-test";
    std::filesystem::create_directories(dir);
    std::ofstream file(dir / "native_experts.txt");
    file << "# strata native experts v3: test\n";
    size_t offset = 0;
    for (int l = 0; l < kLayers; ++l) {
        const size_t bytes = strata::kernels::native_expert_layout(kTypes[l], kTypes[l], kDim, kFf).bytes;
        file << l << ' ' << kTypes[l] << ' ' << kTypes[l] << ' ' << offset << ' ' << bytes << " 0 0 0\n";
        offset += bytes * kExperts;
    }
    file.close();
    std::string err;
    if (!strata::kernels::cpu::expert_layout_load(dir.string(), kLayers, kExperts, kDim, kFf, err)) {
        std::fprintf(stderr, "the test's pack: %s\n", err.c_str());
        std::exit(1);
    }
}

/// Gets the weighted sums of the entries of `ids` that `is_lent` tells, computed on the current GPU: each entry a group
/// of its own.
template <class IsLent>
std::vector<float> compute(int type, const std::vector<int32_t>& ids, const std::vector<float>& w, const float* x,
                           int rows, const std::vector<uint8_t*>& blobs, IsLent is_lent, cudaStream_t stream) {
    using namespace strata::kernels;
    const int64_t n = rows * kK;
    std::vector<unsigned long long> at;
    std::vector<int32_t> start{0}, entry, token;
    for (int i = 0; i < n; ++i)
        if (is_lent(ids[(size_t) i])) {
            at.push_back((unsigned long long) blobs[(size_t) ids[(size_t) i]]);
            entry.push_back(i);
            token.push_back(i / kK);
            start.push_back((int32_t) entry.size());
        }
    std::vector<float> sums((size_t) rows * kDim), parts((size_t) n * kDim);
    if (at.empty())
        return sums;
    const std::vector<int32_t> count{(int32_t) at.size()};
    uint8_t* const q8 = upload(std::vector<uint8_t>((size_t) rows * (kDim / 32) * 36));
    uint8_t* const scratch = upload(std::vector<uint8_t>(native_expert_scratch_bytes(n, kFf)));
    float* const out = upload(parts);
    quantize_q8_1_rows(x, rows, kDim, q8, stream);
    native_expert_grouped(native_expert_layout(type, type, kDim, kFf), upload(at), upload(start), upload(count),
                          upload(entry), upload(token), n, n, q8, scratch, out, stream);
    check(cudaStreamSynchronize(stream), "experts");
    check(cudaMemcpy(parts.data(), out, parts.size() * sizeof(float), cudaMemcpyDeviceToHost), "download");
    for (const int32_t i : entry)
        for (int c = 0; c < kDim; ++c) {
            float& sum = sums[(size_t) (i / kK) * kDim + (size_t) c];
            sum = std::fma(w[(size_t) i], parts[(size_t) i * kDim + (size_t) c], sum);
        }
    return sums;
}
}  // namespace

int main() {
    using namespace strata::models;
    const int gpus = strata::core::device_count();
    if (gpus < 2) {
        std::printf("lent_window_test: skipped, as it needs two GPUs\n");
        return 0;
    }
    load_layout();
    std::string err;
    LaneMailbox box;
    strata::qwen38::LentWindow lent;
    if (!box.init(2, kMostRows, kK, kDim, true, err, 1) || !lent.init(gpus - 1, kMostRows, kK, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    lent.set_mailbox(box, 0);
    CpuExpertLane lane;   // (it finds nothing to compute)
    const int box_id = lane.add(&box);
    lane.start([](const LaneRequest&, LaneAnswer&) {});

    std::mt19937 rng(1);
    std::vector<std::vector<uint8_t*>> here(kLayers), there(kLayers);   // each expert on the first GPU and the lender
    for (int l = 0; l < kLayers; ++l)
        for (int e = 0; e < kExperts; ++e) {
            std::vector<uint8_t> blob = random_blocks::make_rows(kTypes[l], 2 * kFf, kDim, rng);
            const std::vector<uint8_t> down = random_blocks::make_rows(kTypes[l], kDim, kFf, rng);
            blob.insert(blob.end(), down.begin(), down.end());
            here[(size_t) l].push_back(upload(blob));
            check(cudaSetDevice(gpus - 1), "device");
            there[(size_t) l].push_back(upload(blob));
            check(cudaSetDevice(0), "device");
        }
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::uniform_int_distribution<int32_t> expert(0, kExperts - 1);
    int bad = 0, lent_entries = 0, on_both = 0;
    for (int window = 0; window < 12; ++window) {
        const int rows = window % 3 == 0 ? 1 : window % 3 == 1 ? 3 : kMostRows;
        const int keep = window % 4;   // (the lender's experts change between windows; none in the first)
        const auto is_in_lender = [&](int32_t e) { return keep > 0 && e % (keep + 1) == 0; };
        const auto is_in_main = [&](int32_t e) { return e % 5 == window % 5; };
        const auto is_lent = [&](int32_t e) { return is_in_lender(e) && !is_in_main(e); };
        std::vector<int32_t> main_pool((size_t) (kLayers * kExperts), strata::core::kNotResident);
        std::vector<int32_t> lender_pool = main_pool;
        for (int i = 0; i < kLayers * kExperts; ++i) {
            if (is_in_main(i % kExperts))
                main_pool[(size_t) i] = i;
            if (is_in_lender(i % kExperts))
                lender_pool[(size_t) i] = i;
        }
        const strata::qwen38::ExpertShares shares = strata::qwen38::share_experts(main_pool, {&lender_pool});
        std::vector<const uint8_t*> at(shares.lent[0].size());
        for (size_t i = 0; i < at.size(); ++i)
            if (shares.lent[0][i] != strata::core::kNotResident)
                at[i] = there[i / kExperts][i % kExperts];
        lane.restart(box_id);
        if (!lent.set_addresses(std::move(at), err) || !lent.launch(rows, err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }
        for (int l = 0; l < kLayers; ++l) {
            std::vector<int32_t> ids((size_t) (rows * kK));
            std::vector<float> w(ids.size()), x((size_t) rows * kDim), got(x.size());
            for (int32_t& id : ids) {
                id = expert(rng);
                lent_entries += is_lent(id);
                on_both += is_in_lender(id) && is_in_main(id);
            }
            for (float& v : w)
                v = std::fabs(normal(rng));
            for (float& v : x)
                v = normal(rng);
            const float* const d_x = upload(x);
            const auto first = shares.main.begin() + l * kExperts;
            const std::vector<int32_t> slots(first, first + kExperts);
            // the first GPU's own part, to which the window adds the lender's
            const std::vector<float> own = compute(kTypes[l], ids, w, d_x, rows, here[(size_t) l],
                                                   [&](int32_t e) { return slots[(size_t) e] >= 0; }, stream);
            float* const out = upload(own);
            uint8_t* const x_q8 = upload(std::vector<uint8_t>((size_t) rows * LaneSlot::get_q8_row_bytes(kDim)));
            strata::kernels::quantize_q8_1_rows(d_x, rows, kDim, x_q8, stream);
            const LaneSlot slot = box.device((uint32_t) l + 1);
            lane_publish(slot, d_x, kDim, upload(ids), nullptr, upload(w), upload(slots), kExperts, rows, kK, kDim, l,
                         0, (uint32_t) l + 1, stream, nullptr, nullptr, x_q8);
            lane_wait_add(slot, (uint32_t) l + 1, out, kDim, rows, kDim, stream);
            check(cudaStreamSynchronize(stream), "window");
            check(cudaMemcpy(got.data(), out, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "download");
            std::vector<float> want = compute(kTypes[l], ids, w, d_x, rows, here[(size_t) l], is_in_main, stream);
            const std::vector<float> lent_part =
                compute(kTypes[l], ids, w, d_x, rows, here[(size_t) l], is_lent, stream);
            for (size_t i = 0; i < got.size(); ++i) {
                want[i] += lent_part[i];
                bad += std::memcmp(&got[i], &want[i], sizeof(float)) != 0 && !(got[i] == 0.0f && want[i] == 0.0f);
            }
        }
    }
    lane.stop();
    const bool ok = bad == 0 && lent_entries > 0 && on_both > 0;
    std::printf("lent_window_test: %d lent entries, %d of experts on both GPUs, %d wrong values: %s\n", lent_entries,
                on_both, bad, ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}
