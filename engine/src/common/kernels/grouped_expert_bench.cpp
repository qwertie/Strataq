// src/common/kernels/grouped_expert_bench.cpp - native_expert_grouped timed on the shapes of a decode step
//
//     grouped_expert_bench [--formats q6,q8,q6q8,mx] [--rows 1,2,3,4,8] [--grid N] [--iters N] [--from ram]
//
// q6, q8 and q6q8 are Qwen4-35B-A3B's experts (2048 x 512, 8 a row: Q6_K, Q8_0, and Q6_K with a Q8_0 down matrix),
// mx is Mistral 5 Nano's (MXFP4, 768 x 4096, 10 a row, no gate).  A step of a few rows has about as many experts as
// Shape::experts says.  The weights are random and every call reads others than the calls before it, over more memory
// than any cache holds, so they come from the card's memory as in the engine, or over PCIe (`--from ram`).
//
// Prints microseconds for the whole call, for its gate/up half (with the activation) and its down half, the weights'
// GB/s and a hash of the outputs: two builds with the same hash computed the same bits.  It uses only what
// Basalt-Ampere's iq_kernels.hpp has too, so it can time both.
#include "strata/common/kernels/iq_kernels.hpp"
#include "../../../tests/random_blocks.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace k = strata::kernels;

struct Shape {
    const char* name;
    int gu_type, d_type;
    int64_t n_embd, n_ff;
    int per_row;             // experts a row uses
    float relu_limit;        // above 0: no gate
    std::map<int, int> experts;   // different experts in a step of so many rows
};

const std::vector<Shape> kShapes = {
    {"q6", 14, 14, 2048, 512, 8, 0.0f, {{1, 8}, {2, 14}, {3, 19}, {4, 23}, {6, 30}, {8, 35}}},
    {"q8", 8, 8, 2048, 512, 8, 0.0f, {{1, 8}, {2, 14}, {3, 19}, {4, 23}, {6, 30}, {8, 35}}},
    {"q6q8", 14, 8, 2048, 512, 8, 0.0f, {{1, 8}, {2, 14}, {3, 19}, {4, 23}, {6, 30}, {8, 35}}},
    {"mx", 39, 39, 768, 4096, 10, 16.0f, {{1, 10}, {2, 18}, {3, 25}, {4, 32}, {6, 44}, {8, 55}}},
};
constexpr size_t kColdBytes = (size_t) 400 << 20;
constexpr int kRounds = 5;

struct Options {
    std::string formats = "q6,q8,q6q8,mx", rows = "1,2,3,4,8";
    int64_t grid = 0;
    int iters = 100;
    bool from_ram = false;
};

/// Which entries of a step go to which expert.
struct Plan {
    std::vector<int32_t> start = {0}, token;
};

void check(cudaError_t e, const char* what);
std::vector<std::string> split(const std::string& list);
void run_shape(const Shape& shape, const Options& o, cudaStream_t stream);
int get_experts(const Shape& shape, int rows);
Plan make_plan(int rows, int experts, int entries);
template<typename T> T* upload(const std::vector<T>& v);
uint64_t get_hash(const float* device, size_t n);

}  // namespace

int main(int argc, char** argv) {
    Options o;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string name = argv[i], value = argv[i + 1];
        if (name == "--formats") o.formats = value;
        else if (name == "--rows") o.rows = value;
        else if (name == "--grid") o.grid = std::atoi(value.c_str());
        else if (name == "--iters") o.iters = std::atoi(value.c_str());
        else if (name == "--from") o.from_ram = value == "ram";
        else { std::fprintf(stderr, "unknown option %s\n", name.c_str()); return 2; }
    }
    cudaDeviceProp card;
    if (cudaGetDeviceProperties(&card, 0) != cudaSuccess) {
        std::printf("no GPU\n");
        return 77;
    }
    std::printf("%s\n", card.name);
    cudaStream_t stream;
    check(cudaStreamCreate(&stream), "stream");
    for (const std::string& name : split(o.formats))
        for (const Shape& shape : kShapes)
            if (name == shape.name)
                run_shape(shape, o, stream);
    return 0;
}

namespace {

void run_shape(const Shape& shape, const Options& o, cudaStream_t stream) {
    const k::NativeExpertLayout L = shape.relu_limit > 0.0f
        ? k::native_relu_expert_layout(shape.gu_type, shape.d_type, shape.n_embd, shape.n_ff, shape.relu_limit)
        : k::native_expert_layout(shape.gu_type, shape.d_type, shape.n_embd, shape.n_ff);
    std::mt19937 rng(7);
    // a few different experts, copied to fill the memory
    int most = 0;   // experts in a call
    for (const std::string& rows : split(o.rows))
        most = std::max(most, get_experts(shape, std::atoi(rows.c_str())));
    const int n_blobs = std::max((int) (kColdBytes / L.bytes), most);
    uint8_t* blobs = nullptr;
    const size_t stride = (L.bytes + 255) / 256 * 256;
    const size_t bytes = stride * (size_t) n_blobs;
    check(o.from_ram ? cudaHostAlloc((void**) &blobs, bytes, cudaHostAllocMapped) : cudaMalloc((void**) &blobs, bytes),
          "experts");
    const int64_t gu_rows = shape.relu_limit > 0.0f ? shape.n_ff : 2 * shape.n_ff;
    constexpr int kDifferent = 8;
    for (int b = 0; b < n_blobs; ++b) {
        if (b >= kDifferent) {
            check(cudaMemcpy(blobs + stride * (size_t) b, blobs + stride * (size_t) (b % kDifferent), L.bytes,
                             cudaMemcpyDefault), "copy");
            continue;
        }
        std::vector<uint8_t> blob = random_blocks::make_rows(shape.gu_type, gu_rows, shape.n_embd, rng);
        const std::vector<uint8_t> down = random_blocks::make_rows(shape.d_type, shape.n_embd, shape.n_ff, rng);
        blob.insert(blob.end(), down.begin(), down.end());
        check(cudaMemcpy(blobs + stride * (size_t) b, blob.data(), blob.size(), cudaMemcpyDefault), "blob");
    }
    for (const std::string& text : split(o.rows)) {
        const int rows = std::atoi(text.c_str()), entries = rows * shape.per_row;
        const int experts = get_experts(shape, rows);
        const Plan plan = make_plan(rows, experts, entries);
        std::vector<float> x((size_t) (rows * shape.n_embd));
        std::normal_distribution<float> normal(0.0f, 1.0f);
        std::generate(x.begin(), x.end(), [&] { return normal(rng); });
        std::vector<int32_t> to((size_t) entries);
        for (int e = 0; e < entries; ++e)
            to[(size_t) e] = entries - 1 - e;
        const int n_plans = n_blobs / experts;
        std::vector<unsigned long long> at;
        for (int i = 0; i < n_plans * experts; ++i)
            at.push_back((unsigned long long) (blobs + stride * (size_t) i));

        float* const d_x = upload(x);
        int32_t* const d_start = upload(plan.start);
        int32_t* const d_token = upload(plan.token);
        int32_t* const d_to = upload(to);
        int32_t* const d_count = upload(std::vector<int32_t>{experts});
        unsigned long long* const d_at = upload(at);
        void* const x_q8 = upload(std::vector<uint8_t>((size_t) (rows * shape.n_embd / 32 * 36)));
        void* const scratch = upload(std::vector<uint8_t>(k::native_expert_scratch_bytes(entries, shape.n_ff)));
        float* const out = upload(std::vector<float>((size_t) (entries * shape.n_embd)));
        k::quantize_q8_1_rows(d_x, rows, shape.n_embd, x_q8, stream);

        const auto run = [&](int i) {
            k::native_expert_grouped(L, d_at + (size_t) (i % n_plans * experts), d_start, d_count, d_to, d_token,
                                     entries, entries, x_q8, scratch, out, stream, o.grid);
        };
        k::native_expert_set_mode(-1, 0);
        run(0);
        check(cudaStreamSynchronize(stream), "run");
        const uint64_t hash = get_hash(out, (size_t) (entries * shape.n_embd));
        cudaEvent_t from, till;
        check(cudaEventCreate(&from), "event");
        check(cudaEventCreate(&till), "event");
        std::vector<float> us[3];
        for (int round = 0; round < kRounds; ++round)
            for (int phase = 0; phase < 3; ++phase) {
                k::native_expert_set_mode(-1, phase);
                for (int i = 0; i < 10; ++i)
                    run(i);
                cudaEventRecord(from, stream);
                for (int i = 0; i < o.iters; ++i)
                    run(i);
                cudaEventRecord(till, stream);
                check(cudaEventSynchronize(till), "time");
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, from, till);
                us[phase].push_back(1000.0f * ms / (float) o.iters);
            }
        k::native_expert_set_mode(-1, 0);
        double t[3];
        for (int phase = 0; phase < 3; ++phase) {
            std::sort(us[phase].begin(), us[phase].end());
            t[phase] = us[phase][kRounds / 2];
        }
        const double gu_bytes = (double) L.down_off * experts, d_bytes = (double) (L.bytes - L.down_off) * experts;
        std::printf("%-5s rows %d, %2d experts, %2d entries: %7.1f us (%3.0f GB/s)  gate/up %7.1f (%3.0f)  down %7.1f "
                    "(%3.0f)  hash %016llx\n",
                    shape.name, rows, experts, entries, t[0], (gu_bytes + d_bytes) / t[0] / 1e3, t[1],
                    gu_bytes / t[1] / 1e3, t[2], d_bytes / t[2] / 1e3, (unsigned long long) hash);
        std::fflush(stdout);
        cudaEventDestroy(from);
        cudaEventDestroy(till);
        for (void* p : {(void*) d_x, (void*) d_start, (void*) d_token, (void*) d_to, (void*) d_count,
                        (void*) d_at, x_q8, scratch, (void*) out})
            cudaFree(p);
    }
    o.from_ram ? cudaFreeHost(blobs) : cudaFree(blobs);
}

int get_experts(const Shape& shape, int rows) {
    const auto found = shape.experts.find(rows);
    return found != shape.experts.end() ? found->second : std::max(1, rows * shape.per_row * 55 / 100);
}

/// Every expert gets an entry, and the first ones, the popular ones, most of the others.
Plan make_plan(int rows, int experts, int entries) {
    std::vector<int> count((size_t) experts, 1);
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    for (int left = entries - experts; left > 0;) {
        int& n = count[(size_t) std::min(experts - 1, (int) (uniform(rng) * uniform(rng) * experts))];
        if (n < rows) {
            ++n;
            --left;
        }
    }
    std::shuffle(count.begin(), count.end(), rng);
    Plan plan;
    for (int g = 0; g < experts; ++g) {
        std::vector<int32_t> tokens((size_t) rows);
        for (int t = 0; t < rows; ++t)
            tokens[(size_t) t] = t;
        std::shuffle(tokens.begin(), tokens.end(), rng);
        tokens.resize((size_t) count[(size_t) g]);
        std::sort(tokens.begin(), tokens.end());
        plan.token.insert(plan.token.end(), tokens.begin(), tokens.end());
        plan.start.push_back((int32_t) plan.token.size());
    }
    return plan;
}

template<typename T> T* upload(const std::vector<T>& v) {
    T* p = nullptr;
    check(cudaMalloc((void**) &p, v.size() * sizeof(T)), "memory");
    check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return p;
}

/// FNV-1a over the words.
uint64_t get_hash(const float* device, size_t n) {
    std::vector<uint32_t> v(n);
    check(cudaMemcpy(v.data(), device, n * sizeof(float), cudaMemcpyDeviceToHost), "download");
    uint64_t hash = 1469598103934665603ull;
    for (const uint32_t w : v)
        hash = (hash ^ w) * 1099511628211ull;
    return hash;
}

std::vector<std::string> split(const std::string& list) {
    std::vector<std::string> parts;
    std::stringstream in(list);
    for (std::string part; std::getline(in, part, ',');)
        parts.push_back(part);
    return parts;
}

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace
