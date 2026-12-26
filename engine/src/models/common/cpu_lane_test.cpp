// src/models/common/cpu_lane_test.cpp - the CPU-expert lane end to end on the GPU (no model): a kernel publishes a
// layer's routing, the lane answers it on the host with rows the test knows, and lane_wait_add adds them to the
// output, over more requests than the mailbox has slots and repeated windows with the same request numbers.  The
// second window gives the GPU's own plan instead, which also lists experts the GPU reads from host memory.  Then the
// same with a prompt's long requests, which take no plan.
#include "strata/models/common/cpu_lane.hpp"
#include "strata/models/common/kernels/cpu_lane_kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {
constexpr int kK = 4, kDim = 64, kExperts = 16, kRequests = 7;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

/// Gets whether the GPU holds expert e in this test (the even ones).
bool resident(int e) { return e % 2 == 0; }

/// Gets whether the second window's plan has the GPU read expert e from host memory.
bool hosted(int e) { return e % 4 == 1; }

/// Gets the CPU's row of expert e for request `seq` at an input value x.
float cpu_row(uint32_t seq, int e, float x) { return x * (float) (e + 1) + (float) seq; }
/// Runs `windows` windows of requests of T tokens; gets the wrong values.
int run(int T, int windows) {
    using namespace strata::models;
    std::string err;
    LaneMailbox box;
    if (!box.init(3, T, kK, kDim, true, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        std::exit(1);
    }
    CpuExpertLane lane;
    const int box_id = lane.add(&box);
    lane.start([](const LaneRequest& r, LaneAnswer& a) {
        for (int i = 0; i < r.tokens * r.k; ++i) {
            if (r.gpu[i]) continue;
            const int t = i / r.k;
            for (int c = 0; c < r.dim; ++c)
                r.rows[(size_t) i * r.dim + c] = cpu_row(r.seq, r.ids[i], r.x[t * r.dim + c]);
            a.add(t, r.rows + (size_t) i * r.dim, r.w[i]);
        }
    });
    std::vector<int32_t> res(kExperts), ids(T * kK);
    std::vector<float> x(T * kDim), w(T * kK), out(T * kDim);
    const std::vector<float> one(T * kDim, 1.0f);
    for (int e = 0; e < kExperts; ++e) res[e] = resident(e) ? e : -1;
    std::vector<int32_t> planned;   // (the count, then the entries the GPU computes)
    int32_t *d_res, *d_ids, *d_planned;
    float *d_x, *d_w, *d_out;
    check(cudaMalloc(&d_res, sizeof(int32_t) * kExperts), "malloc");
    check(cudaMalloc(&d_ids, sizeof(int32_t) * T * kK), "malloc");
    check(cudaMalloc(&d_planned, sizeof(int32_t) * (T * kK + 1)), "malloc");
    check(cudaMalloc(&d_x, sizeof(float) * T * kDim), "malloc");
    check(cudaMalloc(&d_w, sizeof(float) * T * kK), "malloc");
    check(cudaMalloc(&d_out, sizeof(float) * T * kDim), "malloc");
    check(cudaMemcpy(d_res, res.data(), sizeof(int32_t) * kExperts, cudaMemcpyHostToDevice), "copy");
    cudaStream_t st;
    check(cudaStreamCreate(&st), "stream");
    int bad = 0;
    for (int request = 0; request < windows * kRequests; ++request) {
        const uint32_t seq = (uint32_t) (request % kRequests + 1);
        if (seq == 1)
            lane.restart(box_id);
        for (int i = 0; i < T * kK; ++i) {
            ids[i] = (int) (seq * 7 + i * 5 + request) % kExperts;
            w[i] = 0.1f * (float) (i + 1);
        }
        for (int i = 0; i < T * kDim; ++i)
            x[i] = 0.01f * (float) (i + request);
        check(cudaMemcpy(d_ids, ids.data(), sizeof(int32_t) * T * kK, cudaMemcpyHostToDevice), "copy");
        check(cudaMemcpy(d_w, w.data(), sizeof(float) * T * kK, cudaMemcpyHostToDevice), "copy");
        check(cudaMemcpy(d_x, x.data(), sizeof(float) * T * kDim, cudaMemcpyHostToDevice), "copy");
        check(cudaMemcpy(d_out, one.data(), sizeof(float) * T * kDim, cudaMemcpyHostToDevice), "copy");
        const bool with_host = request >= kRequests;
        planned.assign(1, 0);
        for (int i = 0; i < T * kK; ++i)
            if (resident(ids[i]) || hosted(ids[i]))
                planned.push_back(i);
        planned[0] = (int32_t) planned.size() - 1;
        check(cudaMemcpy(d_planned, planned.data(), sizeof(int32_t) * planned.size(), cudaMemcpyHostToDevice), "copy");
        const LaneSlot slot = box.device(seq);
        lane_publish(slot, d_x, kDim, d_ids, nullptr, d_w, d_res, kExperts, T, kK, kDim, 5, 0, seq, st,
                     with_host ? d_planned + 1 : nullptr, with_host ? d_planned : nullptr);
        lane_wait_add(slot, seq, d_out, kDim, T, kDim, st);
        check(cudaStreamSynchronize(st), "sync");
        check(cudaMemcpy(out.data(), d_out, sizeof(float) * T * kDim, cudaMemcpyDeviceToHost), "copy");
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < kDim; ++c) {
                double want = 1.0;
                for (int j = 0; j < kK; ++j)
                    if (!resident(ids[t * kK + j]) && !(with_host && hosted(ids[t * kK + j])))
                        want += (double) w[t * kK + j] * cpu_row(seq, ids[t * kK + j], x[t * kDim + c]);
                bad += std::fabs(out[t * kDim + c] - want) > 1e-4 * std::fabs(want);
            }
    }
    lane.stop();
    std::printf("%d wrong values in %d requests of %d tokens, %d windows\n", bad, windows * kRequests, T, windows);
    return bad;
}
}  // namespace

int main() {
    const int bad = run(3, 2) + run(150, 1);
    std::printf("cpu_lane_test: %s\n", bad == 0 ? "ok" : "FAILED");
    return bad == 0 ? 0 : 1;
}
