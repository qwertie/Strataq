// src/models/common/kernels/cuda/cpu_lane.cu - see include/strata/models/common/kernels/cpu_lane_kernels.hpp.
#include "strata/models/common/kernels/cpu_lane_kernels.hpp"

#include "strata/common/kernels/dp4a.hpp"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

namespace strata::models {

namespace {
constexpr int kBlockTokens = 64;   ///< the tokens of a request that one block of lane_publish_kernel writes

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "error: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

/// Stores the request's head, then its number, after every earlier store of the block reached host memory.
__device__ void ring(const LaneSlot& s, int T, int k, int layer, int tag, uint32_t seq) {
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        s.head[0] = T;
        s.head[1] = k;
        s.head[2] = layer;
        s.head[3] = tag;
        __threadfence_system();
        *(volatile uint32_t*) s.seq = seq;
        __threadfence_system();
    }
}

/// Writes a request, each block its own tokens; one block alone also rings.
__global__ void lane_publish_kernel(LaneSlot s, const float* __restrict__ x, size_t ldx,
                                    const int32_t* __restrict__ ids, const int32_t* __restrict__ uids,
                                    const float* __restrict__ w, const int32_t* __restrict__ res,
                                    const int32_t* __restrict__ planned, const int32_t* __restrict__ n_planned,
                                    int n_expert, int T, int k, int dim, int layer, int tag, uint32_t seq) {
    __shared__ int miss[kBlockTokens];
    __shared__ bool in_plan[kMaxPlannedEntries];
    const int first = blockIdx.x * kBlockTokens, end = min(first + kBlockTokens, T);
    for (int t = threadIdx.x; t < kBlockTokens; t += blockDim.x) miss[t] = 0;
    if (planned != nullptr) {
        for (int i = threadIdx.x; i < T * k; i += blockDim.x) in_plan[i] = false;
        __syncthreads();
        for (int j = threadIdx.x; j < *n_planned; j += blockDim.x) in_plan[planned[j]] = true;
    }
    __syncthreads();
    for (int i = first * k + threadIdx.x; i < end * k; i += blockDim.x) {
        const int32_t e = ids[i];
        const int on_gpu = planned != nullptr ? in_plan[i] : res != nullptr && e >= 0 && e < n_expert && res[e] >= 0;
        s.ids[i] = e;
        s.uids[i] = uids != nullptr ? uids[i] : e;
        s.w[i] = w[i];
        s.gpu[i] = on_gpu;
        if (!on_gpu) miss[i / k - first] = 1;
    }
    __syncthreads();
    for (int t = first; t < end; ++t)
        if (miss[t - first])
            for (int c = threadIdx.x; c < dim; c += blockDim.x) s.x[(size_t) t * dim + c] = x[(size_t) t * ldx + c];
    if (gridDim.x == 1) ring(s, T, k, layer, tag, seq);
}

__global__ void lane_ring_kernel(LaneSlot s, int T, int k, int layer, int tag, uint32_t seq) {
    ring(s, T, k, layer, tag, seq);
}

/// Waits (thread 0 polls the host's memory) until the slot answers request `seq`.
__device__ void wait_answer(const LaneSlot& s, uint32_t seq) {
    if (threadIdx.x == 0) {
        while (*(volatile uint32_t*) s.done_seq < seq) strata_spin_pause();
        __threadfence_system();
    }
    __syncthreads();
}

__global__ void lane_wait_kernel(LaneSlot s, uint32_t seq) { wait_answer(s, seq); }

// one block (one poller: more slow the copies the engine makes meanwhile), 4 floats a thread at a time
__global__ void lane_wait_add_kernel(LaneSlot s, uint32_t seq, float* out, size_t ldo, int T, int dim) {
    wait_answer(s, seq);
    const int per = dim / 4;
    for (int i = threadIdx.x; i < T * per; i += blockDim.x) {
        const int t = i / per, c = (i % per) * 4;
        if (((volatile int32_t*) s.has)[t] == 0) continue;
        float4* o = (float4*) (out + (size_t) t * ldo + c);
        const float4 y = *(const float4*) (s.sum + (size_t) t * dim + c);
        float4 a = *o;
        a.x += y.x;
        a.y += y.y;
        a.z += y.z;
        a.w += y.w;
        *o = a;
    }
}
}  // namespace

void lane_publish(const LaneSlot& slot, const float* x, size_t ldx, const int32_t* ids, const int32_t* uids,
                  const float* w, const int32_t* res, int n_expert, int T, int k, int dim, int layer, int tag,
                  uint32_t seq, void* stream, const int32_t* planned, const int32_t* n_planned) {
    const int blocks = (T + kBlockTokens - 1) / kBlockTokens;
    if (planned != nullptr && (blocks > 1 || T * k > kMaxPlannedEntries)) {
        std::fprintf(stderr, "error: lane_publish: at most %d tokens and %d entries a request with a plan\n",
                     kBlockTokens, kMaxPlannedEntries);
        std::exit(1);
    }
    lane_publish_kernel<<<blocks, 1024, 0, (cudaStream_t) stream>>>(slot, x, ldx, ids, uids, w, res, planned, n_planned,
                                                                     n_expert, T, k, dim, layer, tag, seq);
    check("lane_publish");
    if (blocks > 1)
        lane_ring(slot, T, k, layer, tag, seq, stream);
}

void lane_ring(const LaneSlot& slot, int T, int k, int layer, int tag, uint32_t seq, void* stream) {
    lane_ring_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(slot, T, k, layer, tag, seq);
    check("lane_ring");
}

void lane_wait(const LaneSlot& slot, uint32_t seq, void* stream) {
    lane_wait_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(slot, seq);
    check("lane_wait");
}

void lane_wait_add(const LaneSlot& slot, uint32_t seq, float* out, size_t ldo, int T, int dim, void* stream) {
    lane_wait_add_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(slot, seq, out, ldo, T, dim);
    check("lane_wait_add");
}

}  // namespace strata::models
