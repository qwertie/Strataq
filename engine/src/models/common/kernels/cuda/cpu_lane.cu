// src/models/common/kernels/cuda/cpu_lane.cu - see include/strata/models/common/kernels/cpu_lane_kernels.hpp.
#include "strata/models/common/kernels/cpu_lane_kernels.hpp"

#include "strata/common/kernels/dp4a.hpp"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

namespace strata::models {

namespace {
constexpr int kBlockTokens = 64;   ///< the tokens of a request that one block of lane_publish_kernel writes
constexpr int kMarks = 1024;       ///< the tokens whose sums lane_wait_add_kernel adds at a time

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
        if (s.helpers > 0)
            *(volatile uint32_t*) s.asked = seq;
        __threadfence_system();
    }
}

/// Copies the rows [first, end), of `per` elements each, that `wanted` marks (at their numbers).
__device__ void copy_rows(uint4* to, const uint4* from, const int* wanted, int first, int end, int per) {
    for (int i = first * per + threadIdx.x; i < end * per; i += blockDim.x)
        if (wanted[i / per]) to[i] = from[i];
}

/// Writes a request, each block its own tokens; one block alone also rings.
__global__ void lane_publish_kernel(LaneSlot s, const float* __restrict__ x, size_t ldx,
                                    const int32_t* __restrict__ ids, const int32_t* __restrict__ uids,
                                    const float* __restrict__ w, const int32_t* __restrict__ res,
                                    const int32_t* __restrict__ planned, const int32_t* __restrict__ n_planned,
                                    int n_expert, int T, int k, int dim, int layer, int tag, uint32_t seq,
                                    const uint4* __restrict__ x_q8, int q8_row) {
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
    if (s.helpers > 0) copy_rows((uint4*) s.x_q8, x_q8, miss - first, first, end, q8_row);
    if (gridDim.x == 1) ring(s, T, k, layer, tag, seq);
}

__global__ void lane_ring_kernel(LaneSlot s, int T, int k, int layer, int tag, uint32_t seq) {
    ring(s, T, k, layer, tag, seq);
}

/// Waits (thread 0 polls the host's memory) until `number` has reached `seq`.
__device__ void wait_number(const uint32_t* number, uint32_t seq) {
    if (threadIdx.x == 0) {
        while (*(volatile const uint32_t*) number < seq) strata_spin_pause();
        __threadfence_system();
    }
    __syncthreads();
}

/// Waits until the host's part of the slot answers request `seq`.
__device__ void wait_answer(const LaneSlot& s, uint32_t seq) { wait_number(s.done_seq, seq); }

/// Adds the sums `sum` of the tokens that `has` marks to their rows of `out`, 4 floats a thread at a time.  `marks`:
/// room for kMarks tokens in shared memory, so that each mark crosses PCIe once: reading 4,096 of them takes an RTX
/// 3080 70 us, longer than all the rest.
__device__ void add_sums(const int32_t* has, const float* sum, float* out, size_t ldo, int T, int dim, int* marks) {
    const int per = dim / 4;
    for (int first = 0; first < T; first += kMarks) {
        const int n = min(T - first, kMarks);
        __syncthreads();
        for (int t = threadIdx.x; t < n; t += blockDim.x) marks[t] = ((volatile const int32_t*) has)[first + t];
        __syncthreads();
        for (int i = threadIdx.x; i < n * per; i += blockDim.x) {
            if (marks[i / per] == 0) continue;
            const int t = first + i / per, c = (i % per) * 4;
            float4* o = (float4*) (out + (size_t) t * ldo + c);
            const float4 y = *(const float4*) (sum + (size_t) t * dim + c);
            float4 a = *o;
            a.x += y.x;
            a.y += y.y;
            a.z += y.z;
            a.w += y.w;
            *o = a;
        }
    }
}

// (one block: its first thread alone polls)
__global__ void lane_take_kernel(LaneSlot s, uint32_t seq, const int32_t* __restrict__ res, int n_expert, int T, int k,
                                 int32_t* __restrict__ ids, float* __restrict__ w, uint4* __restrict__ x_q8,
                                 int q8_row) {
    __shared__ int wanted[kBlockTokens];
    for (int t = threadIdx.x; t < kBlockTokens; t += blockDim.x) wanted[t] = 0;
    wait_number(s.asked, seq);
    for (int i = threadIdx.x; i < T * k; i += blockDim.x) {
        const int32_t e = ((volatile int32_t*) s.ids)[i];
        const bool has = e >= 0 && e < n_expert && res[e] >= 0;
        ids[i] = has ? e : -1;
        w[i] = ((volatile float*) s.w)[i];
        if (has) wanted[i / k] = 1;
    }
    __syncthreads();
    copy_rows(x_q8, (const uint4*) s.x_q8, wanted, 0, T, q8_row);
}

__global__ void lane_help_kernel(LaneSlot s, int helper, uint32_t seq, const int32_t* __restrict__ ids,
                                 const float* __restrict__ w, const float* __restrict__ rows, int T, int k, int dim) {
    const int per = dim / 4;
    int32_t* const has = s.helper_has + (size_t) helper * s.most_tokens;
    float4* const sum = (float4*) (s.helper_sum + (size_t) helper * s.most_tokens * dim);
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        int any = 0;
        for (int j = 0; j < k; ++j) any |= ids[t * k + j] >= 0;
        ((volatile int32_t*) has)[t] = any;
    }
    for (int i = threadIdx.x; i < T * per; i += blockDim.x) {
        const int t = i / per, c = i % per;
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        bool any = false;
        for (int e = t * k; e < (t + 1) * k; ++e) {
            if (ids[e] < 0) continue;
            const float4 y = ((const float4*) rows)[(size_t) e * per + c];
            a.x = fmaf(w[e], y.x, a.x);
            a.y = fmaf(w[e], y.y, a.y);
            a.z = fmaf(w[e], y.z, a.z);
            a.w = fmaf(w[e], y.w, a.w);
            any = true;
        }
        if (any) sum[i] = a;
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile uint32_t*) (s.helped + helper * LaneSlot::kHelpedStride) = seq;
        __threadfence_system();
    }
}

__global__ void lane_wait_kernel(LaneSlot s, uint32_t seq) { wait_answer(s, seq); }

// one block (one poller: more slow the copies the engine makes meanwhile), 4 floats a thread at a time
__global__ void lane_wait_add_kernel(LaneSlot s, uint32_t seq, float* out, size_t ldo, int T, int dim) {
    __shared__ int marks[kMarks];
    wait_answer(s, seq);
    add_sums(s.has, s.sum, out, ldo, T, dim, marks);
    for (int h = 0; h < s.helpers; ++h) {
        __syncthreads();
        wait_number(s.helped + h * LaneSlot::kHelpedStride, seq);
        add_sums(s.helper_has + (size_t) h * s.most_tokens, s.helper_sum + (size_t) h * s.most_tokens * dim, out, ldo,
                 T, dim, marks);
    }
}

/// Gets the elements of a row of `dim` values as q8_1 blocks, for copy_rows.
int get_q8_row(int dim) { return (int) (LaneSlot::get_q8_row_bytes(dim) / sizeof(uint4)); }
}  // namespace

void lane_publish(const LaneSlot& slot, const float* x, size_t ldx, const int32_t* ids, const int32_t* uids,
                  const float* w, const int32_t* res, int n_expert, int T, int k, int dim, int layer, int tag,
                  uint32_t seq, void* stream, const int32_t* planned, const int32_t* n_planned, const void* x_q8) {
    const int blocks = (T + kBlockTokens - 1) / kBlockTokens;
    if (planned != nullptr && (blocks > 1 || T * k > kMaxPlannedEntries)) {
        std::fprintf(stderr, "error: lane_publish: at most %d tokens and %d entries a request with a plan\n",
                     kBlockTokens, kMaxPlannedEntries);
        std::exit(1);
    }
    lane_publish_kernel<<<blocks, 1024, 0, (cudaStream_t) stream>>>(slot, x, ldx, ids, uids, w, res, planned, n_planned,
                                                                     n_expert, T, k, dim, layer, tag, seq,
                                                                     (const uint4*) x_q8, get_q8_row(dim));
    check("lane_publish");
    if (blocks > 1)
        lane_ring(slot, T, k, layer, tag, seq, stream);
}

void lane_ring(const LaneSlot& slot, int T, int k, int layer, int tag, uint32_t seq, void* stream) {
    lane_ring_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(slot, T, k, layer, tag, seq);
    check("lane_ring");
}

void lane_take(const LaneSlot& slot, uint32_t seq, const int32_t* res, int n_expert, int T, int k, int dim,
               int32_t* ids, float* w, void* x_q8, void* stream) {
    if (T > kBlockTokens) {
        std::fprintf(stderr, "error: lane_take: at most %d tokens a request\n", kBlockTokens);
        std::exit(1);
    }
    lane_take_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(slot, seq, res, n_expert, T, k, ids, w, (uint4*) x_q8,
                                                                 get_q8_row(dim));
    check("lane_take");
}

void lane_help(const LaneSlot& slot, int helper, uint32_t seq, const int32_t* ids, const float* w, const float* rows,
               int T, int k, int dim, void* stream) {
    lane_help_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(slot, helper, seq, ids, w, rows, T, k, dim);
    check("lane_help");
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
