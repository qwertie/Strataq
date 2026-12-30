// src/common/kernels/prefill/staged_relu_experts.cu - see
// include/strata/common/kernels/prefill/staged_relu_experts.hpp.
#include "strata/common/kernels/prefill/staged_relu_experts.hpp"

#if defined(STRATA_PREFILL_MMQ) && !defined(__HIPCC__)

#include "strata/base/gpu/pinned_ring.hpp"
#include "strata/base/gpu/runtime.hpp"
#include "strata/common/kernels/launch_check.hpp"
#include "strata/common/kernels/prefill/moe_mmq.hpp"
#include "strata/common/kernels/prefill/moe_mxfp4_i8.hpp"
#include "strata/common/kernels/relu_square.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <numeric>

namespace strata::prefill {
namespace {

using kernels::NativeExpertLayout;

constexpr int kMxfp4 = 39;                           // ggml's type id
constexpr int kStageExperts = mmq::kGatherGroupMax;  // that a staging buffer holds, whose products share a launch
constexpr int kStages = 4;                           // staging buffers: one's experts are computed, others fill
constexpr int kGroupEntries = 8192;                  // whose inner values and outputs there is room for

/// Entries that are computed together: a group of experts, or a part of one's entries.  An entry's place is its rank
/// when a call's entries are sorted by expert.
struct Group {
    bool staged;                 ///< its experts are copied into a staging buffer first
    std::vector<int> experts;
    std::vector<int32_t> start;  ///< per expert its first place in the group, then the group's size
    int place;                   ///< its first entry's
    int get_entries() const { return start.back(); }
};

struct Plan {
    std::vector<int> first_place;   ///< per expert; -1: not computed
    std::vector<Group> groups;
};

/// Groups the experts that `ids` name; those that need not be `staged` (a function of the expert) come first, so that
/// the copies get a head start.
template <class IsStaged>
Plan plan_groups(const int32_t* ids, int n, const ExpertPlace* places, int n_expert, IsStaged is_staged) {
    std::vector<int> count(n_expert);
    for (int i = 0; i < n; ++i)
        ++count[ids[i]];
    Plan plan{std::vector<int>(n_expert, -1), {}};
    int place = 0;
    const auto add = [&](int e, bool staged) {
        plan.first_place[e] = place;
        for (int left = count[e]; left > 0;) {
            std::vector<Group>& groups = plan.groups;
            const int now = std::min(left, kGroupEntries);
            if (groups.empty() || groups.back().staged != staged || groups.back().get_entries() + now > kGroupEntries ||
                (int) groups.back().experts.size() == (staged ? kStageExperts : kMostExperts))
                groups.push_back({staged, {}, {0}, place});
            groups.back().experts.push_back(e);
            groups.back().start.push_back(groups.back().get_entries() + now);
            place += now;
            left -= now;
        }
    };
    for (const bool staged : {false, true})
        for (int e = 0; e < n_expert; ++e)
            if (count[e] > 0 && places[e].at && is_staged(e) == staged)
                add(e, staged);
    return plan;
}

__global__ void activate_kernel(float* x, int64_t n, float limit) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        x[i] = kernels::get_relu_square(x[i], limit);
}

/// Adds the group's output rows, times their entries' weights, to their tokens' sums; a block a token.
__global__ void add_rows_kernel(const float* __restrict__ rows, const int32_t* __restrict__ all_places,
                                const float* __restrict__ all_weights, int k, int first, int entries, int width,
                                float* __restrict__ sums) {
    const size_t token = blockIdx.x;
    const int32_t* const places = all_places + token * k;
    const float* const weights = all_weights + token * k;
    const auto is_here = [&](int j) { return places[j] >= first && places[j] < first + entries; };
    bool any = false;
    for (int j = 0; j < k; ++j)
        any |= is_here(j);
    if (!any)
        return;
    for (int i = threadIdx.x; i < width / 4; i += blockDim.x) {
        float4& to = reinterpret_cast<float4*>(sums + token * width)[i];
        float4 sum = to;
        for (int j = 0; j < k; ++j) {
            if (!is_here(j))
                continue;
            const float4 v = reinterpret_cast<const float4*>(rows + (size_t) (places[j] - first) * width)[i];
            const float w = weights[j];
            sum = make_float4(fmaf(w, v.x, sum.x), fmaf(w, v.y, sum.y), fmaf(w, v.z, sum.z), fmaf(w, v.w, sum.w));
        }
        to = sum;
    }
}

/// Gets the bytes from one staged expert to the next: whole blocks of both matrices, and 16-byte aligned.
size_t get_stride(const NativeExpertLayout& l) {
    const size_t unit = std::lcm(std::lcm(mmq::matrix_bytes(l.gu_type, 1, 256), mmq::matrix_bytes(l.d_type, 1, 256)),
                                 (size_t) 16);
    return (l.bytes + unit - 1) / unit * unit;
}

/// Tells whether run_mxfp4_product takes both matrices, which reads them where they are; else MMQ needs a launch's
/// experts side by side.
bool is_read_in_place(const NativeExpertLayout& l) {
    return l.gu_type == kMxfp4 && l.d_type == kMxfp4 && takes_mxfp4_product(l.n_ff, l.n_embd) &&
           takes_mxfp4_product(l.n_embd, l.n_ff);
}

}  // namespace

struct StagedReluExperts::Buffers {
    size_t stage_bytes = 0;
    uint64_t gpu_bytes = 0;
    std::vector<void*> allocated;
    uint8_t* stage[kStages] = {};
    void* filled[kStages] = {};    ///< events: the copies from RAM into the stage are done
    void* computed[kStages] = {};  ///< the products that read the stage are done
    int next = 0;
    void* copies = nullptr;        ///< the stream of the copies from RAM
    void *x_q8 = nullptr, *inner_q8 = nullptr;   ///< a row a token, and a row an entry of a group
    float* rows = nullptr;                       ///< the group's outputs
    uint8_t* tables = nullptr;
    std::vector<uint8_t> host_tables;
    core::PinnedRing uploads;
    // for MMQ
    void* group_x_q8 = nullptr;
    float* inner = nullptr;
    int32_t* iota = nullptr;
    std::unique_ptr<mmq::Context> context;

    ~Buffers() {
        for (void* p : allocated)
            core::gpu_free(p);
        for (int i = 0; i < kStages; ++i) {
            core::gpu_event_destroy(filled[i]);
            core::gpu_event_destroy(computed[i]);
        }
        if (copies)
            core::gpu_stream_destroy(copies);
    }
    template <class T> bool add(T*& p, size_t bytes) {
        p = (T*) core::gpu_alloc(bytes, "Prompt's experts");
        allocated.push_back(p);
        gpu_bytes += bytes;
        return p != nullptr;
    }
    /// Copies the group's experts into stage `s`, those in RAM on the stream of their own.
    void fill(int s, const NativeExpertLayout& l, const Group& group, const ExpertPlace* places, void* stream) {
        kernels::check_arguments(stage[s] != nullptr, "StagedReluExperts: no buffers for experts in RAM");
        bool any_in_ram = false, ok = true;
        for (size_t i = 0; i < group.experts.size(); ++i) {
            const ExpertPlace& place = places[group.experts[i]];
            void* on = stream;
            if (place.in_ram) {
                if (!std::exchange(any_in_ram, true))
                    ok = ok && core::gpu_stream_wait_event(copies, computed[s]);
                on = copies;
            }
            uint8_t* const to = stage[s] + i * get_stride(l);
            ok = ok && core::gpu_copy_2d_async(to, l.bytes, place.at, l.bytes, l.bytes, 1, on);
        }
        if (any_in_ram)
            ok = ok && core::gpu_event_record(filled[s], copies) && core::gpu_stream_wait_event(stream, filled[s]);
        kernels::check_arguments(ok, "StagedReluExperts: copying experts");
    }
    /// Computes a group's outputs into `rows`.  On the GPU: `at`: its experts' weights; `start`: its bounds; `token`:
    /// its entries' tokens.
    void multiply(const NativeExpertLayout& l, const Group& group, const unsigned long long* at, const int32_t* start,
                  const int32_t* token, int n_tok, void* stream) {
        Mxfp4Product up;
        up.expert = at;
        up.n = (int) group.experts.size();
        up.rows = (int) l.n_ff;
        up.cols = (int) l.n_embd;
        up.start = start;
        up.entries = group.get_entries();
        up.x = x_q8;
        up.x_rows = n_tok;
        up.x_row = token;
        up.out_x = inner_q8;
        up.out_x_rows = kGroupEntries;
        up.relu_limit = l.relu_limit;
        run_mxfp4_product(up, stream);
        Mxfp4Product down = up;
        down.offset = l.down_off;
        std::swap(down.rows, down.cols);
        down.x = inner_q8;
        down.x_rows = kGroupEntries;
        down.x_row = nullptr;
        down.out_x = nullptr;
        down.out = rows;
        run_mxfp4_product(down, stream);
    }
    /// The same with llama.cpp's MMQ, for experts in stage `s`; `x`: [tokens][n_embd].
    void multiply_staged(const NativeExpertLayout& l, const Group& group, int s, const int32_t* start,
                         const int32_t* token, const float* x, void* stream) {
        const int entries = group.get_entries();
        mmq::quantize(x, token, group_x_q8, l.gu_type, l.n_embd, l.n_embd, entries, stream);
        mmq::Product up;
        for (size_t i = 0; i < group.experts.size(); ++i)
            up.max_rows = std::max<int64_t>(up.max_rows, group.start[i + 1] - group.start[i]);
        up.w = stage[s];
        up.type = l.gu_type;
        up.w_rows = l.n_ff;
        up.w_cols = l.n_embd;
        up.expert_bytes = get_stride(l);
        up.n = (int) group.experts.size();
        up.xq = group_x_q8;
        up.bounds = start;
        up.ids = iota;
        up.total_rows = entries;
        up.dst = inner;
        up.ld_dst = l.n_ff;
        context->run(up, stream);
        const int64_t values = entries * l.n_ff;
        activate_kernel<<<(unsigned) ((values + 255) / 256), 256, 0, (cudaStream_t) stream>>>(inner, values,
                                                                                            l.relu_limit);
        kernels::check_launch("StagedReluExperts: activation");
        mmq::quantize(inner, nullptr, inner_q8, l.d_type, l.n_ff, l.n_ff, entries, stream);
        mmq::Product down = up;
        down.w = stage[s] + l.down_off;
        down.type = l.d_type;
        down.w_rows = l.n_embd;
        down.w_cols = l.n_ff;
        down.xq = inner_q8;
        down.dst = rows;
        down.ld_dst = l.n_embd;
        context->run(down, stream);
    }
};

StagedReluExperts::StagedReluExperts() = default;
StagedReluExperts::~StagedReluExperts() = default;

bool StagedReluExperts::takes(const NativeExpertLayout& l) {
    const auto has_kernel = [](int type, int64_t rows) {
        return type == kMxfp4 ? mmq::has_tile(type, rows) : mmq::fits(type, rows);
    };
    return l.relu_limit > 0 && l.up_off == 0 && has_kernel(l.gu_type, l.n_ff) && has_kernel(l.d_type, l.n_embd);
}

uint64_t StagedReluExperts::get_gpu_bytes() const { return b_ ? b_->gpu_bytes : 0; }

bool StagedReluExperts::init(const std::vector<NativeExpertLayout>& layouts, int max_tokens, int k, int n_expert,
                             bool any_in_ram, std::string& err) {
    b_ = std::make_unique<Buffers>();
    Buffers& b = *b_;
    const NativeExpertLayout& l = layouts.front();
    const bool needs_mmq = !std::all_of(layouts.begin(), layouts.end(), is_read_in_place);
    const size_t entries = (size_t) max_tokens * (size_t) k, parts = (size_t) n_expert + entries / kGroupEntries + 1;
    for (const NativeExpertLayout& each : layouts)
        b.stage_bytes = std::max(b.stage_bytes, kStageExperts * get_stride(each) + mmq::kSlotGuard);
    b.copies = core::gpu_stream_create();
    bool ok = b.copies && b.add(b.x_q8, mmq::q8_bytes(max_tokens, l.n_embd)) &&
              b.add(b.inner_q8, mmq::q8_bytes(kGroupEntries, l.n_ff)) &&
              b.add(b.rows, (size_t) (kGroupEntries * l.n_embd) * sizeof(float)) &&
              // per part of an expert its address and its start in the group, whose end follows; per entry its token
              // and its place
              b.add(b.tables, parts * sizeof(unsigned long long) + 2 * (parts + entries) * sizeof(int32_t));
    for (int s = 0; ok && s < kStages && (any_in_ram || needs_mmq); ++s)
        // (zeroed: a matrix's last tile reads past its end, where a random scale could be NaN)
        ok = b.add(b.stage[s], b.stage_bytes) && core::gpu_memset_async(b.stage[s], 0, b.stage_bytes, b.copies) &&
             (b.filled[s] = core::gpu_event_create()) && (b.computed[s] = core::gpu_event_create());
    if (ok && needs_mmq) {
        b.context = std::make_unique<mmq::Context>();
        ok = b.add(b.group_x_q8, mmq::q8_bytes(kGroupEntries, l.n_embd)) &&
             b.add(b.inner, (size_t) (kGroupEntries * l.n_ff) * sizeof(float)) &&
             b.add(b.iota, kGroupEntries * sizeof(int32_t));
        if (ok)
            mmq::iota(b.iota, kGroupEntries, b.copies);
    }
    if (ok && core::gpu_stream_synchronize(b.copies))
        return true;
    err = "the GPU has no room for the buffers of a prompt's experts";
    return false;
}

void StagedReluExperts::run(const NativeExpertLayout& l, const int32_t* ids, int n_tok, int k,
                            const ExpertPlace* places, int n_expert, const float* x, const float* weights, float* sums,
                            void* stream) {
    Buffers& b = *b_;
    const size_t n = (size_t) (n_tok * k);
    const bool in_place = is_read_in_place(l);
    Plan plan = plan_groups(ids, (int) n, places, n_expert, [&](int e) { return !in_place || places[e].in_ram; });
    size_t parts = 0;
    for (const Group& group : plan.groups)
        parts += group.experts.size();

    b.host_tables.resize(parts * sizeof(unsigned long long) + (parts + plan.groups.size() + 2 * n) * sizeof(int32_t));
    unsigned long long* const at = reinterpret_cast<unsigned long long*>(b.host_tables.data());
    int32_t *const start = reinterpret_cast<int32_t*>(at + parts), *const token = start + parts + plan.groups.size(),
            *const place_of = token + n;
    for (size_t i = 0; i < n; ++i) {
        int& next = plan.first_place[ids[i]];
        place_of[i] = next < 0 ? -1 : next++;
        if (place_of[i] >= 0)
            token[place_of[i]] = (int32_t) i / k;
    }
    size_t part = 0;
    for (size_t g = 0; g < plan.groups.size(); ++g) {
        const Group& group = plan.groups[g];
        std::copy(group.start.begin(), group.start.end(), start + part + g);
        for (size_t i = 0; i < group.experts.size(); ++i, ++part)
            at[part] = (unsigned long long) (group.staged ? b.stage[(b.next + g) % kStages] + i * get_stride(l)
                                                          : places[group.experts[i]].at);
    }
    const auto on_gpu = [&]<class T>(const T* host) {
        return reinterpret_cast<const T*>(b.tables + (reinterpret_cast<const uint8_t*>(host) - b.host_tables.data()));
    };
    const cudaError_t uploaded =
        b.uploads.h2d(b.tables, b.host_tables.data(), b.host_tables.size(), (cudaStream_t) stream);
    kernels::check_arguments(uploaded == cudaSuccess, "StagedReluExperts: uploading tables");
    core::gpu_memset_async(sums, 0, (size_t) (n_tok * l.n_embd) * sizeof(float), stream);
    if (in_place)
        mmq::quantize(x, nullptr, b.x_q8, l.gu_type, l.n_embd, l.n_embd, n_tok, stream);

    part = 0;
    for (size_t g = 0; g < plan.groups.size(); ++g) {
        const Group& group = plan.groups[g];
        const int s = (int) ((b.next + g) % kStages);
        const int32_t *const starts = on_gpu(start + part + g), *const tokens = on_gpu(token + group.place);
        if (group.staged)
            b.fill(s, l, group, places, stream);
        if (in_place)
            b.multiply(l, group, on_gpu(at + part), starts, tokens, n_tok, stream);
        else
            b.multiply_staged(l, group, s, starts, tokens, x, stream);
        if (group.staged)
            kernels::check_arguments(core::gpu_event_record(b.computed[s], stream), "StagedReluExperts: event");
        add_rows_kernel<<<(unsigned) n_tok, 192, 0, (cudaStream_t) stream>>>(
            b.rows, on_gpu(place_of), weights, k, group.place, group.get_entries(), (int) l.n_embd, sums);
        kernels::check_launch("StagedReluExperts: adding rows");
        part += group.experts.size();
    }
    b.next = (int) ((b.next + plan.groups.size()) % kStages);
}

}  // namespace strata::prefill

#else

namespace strata::prefill {

struct StagedReluExperts::Buffers {};
StagedReluExperts::StagedReluExperts() = default;
StagedReluExperts::~StagedReluExperts() = default;
bool StagedReluExperts::takes(const kernels::NativeExpertLayout&) { return false; }
uint64_t StagedReluExperts::get_gpu_bytes() const { return 0; }
bool StagedReluExperts::init(const std::vector<kernels::NativeExpertLayout>&, int, int, int, bool, std::string& err) {
    err = "this build has no prompt kernels for these experts";
    return false;
}
void StagedReluExperts::run(const kernels::NativeExpertLayout&, const int32_t*, int, int, const ExpertPlace*, int,
                            const float*, const float*, float*, void*) {}

}  // namespace strata::prefill

#endif
