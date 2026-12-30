// src/models/nemochonk/lent_experts.cpp - see include/strata/models/nemochonk/lent_experts.hpp.
#include "strata/models/nemochonk/lent_experts.hpp"

#include "strata/base/gpu/on_device.hpp"
#include "strata/base/gpu/runtime.hpp"
#include "strata/common/kernels/elementwise.hpp"
#include "strata/common/kernels/native_mmvq.hpp"
#include "strata/models/common/kernels/native_moe.hpp"

#include <algorithm>
#include <cstring>

namespace strata::nemochonk {

LentExperts::~LentExperts() {
    const core::OnDevice on(device_);
    for (void* p : buffers_)
        core::gpu_free(p);
    core::gpu_host_free(host_);
    core::gpu_host_free(host_at_);
    core::gpu_event_destroy(asked_);
    core::gpu_event_destroy(answered_);
    if (stream_)
        core::gpu_stream_destroy(stream_);
}

bool LentExperts::takes(const std::vector<kernels::NativeExpertLayout>& layouts) {
    return std::all_of(layouts.begin(), layouts.end(), [](const kernels::NativeExpertLayout& l) {
        return l.bytes == 0 || prefill::StagedReluExperts::takes(l);
    });
}

bool LentExperts::init(const Geometry& g, const std::vector<kernels::NativeExpertLayout>& layouts, int lender,
                       int max_tokens, int step_tokens, std::string& err) {
    layouts_ = layouts;
    k_ = (int) g.n_expert_used;
    dim_ = (int) g.latent_dim;
    n_expert_ = (int) g.n_expert;
    const size_t T = (size_t) max_tokens, entries = T * (size_t) k_, floats = T * (size_t) dim_,
                 step_entries = (size_t) (step_tokens * k_);
    void* on_gpu = nullptr;
    host_ = core::gpu_host_alloc_mapped((2 * floats + 2 * entries) * sizeof(float), &on_gpu);
    void* unused = nullptr;
    host_at_ = core::gpu_host_alloc_mapped(layouts.size() * (size_t) n_expert_ * sizeof(*addresses_), &unused);
    asked_ = core::gpu_event_create();
    sent_ = {(float*) on_gpu, (float*) on_gpu + floats, (int32_t*) on_gpu + floats + entries};
    sums_ = (float*) on_gpu + floats + 2 * entries;

    device_ = lender;
    const core::OnDevice on(lender);
    answered_ = core::gpu_event_create();
    stream_ = core::gpu_stream_create();
    std::vector<kernels::NativeExpertLayout> staged;
    for (const kernels::NativeExpertLayout& l : layouts)
        if (l.bytes > 0)
            staged.push_back(l);
    if (!staged_.init(staged, max_tokens, k_, n_expert_, false, err))
        return false;
    if (host_ && host_at_ && asked_ && answered_ && stream_ && add_buffer(got_.x, floats) &&
        add_buffer(got_.weights, entries) && add_buffer(got_.ids, entries) &&
        add_buffer(addresses_, layouts.size() * (size_t) n_expert_) &&
        add_buffer(groups_.expert, step_entries) && add_buffer(groups_.start, step_entries + 1) &&
        add_buffer(groups_.entry, step_entries) && add_buffer(groups_.token, step_entries) &&
        add_buffer(groups_.count, 1) && add_buffer(groups_.tile_count, 1) &&
        add_buffer(groups_.tile, (size_t) kernels::count_most_tiles((int64_t) step_entries, n_expert_)) &&
        add_buffer(x_q8_, kernels::native_q8_1_bytes(dim_, step_tokens)) &&
        add_buffer(scratch_, kernels::native_expert_scratch_bytes((int64_t) step_entries, g.n_ff_exp)) &&
        add_buffer(out_, step_entries * (size_t) dim_) && add_buffer(prompt_sums_, floats))
        return true;
    err = "GPU " + std::to_string(lender) + " has no room for the buffers of the experts it lends";
    return false;
}

template <class T> bool LentExperts::add_buffer(T*& p, size_t count) {
    p = (T*) core::gpu_alloc(count * sizeof(T), "Lent experts' buffers");
    buffers_.push_back(p);
    return p != nullptr;
}

bool LentExperts::set_addresses(std::vector<const uint8_t*> at, std::string& err) {
    at.resize(layouts_.size() * (size_t) n_expert_);
    if (at == at_)
        return true;
    const core::OnDevice on(device_);
    at_ = std::move(at);
    lends_.assign(layouts_.size(), false);
    for (size_t i = 0; i < at_.size(); ++i)
        if (at_[i])
            lends_[i / (size_t) n_expert_] = true;
    // (the wait is for the last call's copy out of host_at_; the next request finds this one before it on the stream)
    const size_t bytes = at_.size() * sizeof(at_[0]);
    if (core::gpu_stream_synchronize(stream_)) {
        std::memcpy(host_at_, at_.data(), bytes);
        if (core::gpu_copy_2d_async(addresses_, bytes, host_at_, bytes, bytes, 1, stream_))
            return true;
    }
    err = "the table of the lent experts' places could not be written";
    return false;
}

void LentExperts::send(const ExpertRequest& request, int first, int n, void* stream) {
    const size_t entry = (size_t) first * (size_t) k_;
    const ExpertRequest to{sent_.x + (size_t) first * (size_t) dim_, sent_.weights + entry, sent_.ids + entry};
    copy_request(request, to, n * dim_, n * k_, stream);
    core::gpu_event_record(asked_, stream);
}

void LentExperts::compute(size_t layer, int n, const int32_t* host_ids) {
    const int entries = n * k_;
    const core::OnDevice on(device_);
    const kernels::NativeExpertLayout& expert = layouts_[layer];
    core::gpu_stream_wait_event(stream_, asked_);
    copy_request(sent_, got_, n * dim_, entries, stream_);
    if (host_ids) {
        std::vector<prefill::ExpertPlace> places;
        for (int e = 0; e < n_expert_; ++e)
            places.push_back({at_[layer * (size_t) n_expert_ + (size_t) e], false});
        staged_.run(expert, host_ids, n, k_, places.data(), n_expert_, got_.x, got_.weights, prompt_sums_, stream_);
        const size_t bytes = (size_t) (n * dim_) * sizeof(float);
        core::gpu_copy_2d_async(sums_, bytes, prompt_sums_, bytes, bytes, 1, stream_);
    } else {
        core::gpu_memset_async(out_, 0, (size_t) (entries * dim_) * sizeof(float), stream_);   // (of others' experts)
        kernels::group_experts(got_.ids, entries, k_, addresses_ + layer * (size_t) n_expert_, n_expert_, groups_,
                               stream_);
        kernels::quantize_q8_1_rows(got_.x, n, dim_, x_q8_, stream_);
        kernels::native_expert_grouped(expert, groups_.expert, groups_.start, groups_.count, groups_.entry,
                                       groups_.token, std::min(entries, n_expert_), entries, x_q8_, scratch_, out_,
                                       stream_, kExpertsAtOnce);
        kernels::native_moe_combine_multi(out_, got_.weights, nullptr, sums_, dim_, k_, n, stream_);
    }
    core::gpu_event_record(answered_, stream_);
}

void LentExperts::add_answer(float* out, int first, int n, void* stream) {
    core::gpu_stream_wait_event(stream, answered_);
    kernels::add_inplace(out, sums_ + (size_t) first * (size_t) dim_, (int64_t) n * dim_, stream);
}

}  // namespace strata::nemochonk
