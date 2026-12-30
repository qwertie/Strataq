#include "strata/base/gpu/managed_memory.hpp"
// src/models/qwen38/conversation_drafter.cpp - Qwen3.8's MTP drafter for strata-qwen4's conversations
// (conversation_drafter.hpp).
#include "strata/models/qwen38/conversation_drafter.hpp"

#include "strata/base/gpu/on_device.hpp"
#include "strata/base/gpu/runtime.hpp"
#include "strata/models/qwen38/residual.hpp"

#include <cuda_runtime.h>

#include <algorithm>

namespace strata::qwen38 {

ConversationDrafter::~ConversationDrafter() {
    const strata::core::OnDevice on(device_);
    (void) strata::core::release_device(rows_);
    (void) strata::core::release_device(saved_rows_);
}

bool ConversationDrafter::init(Model& m, int sessions, std::string& err) {
    mtp_ = &m.mtp;
    row_floats_ = (uint64_t) strata::core::residual_floats(m.g);
    const int max_t = mtp_->max_t();
    max_rows_ = strata::kernels::kVerifyMaxT;
    last_.assign((size_t) sessions, Last{});
    const GpuStage* st = m.get_drafter_stage();
    const strata::core::OnDevice on(device_ = mtp_->device());
    if (rows_ == nullptr && strata::core::allocate_device((void**) &rows_, (size_t) max_t * row_floats_ * sizeof(float),
        {"drafter", "Device allocations", "Drafter snapshots"}) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "the drafter's residual rows do not fit";
        return false;
    }
    drafts_.resize((size_t) max_t);
    probs_.resize((size_t) max_t);
    return mtp_->bind(st != nullptr ? st->wt : m.wt, st != nullptr ? &st->head : &m.native_head, rows_, err);
}

bool ConversationDrafter::read_prompt(strata::prefill::Prefill* sp, const ConversationPages& pages,
                                      strata::core::SessionState& ss, const float* R_rows, const int32_t* next,
                                      int64_t n, int64_t cell0, int64_t prompt_len, std::string& err) {
    if (!select(pages, ss, prompt_len, err))
        return false;
    // the prompt path's batched pass where it can (E-9), else the drafter's own
    return (sp && sp->draft_kv(*mtp_, R_rows, next, n, cell0, err)) ||
           (err.empty() && mtp_->prefill(R_rows, next, n, cell0, err));
}

bool ConversationDrafter::reserve_snapshots(const float* residuals, std::string& err) {
    if (mtp_->stream() == nullptr)
        return true;
    const strata::core::OnDevice on(device_);
    if (saved_rows_ == nullptr && strata::core::allocate_device((void**) &saved_rows_,
        last_.size() * (size_t) max_rows_ * row_floats_ * sizeof(float), {"drafter", "Device allocations",
            "Drafter snapshots"}) != cudaSuccess) {
        err = "the drafter's per-conversation residual snapshots do not fit";
        return false;
    }
    for (size_t session = 0; session < last_.size(); ++session)
        if (last_[session].rows > 0 && !last_[session].saved && !save_residuals((int) session, residuals, err))
            return false;
    // Prompt admission can reuse verifier scratch before another proposal drains the draft stream.
    if (!strata::core::gpu_stream_synchronize(mtp_->stream())) {
        err = "the drafter's residual snapshots did not complete";
        return false;
    }
    return true;
}

bool ConversationDrafter::note_window(const std::vector<strata::spec::StepRow>& rows, const std::vector<int>& kept,
                                      const int32_t* picks, std::string& err, const float* residuals) {
    const strata::core::OnDevice on(device_);
    if (residuals == nullptr)
        for (Last& l : last_)
            l.rows = 0;
    size_t c = 0;
    return strata::spec::for_each_window(rows, [&](size_t first, size_t end) {
        Last& l = last_.at((size_t) rows[first].session);
        l.row0 = (int) first;
        l.pos = rows[first].pos;
        l.kept = kept[c++];
        l.rows = (int) (end - first);
        l.picks.assign(picks + first, picks + end);
        l.saved = false;
        return !residuals || save_residuals(rows[first].session, residuals, err);
    });
}

int ConversationDrafter::propose(int session, const ConversationPages& pages, strata::core::SessionState& ss,
                                 const float* window_R, int n, int32_t* out, std::string& err,
                                 strata::spec::DraftContext* draft) {
    Last& l = last_.at((size_t) session);
    if (l.rows == 0)
        return 0;
    int rows = l.rows, last = l.kept - 1;
    l.rows = 0;
    if (!select(pages, ss, 0, err))
        return -1;
    const float* R = l.saved ? saved_rows_ + (size_t) session * max_rows_ * row_floats_ :
                              window_R + (size_t) l.row0 * row_floats_;
    if (n == 0)   // its kept rows' cells only: row t pairs with the token picked after it
        return mtp_->prefill(R, l.picks.data(), l.kept, l.pos, err) ? 0 : -1;
    const int32_t* picks = l.picks.data();
    int64_t pos = l.pos;
    if (rows > mtp_->max_t()) {   // (a lookup's window: the drafter reads all kept rows but the last before)
        if (last > 0 && !mtp_->prefill(R, picks, last, pos, err))
            return -1;
        R += (size_t) last * row_floats_;
        picks += last;
        pos += last;
        rows = 1;
        last = 0;
    }
    mtp_->set_source_R(R);
    mtp_->set_max_drafts(n);
    mtp_->set_chain_rule(draft ? draft->get_stopping_rule() : std::function<bool(int, float)>{});
    int got = 0;
    const bool ok = mtp_->draft(rows, picks, pos, last, drafts_.data(), err, probs_.data(),
                                0.0f, &got);
    mtp_->set_chain_rule({});
    if (!ok)
        return -1;
    const int k = std::min(got, n);
    std::copy_n(drafts_.begin(), k, out);
    if (draft && draft->probs)
        std::copy_n(probs_.begin(), k, draft->probs);
    return k;
}

bool ConversationDrafter::save_residuals(int session, const float* residuals, std::string& err) {
    Last& last = last_.at((size_t) session);
    const size_t bytes = (size_t) last.rows * row_floats_ * sizeof(float);
    if (!strata::core::gpu_copy_2d_async(saved_rows_ + (size_t) session * max_rows_ * row_floats_, bytes,
        residuals + (size_t) last.row0 * row_floats_, bytes, bytes, 1, mtp_->stream())) {
        err = "the drafter's conversation residual snapshot failed";
        return false;
    }
    last.saved = true;
    return true;
}

bool ConversationDrafter::select(const ConversationPages& pages, strata::core::SessionState& ss, int64_t prompt_len,
                                 std::string& err) {
    mtp_->set_ple_session(&ss);
    mtp_->set_prompt_len(prompt_len);
    return mtp_->use_kv_units(pages.get_drafter_units(), err);
}

bool ConversationDrafter::preserve_pending_rows(const float* residuals, std::string& err) {
    return std::none_of(last_.begin(), last_.end(), [](const Last& row) { return row.rows > 0 && !row.saved; }) ||
           reserve_snapshots(residuals, err);
}

}  // namespace strata::qwen38
