// src/models/common/cpu_lane.cpp - see include/strata/models/common/cpu_lane.hpp.
#include "strata/models/common/cpu_lane.hpp"

#include "strata/base/gpu/runtime.hpp"
#include "strata/base/platform/coarse_clock.hpp"
#include "strata/base/platform/cpu_relax.hpp"
#include "strata/base/platform/os.hpp"
#include "strata/common/kernels/cpu/lane_timeline.hpp"

#include <chrono>
#include <cstring>

namespace strata::models {

namespace {
constexpr size_t kLine = 64;
size_t round_up(size_t n) { return (n + kLine - 1) / kLine * kLine; }

/// Sleeps about 20 us (Windows: a high-resolution waitable timer, as sleep_for's timer tick wakes after a millisecond
/// or more).
void nap() {
#if defined(_WIN32)
    static thread_local const std::unique_ptr<void, decltype(&CloseHandle)> timer(
        CreateWaitableTimerExW(nullptr, nullptr, 0x2 /* CREATE_WAITABLE_TIMER_HIGH_RESOLUTION */, TIMER_ALL_ACCESS),
        &CloseHandle);
    if (timer != nullptr) {
        LARGE_INTEGER due;
        due.QuadPart = -200;   // 100 ns units
        SetWaitableTimer(timer.get(), &due, 0, nullptr, nullptr, FALSE);
        WaitForSingleObject(timer.get(), 5);
        return;
    }
#endif
    std::this_thread::sleep_for(std::chrono::microseconds(20));
}
}  // namespace

LaneMailbox::~LaneMailbox() {
    if (base_ != nullptr) strata::core::gpu_host_free(base_);
}

bool LaneMailbox::init(int slots, int rows, int k, int dim, bool row_space, std::string& err, int helpers) {
    slots_ = slots, rows_ = rows, dim_ = dim, helpers_ = helpers;
    const size_t e = (size_t) rows * (size_t) k, h = (size_t) helpers;
    // ids, uids, w, gpu, x, has, sum, rows, then the helpers' has, sum, numbers and x_q8 - after two cache lines for
    // seq (+ head, asked) and done_seq
    const size_t sizes[] = {e * 4, e * 4, e * 4, e * 4, (size_t) rows * dim * 4, (size_t) rows * 4, (size_t) rows * dim * 4,
                            row_space ? e * (size_t) dim * 4 : 0, h * rows * 4, h * rows * dim * 4, h * kLine,
                            h > 0 ? rows * LaneSlot::get_q8_row_bytes(dim) : 0};
    static_assert(sizeof sizes / sizeof sizes[0] == sizeof off_ / sizeof off_[0]);
    size_t at = 2 * kLine;
    for (size_t i = 0; i < sizeof sizes / sizeof sizes[0]; ++i) {
        off_[i] = at;
        at += round_up(sizes[i]);
    }
    slot_bytes_ = at;
    void* dev = nullptr;
    base_ = (uint8_t*) strata::core::gpu_host_alloc_mapped(slot_bytes_ * (size_t) slots, &dev);
    if (base_ == nullptr) {
        err = "host-mapped memory for the CPU experts' mailbox";
        return false;
    }
    dev_ = (uint8_t*) dev;
    std::memset(base_, 0, slot_bytes_ * (size_t) slots);
    return true;
}

void LaneMailbox::reset() {
    for (int s = 0; s < slots_; ++s) {
        const LaneSlot v = view(base_, (uint32_t) s);
        *(volatile uint32_t*) v.seq = 0;
        *(volatile uint32_t*) v.done_seq = 0;
        *(volatile uint32_t*) v.asked = 0;
        for (int h = 0; h < helpers_; ++h)
            *(volatile uint32_t*) (v.helped + h * LaneSlot::kHelpedStride) = 0;
    }
    released_.store(false, std::memory_order_release);
    strata_store_fence();
}

void LaneMailbox::release() {
    released_.store(true, std::memory_order_seq_cst);
    for (int s = 0; s < slots_; ++s) {
        const LaneSlot v = view(base_, (uint32_t) s);
        *(volatile uint32_t*) v.done_seq = UINT32_MAX;
        for (int h = 0; h < helpers_; ++h)
            *(volatile uint32_t*) (v.helped + h * LaneSlot::kHelpedStride) = UINT32_MAX;
        *(volatile uint32_t*) v.asked = UINT32_MAX;   // (the helpers wait for requests)
    }
    strata_store_fence();
}

LaneSlot LaneMailbox::view(uint8_t* base, uint32_t seq) const {
    uint8_t* p = base + (size_t) (seq % (uint32_t) slots_) * slot_bytes_;
    LaneSlot s;
    s.seq = (uint32_t*) p;
    s.head = (int32_t*) (p + 16);
    s.done_seq = (uint32_t*) (p + kLine);
    s.ids = (int32_t*) (p + off_[0]);
    s.uids = (int32_t*) (p + off_[1]);
    s.w = (float*) (p + off_[2]);
    s.gpu = (int32_t*) (p + off_[3]);
    s.x = (float*) (p + off_[4]);
    s.has = (int32_t*) (p + off_[5]);
    s.sum = (float*) (p + off_[6]);
    s.rows = off_[7] < off_[8] ? (float*) (p + off_[7]) : nullptr;
    s.helpers = helpers_;
    s.asked = (uint32_t*) (p + 32);
    s.helper_has = (int32_t*) (p + off_[8]);
    s.helper_sum = (float*) (p + off_[9]);
    s.helped = (uint32_t*) (p + off_[10]);
    s.x_q8 = p + off_[11];
    s.most_tokens = rows_;
    return s;
}

CpuExpertLane::~CpuExpertLane() { stop(); }

int CpuExpertLane::add(LaneMailbox* box) {
    boxes_.push_back(std::make_unique<Box>());
    boxes_.back()->mail = box;
    return (int) boxes_.size() - 1;
}

void CpuExpertLane::start(ServeFn serve, std::vector<int> cpus, int device) {
    serve_ = std::move(serve);
    quit_.store(false);
    thread_ = std::thread([this, cpus, device] {
        strata::platform::pin_self(cpus);
        if (device >= 0)
            (void) strata::core::gpu_set_device(device);
        run_thread();
    });
}

void CpuExpertLane::stop() {
    quit_.store(true);
    if (thread_.joinable()) thread_.join();
}

void CpuExpertLane::restart(int box) {
    Box& b = *boxes_[(size_t) box];
    b.mail->reset();
    b.next.store(1, std::memory_order_release);
}

bool CpuExpertLane::try_serve(int b) {
    Box& box = *boxes_[(size_t) b];
    const uint32_t seq = box.next.load(std::memory_order_acquire);
    const LaneSlot s = box.mail->host(seq);
    if (*(volatile uint32_t*) s.seq != seq) return false;
    strata_load_fence();
    strata::kernels::cpu::LaneTimeline* const tl = strata::kernels::cpu::LaneTimeline::get();
    if (tl != nullptr)
        tl->begin(strata::kernels::cpu::timeline_now_ns());
    LaneRequest req;
    req.box = b;
    req.seq = seq;
    req.tokens = s.head[0];
    req.k = s.head[1];
    req.layer = s.head[2];
    req.tag = s.head[3];
    req.dim = box.mail->dim();
    req.ids = s.ids;
    req.uids = s.uids;
    req.w = s.w;
    req.gpu = s.gpu;
    req.x = s.x;
    req.rows = s.rows;
    answer_.clear();
    serve_(req, answer_);
    for (int t = 0; t < req.tokens; ++t) s.has[t] = 0;
    for (const LaneAnswer::Item& it : answer_.items()) {
        float* o = s.sum + (size_t) it.token * req.dim;
        if (!s.has[it.token]) std::memset(o, 0, (size_t) req.dim * sizeof(float));
        s.has[it.token] = 1;
        for (int e = 0; e < req.dim; ++e) o[e] += it.weight * it.row[e];
    }
    *(volatile uint32_t*) s.seq = 0;   // (taken: Qwen3.8's next window sends the same numbers again)
    // (counted before the GPU can go on: once it has, the engine may restart the mailbox for its next window)
    box.next.store(seq + 1, std::memory_order_release);
    strata_store_fence();
    *(volatile uint32_t*) s.done_seq = seq;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (box.mail->released()) *(volatile uint32_t*) s.done_seq = UINT32_MAX;   // (a release() meanwhile wins)
    strata_store_fence();
    if (tl != nullptr) {
        tl->answered = strata::kernels::cpu::timeline_now_ns();
        tl->layer = req.layer;
        tl->tokens = req.tokens;
        tl->write();
    }
    return true;
}

void CpuExpertLane::run_thread() {
    // spin through a decode's layers; after 250 ms without a request, nap between looks
    int64_t last = strata::platform::coarse_now_ms();
    while (!quit_.load(std::memory_order_relaxed)) {
        bool any = false;
        for (size_t b = 0; b < boxes_.size(); ++b)
            any = try_serve((int) b) || any;
        if (any) {
            last = strata::platform::coarse_now_ms();
            continue;
        }
        strata_cpu_pause();
        if (strata::platform::coarse_now_ms() - last > 250)
            nap();
    }
}

}  // namespace strata::models
