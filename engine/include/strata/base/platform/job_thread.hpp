// include/strata/base/platform/job_thread.hpp - a thread that does one job at a time beside its owner's own work.
#pragma once

#include "strata/base/platform/aux_cpus.hpp"

#include <atomic>
#include <functional>
#include <thread>
#include <utility>

namespace strata::platform {

class JobThread {
public:
    JobThread() = default;
    JobThread(const JobThread&) = delete;
    JobThread& operator=(const JobThread&) = delete;
    ~JobThread() {
        if (!thread_.joinable())
            return;
        run(nullptr);
        thread_.join();
    }

    /// Starts `job` once the one before it has ended.  The first call starts the thread; a null job ends it.
    void run(std::function<void()> job) {
        wait();
        job_ = std::move(job);
        busy_.store(true, std::memory_order_release);
        if (thread_.joinable())
            busy_.notify_one();
        else
            thread_ = std::thread([this] { run_jobs(); });
    }
    /// Waits until the last job has ended; its writes are then visible.
    void wait() const { busy_.wait(true, std::memory_order_acquire); }

private:
    void run_jobs() {
        (void) aux_cpus::place_off_host();   // (it inherits the one CPU that its owner may be pinned to)
        for (bool goes_on = true; goes_on;) {
            busy_.wait(false, std::memory_order_acquire);
            goes_on = job_ != nullptr;
            if (goes_on)
                job_();
            busy_.store(false, std::memory_order_release);
            busy_.notify_all();
        }
    }

    std::function<void()> job_;
    std::atomic<bool> busy_{false};
    std::thread thread_;
};

}  // namespace strata::platform
