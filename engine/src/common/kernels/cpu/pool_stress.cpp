// src/common/kernels/cpu/pool_stress.cpp - issue #29: stress-test the expert pool's park/sleep/wake/claim protocol.
//
//   pool_stress [seconds]        (default 20)
#include "strata/common/kernels/cpu/pool.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>

namespace cpu = strata::kernels::cpu;

int main(int argc, char** argv) {
    const double seconds = argc > 1 ? std::atof(argv[1]) : 20.0;
    constexpr int kMaxTasks = 32;
    std::vector<int> done(kMaxTasks, 0);

    cpu::ExpertPool pool;
    std::printf("pool_stress: %d workers + host, %.0f s\n", pool.workers(), seconds);

    std::atomic<long long> beat{0};
    std::atomic<bool> finished{false};
    std::thread dog([&] {
        long long last = -1;
        auto since = std::chrono::steady_clock::now();
        while (!finished.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            const long long b = beat.load();
            const auto now = std::chrono::steady_clock::now();
            if (b != last) { last = b; since = now; continue; }
            if (now - since > std::chrono::seconds(10)) {
                std::printf("\npool_stress: HANG - batch %lld has not returned for 10 s\n", b);
                std::fflush(stdout);
                std::_Exit(3);
            }
        }
    });

    std::mt19937 rng(29);
    long long batches = 0, sleeps = 0, missed = 0;
    const auto t0 = std::chrono::steady_clock::now();
    auto task_fn = [](void* ctx, int i) {
        auto* out = static_cast<int*>(ctx);
        volatile int s = i;
        for (int k = 0; k < 64; ++k) s += k;
        out[i] = s + 1;
    };
    while (std::chrono::steady_clock::now() - t0 < std::chrono::duration<double>(seconds)) {
        if (rng() % 64 == 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(21 + (int) (rng() % 10)));
            ++sleeps;
        } else if (rng() % 4 == 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(rng() % 300));
        }
        const int n = (int) (rng() % (kMaxTasks + 1));
        std::fill(done.begin(), done.begin() + n, 0);
        pool.run_range(n, task_fn, done.data());
        for (int i = 0; i < n; ++i)
            if (done[(size_t) i] == 0) ++missed;
        beat.fetch_add(1);
        ++batches;
    }
    finished.store(true);
    dog.join();
    std::printf("pool_stress: %lld batches (%lld after the workers slept), %lld tasks not run\n",
                batches, sleeps, missed);
    if (missed) {
        std::printf("pool_stress: FAILED\n");
        return 1;
    }
    std::printf("pool_stress OK\n");
    return 0;
}
