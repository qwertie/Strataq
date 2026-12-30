// src/base/platform/job_thread_test.cpp - JobThread runs each job once, in order, and wait() sees its writes.
#include "strata/base/platform/job_thread.hpp"

#include <cstdio>

int main() {
    int sum = 0;   // (no atomic: wait() must order the accesses)
    {
        strata::platform::JobThread jobs;
        jobs.wait();   // (no job yet)
        for (int i = 1; i <= 10000; ++i) {
            jobs.run([&sum, i] { sum = sum * 3 % 1000003 + i; });
            if (i % 3 == 0)
                jobs.wait();
        }
        jobs.run([&sum] { sum += 1; });
    }   // (the destructor waits for the last job)
    int expected = 0;
    for (int i = 1; i <= 10000; ++i)
        expected = expected * 3 % 1000003 + i;
    const bool ok = sum == expected + 1;
    std::printf("job_thread_test: %s\n", ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}
