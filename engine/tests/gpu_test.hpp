// tests/gpu_test.hpp - what the kernels' parity tests share: named checks, copies to and from the GPU, and the
// comparison of a kernel's floats with a reference's.
#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace gpu_test {

inline int failures = 0;

/// Prints whether check `what` passed; report() counts the failures.
inline void check(bool ok, const std::string& what) {
    std::printf("  %-96s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    failures += !ok;
}

/// Prints the test's result; returns main's exit code.
inline int report(const char* test) {
    std::printf("%s: %s\n", test, failures ? "FAILED" : "PASS");
    return failures ? 1 : 0;
}

inline void check_gpu(cudaError_t e, const char* what) {
    if (e == cudaSuccess)
        return;
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}

/// Device copies of host vectors, freed together.
class Uploads {
public:
    Uploads() = default;
    ~Uploads() {
        for (void* p : allocated_)
            check_gpu(cudaFree(p), "cudaFree");
    }
    Uploads(const Uploads&) = delete;
    Uploads& operator=(const Uploads&) = delete;

    template <class T> T* add(const std::vector<T>& host) {
        void* p = nullptr;
        check_gpu(cudaMalloc(&p, host.size() * sizeof(T)), "cudaMalloc");
        check_gpu(cudaMemcpy(p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
        allocated_.push_back(p);
        return (T*) p;
    }

private:
    std::vector<void*> allocated_;
};

template <class T> std::vector<T> download(const T* device, size_t n) {
    std::vector<T> host(n);
    check_gpu(cudaMemcpy(host.data(), device, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return host;
}

/// Makes `n` values with `make`.
template <class Make> std::vector<float> make_floats(size_t n, Make&& make) {
    std::vector<float> v(n);
    for (float& x : v)
        x = make();
    return v;
}

/// Gets the largest difference, relative to the root mean square of `reference`; NaN when a value is.
inline double get_error(const std::vector<float>& got, const std::vector<float>& reference) {
    double worst = 0, squares = 0;
    for (size_t i = 0; i < reference.size(); ++i) {
        const double d = std::abs((double) got[i] - reference[i]);
        worst = d <= worst ? worst : d;
        squares += (double) reference[i] * reference[i];
    }
    return worst / std::sqrt(squares / (double) reference.size());
}

/// Checks that `got` is within `limit` of `reference` (get_error).
inline void check_close(const std::vector<float>& got, const std::vector<float>& reference, double limit,
                        const std::string& what) {
    const double error = get_error(got, reference);
    char text[32];
    std::snprintf(text, sizeof text, " (error %.1e)", error);
    check(error < limit, what + text);
}

template <class T> bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

}  // namespace gpu_test
