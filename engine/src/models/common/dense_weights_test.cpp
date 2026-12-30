// src/models/common/dense_weights_test.cpp - DenseWeights::place_floats on a synthetic file: an F32 tensor arrives as
// it is, a BF16 one as the same numbers in F32, and other types are refused.  Needs a GPU, no model.
#include "../../../tests/core/gguf_fixture.hpp"
#include "../../../tests/gpu_test.hpp"
#include "strata/models/common/dense_weights.hpp"

#include <chrono>
#include <filesystem>

using namespace gpu_test;

namespace {

constexpr uint32_t kF32 = 0, kF16 = 1, kBf16 = 30;
constexpr size_t kRows = 3, kColumns = 1000;

class TestWeights : public strata::models::DenseWeights {
public:
    const float *f32 = nullptr, *bf16 = nullptr;

    void load(const std::string& path) {
        open(path);
        place_floats(f32, "f32", {(int64_t) kColumns, (int64_t) kRows});
        place_floats(bf16, "bf16", {(int64_t) kColumns, (int64_t) kRows});
        fill();
    }
    std::string get_refusal(const std::string& path) {
        try {
            open(path);
            place_floats(f32, "f16", {(int64_t) kColumns});
        } catch (const std::exception& e) {
            return e.what();
        }
        return "";
    }
};

/// Gets the fixture's bytes of a tensor as 32-bit numbers, those of BF16 ones widened.
std::vector<uint32_t> get_numbers(uint8_t seed, bool is_bf16) {
    std::vector<uint32_t> numbers;
    for (size_t i = 0; i < kRows * kColumns; ++i) {
        uint32_t v = 0;
        for (size_t b = 0; b < (is_bf16 ? 2u : 4u); ++b)
            v |= (uint32_t) fixture::pattern(seed, i * (is_bf16 ? 2 : 4) + b) << (8 * b);
        numbers.push_back(is_bf16 ? v << 16 : v);
    }
    return numbers;
}

}  // namespace

int main() {
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path path = std::filesystem::temp_directory_path() /
                                       ("dense-weights-test-" + std::to_string(now) + ".gguf");
    fixture::write(path, {fixture::str("general.architecture", "test")},
                   {{"f32", {kColumns, kRows}, kF32, 3},
                    {"bf16", {kColumns, kRows}, kBf16, 5},
                    {"f16", {kColumns}, kF16, 7}});
    {
        TestWeights w, refused;
        w.load(path.string());
        check(same_bits(download((const uint32_t*) w.f32, kRows * kColumns), get_numbers(3, false)), "F32 as it is");
        check(same_bits(download((const uint32_t*) w.bf16, kRows * kColumns), get_numbers(5, true)), "BF16 as F32");
        check(refused.get_refusal(path.string()).find("f16 is F16") != std::string::npos, "F16 is refused by name");
    }
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    return report("dense_weights_test");
}
