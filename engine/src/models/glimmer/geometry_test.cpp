// src/models/glimmer/geometry_test.cpp - a Muse Glimmer model's shape from its GGUF metadata
// (strata::glimmer::read_geometry), on synthetic files with the keys of Unsloth's Muse-Glimmer-1.5-30B UD-Q4_K_XL.
#include "../../../tests/core/gguf_fixture.hpp"
#include "strata/models/glimmer/read_geometry.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using fixture::Kv;
using namespace strata::glimmer;

namespace {

const std::string p = "muse-glimmer.";
int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %-90s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    failures += !ok;
}

std::vector<Kv> get_keys() {
    std::vector<uint64_t> windowed;
    for (int l = 0; l < 52; ++l)
        windowed.push_back(l % 4 != 3);
    return {fixture::str("general.architecture", "muse-glimmer"),
            fixture::u32(p + "block_count", 52),
            fixture::u32(p + "embedding_length", 6656),
            fixture::u32(p + "feed_forward_length", 19968),
            fixture::u32(p + "attention.head_count", 32),
            fixture::u32(p + "attention.head_count_kv", 2),
            fixture::u32(p + "attention.key_length", 128),
            fixture::u32(p + "attention.value_length", 128),
            fixture::u32(p + "attention.sliding_window", 2048),
            fixture::f32(p + "attention.layer_norm_rms_epsilon", 1e-5f),
            fixture::f32(p + "rope.freq_base", 500000.0f),
            fixture::f32(p + "logit_scale", 0.19611613f),
            fixture::f32(p + "final_logit_softcapping", 20.0f),
            fixture::u32s(p + "attention.sliding_window_pattern", windowed)};   // (bools in the file)
}

std::vector<Kv> replace(std::vector<Kv> kv, const Kv& by) {
    for (Kv& k : kv)
        if (k.key == by.key)
            k = by;
    return kv;
}

/// Writes `kv` to a GGUF and reads its geometry back; returns read_geometry's problem.
std::string read(const std::vector<Kv>& kv, Geometry& g) {
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path path = fs::temp_directory_path() / ("glimmer-geometry-test-" + std::to_string(now) + ".gguf");
    fixture::write(path, kv, {});
    std::string err;
    {
        const strata::GgufFile f(path.string());
        err = read_geometry(f, g);
    }
    std::error_code ignored;
    fs::remove(path, ignored);
    return err;
}

void test_shape() {
    Geometry g;
    const std::string err = read(get_keys(), g);
    check(err.empty(), "Glimmer 1.5's keys are read" + (err.empty() ? "" : ": " + err));
    check(g.n_layers() == 52 && g.n_embd == 6656 && g.n_ff == 19968 && g.window == 2048, "52 layers and their sizes");
    check(g.is_windowed[0] && g.is_windowed[2] && !g.is_windowed[3] && !g.is_windowed[51],
          "every fourth layer sees all tokens");
    check(g.rope_base == 500000 && g.logit_cap == 20 && g.logit_scale > 0.196 && g.logit_scale < 0.197,
          "the numbers are read");
}

void test_refusals() {
    const std::vector<Kv> keys = get_keys();
    Geometry g;
    const auto refuses = [&](const std::vector<Kv>& kv, const std::string& part) {
        const std::string err = read(kv, g);
        check(err.find(part) != std::string::npos, "refused: " + (err.empty() ? "(nothing) for " + part : err));
    };
    for (const Kv& k : keys) {
        std::vector<Kv> without = keys;
        std::erase_if(without, [&](const Kv& other) { return other.key == k.key; });
        refuses(without, k.key);
    }
    refuses(replace(keys, fixture::str("general.architecture", "llama")), "requires 'muse-glimmer'");
    refuses(replace(keys, fixture::u32(p + "attention.head_count_kv", 4)), "head_count_kv = 4, the kernels take 2");
    refuses(replace(keys, fixture::u32(p + "embedding_length", 6600)), "multiples of 256");
    refuses(replace(keys, fixture::u32s(p + "attention.sliding_window_pattern", {1, 0})), "each of the 52 blocks");
    std::vector<Kv> scaled = keys;
    scaled.push_back(fixture::str(p + "rope.scaling.type", "yarn"));
    refuses(scaled, "rope.scaling.type");
}

}  // namespace

int main() {
    test_shape();
    test_refusals();
    std::printf("glimmer_geometry_test: %s\n", failures ? "FAILED" : "PASS");
    return failures ? 1 : 0;
}
