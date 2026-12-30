// src/models/nemochonk/geometry_test.cpp - a NemoChonk model's shape from its GGUF metadata
// (strata::nemochonk::read_geometry), on synthetic files with the keys of Unsloth's NemoChonk-Nano-95B UD-Q8_K_XL.
//
// `nemochonk_geometry_test --real SHARD1`: what a real model's metadata shard declares, or why it is refused.
#include "../../../tests/core/gguf_fixture.hpp"
#include "strata/models/nemochonk/prompt_chunks.hpp"
#include "strata/models/nemochonk/read_geometry.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using fixture::Kv;
using namespace strata::nemochonk;

namespace {

const std::string p = "nemochonk.";
int failures = 0;

void check(bool ok, const std::string& what);
std::vector<Kv> get_nano_keys(bool with_mtp);
std::vector<Kv> replace(std::vector<Kv> kv, const Kv& by);
std::vector<Kv> remove(std::vector<Kv> kv, const std::string& key);
std::string read(const std::vector<Kv>& kv, Geometry& g);
int show_real_model(const std::string& shard);

void test_prompt_chunks() {
    using Chunks = std::vector<int>;
    check(split_into_chunks(5, 8, {}) == Chunks{5}, "a prompt smaller than a chunk");
    check(split_into_chunks(16, 8, {}) == Chunks{8, 8}, "whole chunks");
    check(split_into_chunks(17, 8, {}) == Chunks{6, 6, 5}, "chunks of about the same size");
    check(split_into_chunks(20, 8, {3, 12}) == Chunks{3, 5, 4, 8}, "one ends at each restore point");
    check(split_into_chunks(8, 8, {8}) == Chunks{8}, "none is empty");
}

void test_nano_shape() {
    Geometry g;
    const std::string err = read(get_nano_keys(false), g);
    check(err.empty(), "Nano's keys are read" + (err.empty() ? "" : ": " + err));
    check(g.n_layers() == 40 && g.n_mtp_layers == 0, "40 layers, no MTP block");
    check(g.count_layers(Mixer::Gdp) == 32 && g.count_layers(Mixer::Mqa) == 8, "32 GDP and 8 MQA mixers");
    check(g.count_layers(FeedForward::Moe) == 28 && g.count_layers(FeedForward::Dense) == 4 &&
              g.count_layers(FeedForward::None) == 8,
          "28 MoE and 4 dense feed-forward halves, 8 layers without one");
    check(g.layers[0].mixer == Mixer::Gdp && g.layers[0].ff == FeedForward::Dense &&
              g.layers[3].mixer == Mixer::Mqa && g.layers[3].ff == FeedForward::Moe &&
              g.layers[6].ff == FeedForward::None,
          "layers 0, 3 and 6 are GDP + dense, MQA + MoE and a mixer alone");
    // blk.0.ssm_conv1d.weight is 4 x 16896 in the file
    check(g.gdp_conv_channels() == 16896, "GDP's convolution has 16896 channels");
    check(g.gdp_state_floats() == 24 * 128 * 64, "GDP's state is 24 heads of 128 x 64");
    check(g.expert_scale == 3.16f && g.rms_eps > 0.99e-5 && g.rms_eps < 1.01e-5, "the numbers are read");
}

void test_mtp_file() {
    Geometry g;
    const std::string err = read(get_nano_keys(true), g);
    check(err.empty() && g.n_layers() == 40 && g.n_mtp_layers == 1,
          "the drafter's file: 40 trunk layers and 1 MTP block" + (err.empty() ? "" : ": " + err));
    check(read(replace(get_nano_keys(true), fixture::u32(p + "nextn_predict_layers", 41)), g).find(
              "leaves no trunk") != std::string::npos, "an MTP count that leaves no trunk is refused");
}

void test_refusals() {
    const std::vector<Kv> nano = get_nano_keys(false);
    Geometry g;
    const auto refuses = [&](const std::vector<Kv>& kv, const std::string& part) {
        const std::string err = read(kv, g);
        check(err.find(part) != std::string::npos, "refused: " + (err.empty() ? "(nothing) for " + part : err));
    };
    for (const Kv& k : nano)
        if (k.key != p + "context_length")
            refuses(remove(nano, k.key), k.key);
    refuses(replace(nano, fixture::str("general.architecture", "qwen4exp")), "requires 'nemochonk'");
    refuses(replace(nano, fixture::u32(p + "ssm.group_count", 40)), "ssm.group_count = 40, the kernels take 24");
    refuses(replace(nano, fixture::str(p + "router_bias_space", "logit")), "router_bias_space");
    refuses(replace(nano, fixture::u32(p + "expert_count", 256)), "expert_count = 256, the kernels take 512");
    refuses(replace(nano, fixture::u32(p + "expert_used_count", 8)), "expert_used_count = 8, the kernels take 10");
    refuses(replace(nano, fixture::u32s(p + "feed_forward_length", {12288, 0})), "each of the 40 blocks");
    std::vector<Kv> floor = nano;
    floor.push_back(fixture::f32(p + "ssm.decay_min", -20.0f));
    refuses(floor, "ssm.decay_min");
}

// ---- helpers

void check(bool ok, const std::string& what) {
    std::printf("  %-90s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    failures += !ok;
}

/// Gets Nano's metadata: the trunk file's, or the MTP drafter file's, which counts the drafter as a 41st block.
std::vector<Kv> get_nano_keys(bool with_mtp) {
    const uint64_t blocks = with_mtp ? 41 : 40;
    std::vector<uint64_t> kv_heads(blocks, 0), n_ff(blocks, 0), n_ff_exp(blocks, 4096);
    for (size_t mqa : {3, 7, 12, 17, 22, 27, 32, 36})
        kv_heads[mqa] = 1;
    for (size_t dense : {0, 1, 38, 39})
        n_ff[dense] = 12288;
    for (size_t no_moe : {0, 1, 2, 6, 11, 16, 21, 26, 31, 35, 38, 39})
        n_ff_exp[no_moe] = 0;
    if (with_mtp)
        kv_heads[40] = 1;
    std::vector<Kv> kv = {fixture::str("general.architecture", "nemochonk"),
                          fixture::u32(p + "block_count", blocks),
                          fixture::u32(p + "context_length", 1048576),
                          fixture::u32(p + "embedding_length", 3072),
                          fixture::u32(p + "vocab_size", 262144),
                          fixture::u32(p + "hyper_connection.count", 3),
                          fixture::f32(p + "attention.layer_norm_rms_epsilon", 1e-5f),
                          fixture::f32(p + "attention.layer_norm_epsilon", 1e-6f),
                          fixture::u32(p + "ssm.conv_kernel", 4),
                          fixture::u32(p + "ssm.group_count", 24),
                          fixture::u32(p + "ssm.state_size", 128),
                          fixture::u32(p + "ssm.time_step_rank", 24),
                          fixture::u32(p + "ssm.inner_size", 1536),
                          fixture::u32(p + "attention.head_count", 16),
                          fixture::u32(p + "attention.key_length", 256),
                          fixture::u32(p + "attention.value_length", 256),
                          fixture::u32(p + "attention.indexer.head_count", 4),
                          fixture::u32(p + "attention.indexer.key_length", 128),
                          fixture::u32(p + "attention.indexer.top_k", 2048),
                          fixture::u32(p + "expert_count", 512),
                          fixture::u32(p + "expert_used_count", 10),
                          fixture::u32(p + "expert_shared_count", 1),
                          fixture::u32(p + "moe_latent_size", 768),
                          fixture::f32(p + "expert_weights_scale", 3.16f),
                          fixture::u32(p + "expert_weights_norm", 1),   // a bool in the file; the fixture has none
                          fixture::u32(p + "expert_gating_func", 2),
                          fixture::str(p + "router_bias_space", "score"),
                          fixture::u32s(p + "attention.head_count_kv", kv_heads),
                          fixture::u32s(p + "feed_forward_length", n_ff),
                          fixture::u32s(p + "expert_feed_forward_length", n_ff_exp)};
    if (with_mtp)
        kv.push_back(fixture::u32(p + "nextn_predict_layers", 1));
    return kv;
}

std::vector<Kv> replace(std::vector<Kv> kv, const Kv& by) {
    for (Kv& k : kv)
        if (k.key == by.key)
            k = by;
    return kv;
}

std::vector<Kv> remove(std::vector<Kv> kv, const std::string& key) {
    std::erase_if(kv, [&](const Kv& k) { return k.key == key; });
    return kv;
}

/// Writes `kv` to a GGUF and reads its geometry back; returns read_geometry's problem.
std::string read(const std::vector<Kv>& kv, Geometry& g) {
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path path = fs::temp_directory_path() / ("nemochonk-geometry-test-" + std::to_string(now) + ".gguf");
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

int show_real_model(const std::string& shard) {
    try {
        const strata::GgufFile f(shard);
        Geometry g;
        const std::string err = read_geometry(f, g);
        if (!err.empty()) {
            std::printf("  refused: %s\n", err.c_str());
            return 1;
        }
        std::printf("  %lld layers (%lld GDP, %lld MQA; %lld MoE, %lld dense) + %lld MTP, vocab %lld, scale %g\n",
                    (long long) g.n_layers(), (long long) g.count_layers(Mixer::Gdp),
                    (long long) g.count_layers(Mixer::Mqa), (long long) g.count_layers(FeedForward::Moe),
                    (long long) g.count_layers(FeedForward::Dense), (long long) g.n_mtp_layers,
                    (long long) g.n_vocab, g.expert_scale);
        return 0;
    } catch (const std::exception& e) {
        std::printf("  refused: %s\n", e.what());
        return 1;
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--real")
        return show_real_model(argv[2]);
    test_prompt_chunks();
    test_nano_shape();
    test_mtp_file();
    test_refusals();
    std::printf("nemochonk_geometry_test: %s\n", failures ? "FAILED" : "PASS");
    return failures ? 1 : 0;
}
