// tests/nemochonk/make_synthetic_model.cpp - writes a Mistral 5 Nano model with random weights: the real one's layers,
// sizes and formats, so that the engine's speed and its split over several GPUs can be tested without the real model.
// What it answers means nothing.
//
//     make_synthetic_model OUT.gguf [LAYERS]
//     make_synthetic_model OUT.gguf drafter
//
// Tensors of the same shape share their bytes in the file, so all 40 layers (55 GB to the engine) take 4 GB of disk.
// The router's bias makes some experts popular: 256 tokens use about half of a layer's, as measured on Qwen3.8
// (docs/ENGINE_NOTES_RTX_3000.md).  Some small tensors are BF16, as in published MXFP4 files.  The other values are
// arbitrary, but keep every layer's output about as large as its input.
#include "strata/common/artifact/gguf_reader.hpp"
#include "strata/models/nemochonk/geometry.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace strata::nemochonk;

namespace {

constexpr uint32_t kF32 = 0, kQ8_0 = 8, kBf16 = 30, kMxfp4 = 39;
constexpr uint64_t kAlign = 32;
const std::string kPrefix = "nemochonk.";

/// A GGUF file whose tensors are written as they are added, and its directory at the end of `write`.
class ModelFile {
public:
    using Fill = std::function<void(std::vector<uint8_t>&)>;

    void add_string(const std::string& key, const std::string& value) {
        begin_value(key, 8);
        put_string(meta_, value);
    }
    void add_number(const std::string& key, uint32_t value) {
        begin_value(key, 4);
        put(meta_, value);
    }
    void add_number(const std::string& key, float value) {
        begin_value(key, 6);
        put(meta_, value);
    }
    void add_list(const std::string& key, const std::vector<uint32_t>& values) {
        begin_value(key, 9);
        put(meta_, (uint32_t) 4);
        put(meta_, (uint64_t) values.size());
        for (uint32_t v : values)
            put(meta_, v);
    }
    /// Adds a tensor whose bytes `fill` makes, unless one of the same `kind`, shape and type has made them already.
    void add_tensor(const std::string& name, const std::vector<uint64_t>& shape, uint32_t type, const std::string& kind,
                    const Fill& fill) {
        strata::TensorInfo info;
        info.shape = shape;
        info.type = type;
        std::string key = kind + "/" + std::to_string(type);
        for (uint64_t d : shape)
            key += "/" + std::to_string(d);
        const auto [data, is_new] = data_.try_emplace(key);
        if (is_new) {
            data->second = {bytes_, fill, strata::tensor_payload_bytes(info)};
            bytes_ += (data->second.bytes + kAlign - 1) / kAlign * kAlign;
        }
        put_string(directory_, name);
        put(directory_, (uint32_t) shape.size());
        for (uint64_t d : shape)
            put(directory_, d);
        put(directory_, type);
        put(directory_, data->second.at);
        ++n_tensors_;
    }
    bool write(const std::string& path) const {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        std::vector<uint8_t> head;
        put(head, 0x46554747u);
        put(head, 3u);
        put(head, n_tensors_);
        put(head, n_values_);
        head.insert(head.end(), meta_.begin(), meta_.end());
        head.insert(head.end(), directory_.begin(), directory_.end());
        head.resize((head.size() + kAlign - 1) / kAlign * kAlign);
        f.write((const char*) head.data(), (std::streamsize) head.size());
        for (const auto& [key, data] : data_) {
            std::vector<uint8_t> bytes((size_t) data.bytes);
            data.fill(bytes);
            f.seekp((std::streamoff) (head.size() + data.at));
            f.write((const char*) bytes.data(), (std::streamsize) bytes.size());
        }
        return f.good();
    }

private:
    struct Data {
        uint64_t at = 0;
        Fill fill;
        uint64_t bytes = 0;
    };
    template <class T> static void put(std::vector<uint8_t>& to, const T& v) {
        to.insert(to.end(), (const uint8_t*) &v, (const uint8_t*) (&v + 1));
    }
    static void put_string(std::vector<uint8_t>& to, const std::string& s) {
        put(to, (uint64_t) s.size());
        to.insert(to.end(), s.begin(), s.end());
    }
    void begin_value(const std::string& key, uint32_t type) {
        put_string(meta_, key);
        put(meta_, type);
        ++n_values_;
    }

    std::vector<uint8_t> meta_, directory_;
    std::map<std::string, Data> data_;
    uint64_t n_values_ = 0, n_tensors_ = 0, bytes_ = 0;
};

std::mt19937_64 rng(5);

/// Makes values with `make`.
template <class Make> ModelFile::Fill make_floats(Make make) {
    return [make](std::vector<uint8_t>& bytes) mutable {
        for (size_t i = 0; i < bytes.size() / 4; ++i) {
            const float v = make(i);
            std::memcpy(&bytes[i * 4], &v, 4);
        }
    };
}
/// Makes the upper halves of the F32 values that `fill` makes.
ModelFile::Fill make_bf16(const ModelFile::Fill& fill) {
    return [fill](std::vector<uint8_t>& bytes) {
        std::vector<uint8_t> wide(bytes.size() * 2);
        fill(wide);
        for (size_t i = 0; i < bytes.size(); i += 2)
            std::memcpy(&bytes[i], &wide[2 * i + 2], 2);
    };
}
ModelFile::Fill make_normal(float spread) {
    std::normal_distribution<float> normal(0.0f, spread);
    return make_floats([normal](size_t) mutable { return normal(rng); });
}
ModelFile::Fill make_equal(float value) {
    return make_floats([value](size_t) { return value; });
}

void fill_randomly(std::vector<uint8_t>& bytes) {
    for (size_t i = 0; i + 8 <= bytes.size(); i += 8) {
        const uint64_t v = rng();
        std::memcpy(&bytes[i], &v, 8);
    }
}
/// Makes Q8_0 rows of `n_in` weights that turn inputs of size 1 into outputs of size 1; rows from `zero_from` on are 0.
ModelFile::Fill make_q8_0(int64_t n_in, int64_t zero_from = INT64_MAX) {
    return [n_in, zero_from](std::vector<uint8_t>& bytes) {
        fill_randomly(bytes);
        int exponent = 0;
        const float mantissa = std::frexp(1.0f / (74.0f * std::sqrt((float) n_in)), &exponent);   // 74: int8's spread
        // as FP16
        const uint16_t zero = 0, scale = (uint16_t) ((exponent + 14) << 10 | (int) ((mantissa * 2 - 1) * 1024));
        for (size_t at = 0; at < bytes.size(); at += 34)
            std::memcpy(&bytes[at], (int64_t) at / 34 / (n_in / 32) < zero_from ? &scale : &zero, 2);
    };
}
/// Makes MXFP4 blocks whose scale is 2^`exponent`.
ModelFile::Fill make_mxfp4(int exponent) {
    return [exponent](std::vector<uint8_t>& bytes) {
        fill_randomly(bytes);
        for (size_t at = 0; at < bytes.size(); at += 17)
            bytes[at] = (uint8_t) (127 + exponent);
    };
}

class SyntheticModel {
public:
    void add_metadata(const std::vector<Layer>& layers) {
        const auto number = [&](const char* key, int64_t v) { file_.add_number(kPrefix + key, (uint32_t) v); };
        file_.add_string("general.architecture", "nemochonk");
        number("block_count", (int64_t) layers.size());
        number("context_length", 1048576);
        number("embedding_length", g_.n_embd);
        number("vocab_size", g_.n_vocab);
        number("hyper_connection.count", g_.streams);
        file_.add_number(kPrefix + "attention.layer_norm_rms_epsilon", (float) g_.rms_eps);
        file_.add_number(kPrefix + "attention.layer_norm_epsilon", (float) g_.indexer_eps);
        number("ssm.conv_kernel", g_.gdp_taps);
        number("ssm.group_count", g_.gdp_heads);
        number("ssm.time_step_rank", g_.gdp_heads);
        number("ssm.state_size", g_.gdp_key_dim);
        number("ssm.inner_size", g_.gdp_heads * g_.gdp_value_dim);
        number("attention.head_count", g_.n_head);
        number("attention.key_length", g_.head_dim);
        number("attention.value_length", g_.head_dim);
        number("attention.indexer.head_count", g_.idx_heads);
        number("attention.indexer.key_length", g_.idx_key_dim);
        number("attention.indexer.top_k", g_.idx_top_k);
        number("moe_latent_size", g_.latent_dim);
        number("expert_count", g_.n_expert);
        number("expert_used_count", g_.n_expert_used);
        number("expert_shared_count", 1);
        file_.add_number(kPrefix + "expert_weights_scale", g_.expert_scale);
        number("expert_weights_norm", 1);
        number("expert_gating_func", 2);
        file_.add_string(kPrefix + "router_bias_space", "score");
        std::vector<uint32_t> kv_heads, n_ff, n_ff_exp;
        for (const Layer& l : layers) {
            kv_heads.push_back(l.mixer == Mixer::Mqa);
            n_ff.push_back(l.ff == FeedForward::Dense ? (uint32_t) g_.n_ff : 0);
            n_ff_exp.push_back(l.ff == FeedForward::Moe ? (uint32_t) g_.n_ff_exp : 0);
        }
        file_.add_list(kPrefix + "attention.head_count_kv", kv_heads);
        file_.add_list(kPrefix + "feed_forward_length", n_ff);
        file_.add_list(kPrefix + "expert_feed_forward_length", n_ff_exp);
    }
    void add_trunk(const std::vector<Layer>& layers) {
        for (size_t l = 0; l < layers.size(); ++l)
            add_layer("blk." + std::to_string(l) + ".", layers[l]);
        add_floats("hc_head_read.weight", {g_.streams}, make_equal(0.5f));
        add_floats("output_norm.weight", {g_.n_embd}, make_equal(1.0f));
        // (it writes only tokens that TokenCensus counts as common, as it mostly is with real text)
        file_.add_tensor("output.weight", {(uint64_t) g_.n_embd, (uint64_t) g_.n_vocab}, kQ8_0, "head",
                         make_q8_0(g_.n_embd, 65536));
        add_matrix("token_embd.weight", g_.n_vocab, g_.n_embd);
    }
    void add_drafter() {
        const std::string p = "blk.40.";
        for (const char* name : {"nextn.enorm", "nextn.hnorm", "nextn.shared_head_norm", "attn_norm", "ffn_norm"})
            add_floats(p + name + ".weight", {g_.n_embd}, make_equal(1.0f));
        add_matrix(p + "nextn.eh_proj.weight", g_.n_embd, 2 * g_.n_embd);
        add_mqa(p);
        add_experts(p);
    }
    bool write(const std::string& path) const { return file_.write(path); }

private:
    void add_floats(const std::string& name, const std::vector<int64_t>& shape, const ModelFile::Fill& fill,
                    bool is_bf16 = false) {
        const std::string kind = name.starts_with("blk.") ? name.substr(name.find('.', 4) + 1) : name;
        file_.add_tensor(name, {shape.begin(), shape.end()}, is_bf16 ? kBf16 : kF32, kind,
                         is_bf16 ? make_bf16(fill) : fill);
    }
    void add_matrix(const std::string& name, int64_t n_out, int64_t n_in) {
        file_.add_tensor(name, {(uint64_t) n_in, (uint64_t) n_out}, kQ8_0, "matrix", make_q8_0(n_in));
    }
    void add_layer(const std::string& p, const Layer& layer) {
        add_residual(p, "hc_attn", "attn_norm");
        if (layer.mixer == Mixer::Gdp)
            add_gdp(p);
        else
            add_mqa(p);
        if (layer.ff == FeedForward::None)
            return;
        add_residual(p, "hc_ffn", "ffn_norm");
        if (layer.ff == FeedForward::Dense) {
            add_matrix(p + "ffn_up.weight", g_.n_ff, g_.n_embd);
            add_matrix(p + "ffn_down.weight", g_.n_embd, g_.n_ff);
            return;
        }
        add_floats(p + "hc_moe_read.weight", {g_.streams}, make_equal(0.5f));
        add_experts(p);
    }
    void add_residual(const std::string& p, const std::string& half, const std::string& norm) {
        add_floats(p + half + "_read.weight", {g_.streams}, make_equal(0.5f));
        add_floats(p + norm + ".weight", {g_.n_embd}, make_equal(1.0f));
        add_floats(p + half + "_mix.weight", {g_.streams, g_.streams},
                   make_floats([](size_t i) { return i % 4 == 0 ? 0.9f : 0.05f; }), true);
        add_floats(p + half + "_write.weight", {g_.streams}, make_equal(0.3f));
    }
    void add_gdp(const std::string& p) {
        const int64_t N = g_.n_embd, heads = g_.gdp_heads, keys = heads * g_.gdp_key_dim,
                      width = heads * g_.gdp_value_dim;
        add_matrix(p + "attn_q.weight", keys, N);
        add_matrix(p + "attn_k.weight", kGdpUpdates * keys, N);
        add_matrix(p + "attn_v.weight", kGdpUpdates * width, N);
        add_matrix(p + "ssm_alpha.weight", heads, N);
        add_matrix(p + "ssm_beta.weight", kGdpUpdates * heads, N);
        add_matrix(p + "attn_gate.weight", width, N);
        add_matrix(p + "attn_output.weight", N, width);
        add_floats(p + "ssm_conv1d.weight", {g_.gdp_taps, g_.gdp_conv_channels()}, make_normal(0.3f));
        add_floats(p + "ssm_dt.bias", {heads}, make_equal(0.0f));
        add_floats(p + "ssm_a.weight", {heads}, make_equal(0.0f));
        add_floats(p + "ssm_norm.weight", {width}, make_equal(1.0f));
    }
    void add_mqa(const std::string& p) {
        const int64_t N = g_.n_embd, width = g_.n_head * g_.head_dim;
        add_matrix(p + "attn_q.weight", width, N);
        add_matrix(p + "attn_k.weight", g_.head_dim, N);
        add_matrix(p + "attn_v.weight", g_.head_dim, N);
        add_matrix(p + "attn_output.weight", N, width);
        add_matrix(p + "indexer.attn_q_b.weight", g_.idx_heads * g_.idx_key_dim, N);
        add_matrix(p + "indexer.attn_k.weight", g_.idx_key_dim, N);
        add_floats(p + "indexer.proj.weight", {N, g_.idx_heads}, make_normal(0.02f), true);
        add_floats(p + "indexer.q_norm.weight", {N}, make_equal(1.0f));
        add_floats(p + "indexer.q_norm.bias", {N}, make_equal(0.0f));
        add_floats(p + "indexer.k_norm.weight", {g_.idx_key_dim}, make_equal(1.0f));
        add_floats(p + "indexer.k_norm.bias", {g_.idx_key_dim}, make_equal(0.0f));
    }
    void add_experts(const std::string& p) {
        const int64_t N = g_.n_embd;
        add_matrix(p + "ffn_up_shexp.weight", g_.n_ff_exp, N);
        add_matrix(p + "ffn_down_shexp.weight", N, g_.n_ff_exp);
        add_floats(p + "ffn_pre_exp_norm.weight", {N}, make_equal(1.0f));
        add_floats(p + "ffn_gate_inp.weight", {N, g_.n_expert}, make_normal(1.0f / std::sqrt((float) N)));
        add_floats(p + "exp_probs_b.bias", {g_.n_expert}, make_normal(kPopularity));
        add_floats(p + "ffn_routed_norm.weight", {g_.latent_dim}, make_equal(1.0f));
        add_matrix(p + "ffn_latent_down.weight", g_.latent_dim, N);
        add_matrix(p + "ffn_latent_up.weight", N, g_.latent_dim);
        const auto add = [&](const char* name, int64_t n_out, int64_t n_in, int exponent) {
            file_.add_tensor(p + name, {(uint64_t) n_in, (uint64_t) n_out, (uint64_t) g_.n_expert}, kMxfp4, "experts",
                             make_mxfp4(exponent));
        };
        add("ffn_up_exps.weight", g_.n_ff_exp, g_.latent_dim, -6);
        add("ffn_down_exps.weight", g_.latent_dim, g_.n_ff_exp, -8);
    }

    /// The spread of exp_probs_b, beside 0.2 of the sigmoids it is added to.
    static constexpr float kPopularity = 0.08f;
    const Geometry g_;
    ModelFile file_;
};

/// Gets the first `count` of Mistral 5 Nano's layers.
std::vector<Layer> get_nano_layers(size_t count) {
    std::vector<Layer> layers(40, {Mixer::Gdp, FeedForward::Moe});
    for (size_t l : {3, 7, 12, 17, 22, 27, 32, 36})
        layers[l].mixer = Mixer::Mqa;
    for (size_t l : {2, 6, 11, 16, 21, 26, 31, 35})
        layers[l].ff = FeedForward::None;
    for (size_t l : {0, 1, 38, 39})
        layers[l].ff = FeedForward::Dense;
    layers.resize(std::min(count, layers.size()));
    return layers;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string which = argc > 2 ? argv[2] : "40";
    if (argc < 2 || (which != "drafter" && std::atoi(which.c_str()) < 1)) {
        std::fprintf(stderr, "usage: make_synthetic_model OUT.gguf [LAYERS | drafter]\n");
        return 2;
    }
    SyntheticModel model;
    const std::vector<Layer> layers = get_nano_layers((size_t) std::atoi(which.c_str()));
    if (which == "drafter") {
        model.add_drafter();
    } else {
        model.add_metadata(layers);
        model.add_trunk(layers);
    }
    if (model.write(argv[1]))
        return 0;
    std::fprintf(stderr, "error: %s could not be written\n", argv[1]);
    return 1;
}
