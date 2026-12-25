// src/models/nemochonk/weights.cpp - see include/strata/models/nemochonk/weights.hpp.
#include "strata/models/nemochonk/weights.hpp"

#include "strata/base/gpu/runtime.hpp"
#include "strata/base/settings.hpp"
#include "strata/common/artifact/gguf_split.hpp"
#include "strata/common/kernels/quantize_weights.hpp"
#include "strata/models/nemochonk/read_geometry.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <stdexcept>

namespace strata::nemochonk {
namespace {

constexpr uint32_t kF32 = 0, kQ8_0 = 8, kBf16 = 30, kMxfp4 = 39, kNvfp4 = 40;
constexpr uint64_t kAlign = 256;
constexpr uint64_t kStagingBytes = 32ull << 20;   ///< the piece of BF16 weights that is converted at a time

/// Gets the bytes of a row of `n` weights in a file.
size_t get_row_bytes(uint32_t type, int64_t n) {
    return type == kF32 ? (size_t) n * 4 : type == kBf16 ? (size_t) n * 2 : kernels::iq_row_bytes((int) type, n);
}

}  // namespace

/// Finds the tensors of a load, places them in the GPU buffer, and fills it once every tensor has its place.  Throws
/// std::runtime_error with the reason when the file does not hold what the kernels need.
class Weights::Loader {
public:
    explicit Loader(Weights& w) : w_(w) {}

    /// Opens the parts of GGUF file `path`, whose tensors `find` then finds, and no others.
    void open(const std::string& path) {
        tensors_.clear();
        const size_t first = w_.files_.size();
        for (const std::string& part : gguf_split_paths(path)) {
            w_.files_.push_back(std::make_unique<GgufFile>(part, w_.files_.size() > first ? w_.files_[first].get()
                                                                                          : nullptr));
            const GgufFile& file = *w_.files_.back();
            for (const TensorInfo& t : file.tensors())
                tensors_[t.name] = {&t, &file, w_.files_.size() - 1};
        }
    }
    /// Finds the start of the names of the layer that holds tensor `name` ("blk.40.").
    std::string find_layer_of(const std::string& name) const {
        for (const auto& [full, tensor] : tensors_)
            if (full.starts_with("blk.") && full.ends_with("." + name))
                return full.substr(0, full.size() - name.size());
        throw std::runtime_error("the file has no " + name);
    }

    /// Finds a tensor of shape `shape` (its first dimension varies fastest).
    const Tensor& find(const std::string& name, const std::vector<int64_t>& shape) const {
        const auto it = tensors_.find(name);
        if (it == tensors_.end())
            throw std::runtime_error("the model has no " + name);
        const std::vector<uint64_t>& dims = it->second.info->shape;
        bool same = dims.size() >= shape.size();
        for (size_t i = 0; i < dims.size(); ++i)
            same &= dims[i] == (i < shape.size() ? (uint64_t) shape[i] : 1);
        if (!same)
            throw std::runtime_error(name + " has another shape than this engine's kernels");
        return it->second;
    }

    void place_floats(const float*& at, const std::string& name, const std::vector<int64_t>& shape) {
        const Tensor& t = find(name, shape);
        if (t.info->type != kF32)
            throw std::runtime_error(name + " is " + t.info->type_name() + ", this engine takes F32 there");
        copies_.push_back({t.data(), t.info->elements() * 4, reserve(t.info->elements() * 4), false});
        pointers_.push_back({(const void**) &at, copies_.back().to});
    }

    /// Places the matrices `names`, of `n_in` columns, one after the other as one of the rows of all of them.
    void place_matrix(Matrix& m, const std::vector<std::pair<std::string, int64_t>>& names, int64_t n_in) {
        uint64_t rows = 0;
        std::vector<const Tensor*> parts;
        for (const auto& [name, n_out] : names) {
            parts.push_back(&find(name, {n_in, n_out}));
            rows += (uint64_t) n_out;
            if (parts.back()->info->type != parts[0]->info->type)
                throw std::runtime_error(name + " and " + names[0].first + " have different formats");
        }
        const uint32_t type = parts[0]->info->type;
        const bool converts = type == kBf16 && !keeps_bf16_;
        w_.has_converted_ = w_.has_converted_ || converts;
        m.type = (int) (converts ? kQ8_0 : type);
        // (only experts have kernels for MXFP4; NVFP4 matrices have a scale of their own, which nothing here reads)
        if (type != kBf16 && (!kernels::iq_supported(m.type) || type == kMxfp4 || type == kNvfp4))
            throw std::runtime_error(names[0].first + " is " + parts[0]->info->type_name() +
                                     ", which no kernel of this engine takes");
        m.n_in = (int) n_in;
        m.n_out = (int) rows;
        uint64_t to = reserve(rows * get_row_bytes((uint32_t) m.type, n_in));
        pointers_.push_back({(const void**) &m.rows, to});
        for (const Tensor* t : parts) {
            copies_.push_back({t->data(), t->info->elements() / (uint64_t) n_in * get_row_bytes(type, n_in), to,
                               converts});
            to += t->info->elements() / (uint64_t) n_in * get_row_bytes((uint32_t) m.type, n_in);
        }
    }

    /// Places the attention of the layer whose tensors' names start with `p`.
    void place_mqa(MqaWeights& w, const std::string& p, const Geometry& g) {
        const int64_t N = g.n_embd;
        const int64_t width = g.n_head * g.head_dim, index_width = g.idx_heads * g.idx_key_dim;
        place_matrix(w.q, {{p + "attn_q.weight", width}}, N);
        place_matrix(w.k, {{p + "attn_k.weight", g.head_dim}}, N);
        place_matrix(w.v, {{p + "attn_v.weight", g.head_dim}}, N);
        place_matrix(w.out, {{p + "attn_output.weight", N}}, width);
        place_matrix(w.index_q, {{p + "indexer.attn_q_b.weight", index_width}}, N);
        place_matrix(w.index_k, {{p + "indexer.attn_k.weight", g.idx_key_dim}}, N);
        place_floats(w.index_heads, p + "indexer.proj.weight", {N, g.idx_heads});
        place_floats(w.index_q_norm, p + "indexer.q_norm.weight", {N});
        place_floats(w.index_q_bias, p + "indexer.q_norm.bias", {N});
        place_floats(w.index_k_norm, p + "indexer.k_norm.weight", {g.idx_key_dim});
        place_floats(w.index_k_bias, p + "indexer.k_norm.bias", {g.idx_key_dim});
    }

    /// Places the shared expert of the layer whose tensors' names start with `p` and what its routed experts need
    /// beside their own weights, whose places in the files go to `e`.
    void place_experts(LayerWeights& w, const std::string& p, const Geometry& g, core::ExpertFileLayout& e) {
        const int64_t N = g.n_embd;
        place_matrix(w.ff_up, {{p + "ffn_up_shexp.weight", g.n_ff_exp}}, N);
        place_matrix(w.ff_down, {{p + "ffn_down_shexp.weight", N}}, g.n_ff_exp);
        place_floats(w.moe.norm, p + "ffn_pre_exp_norm.weight", {N});
        place_floats(w.moe.router, p + "ffn_gate_inp.weight", {N, g.n_expert});
        place_floats(w.moe.router_bias, p + "exp_probs_b.bias", {g.n_expert});
        place_floats(w.moe.routed_norm, p + "ffn_routed_norm.weight", {g.latent_dim});
        place_matrix(w.moe.latent_down, {{p + "ffn_latent_down.weight", g.latent_dim}}, N);
        place_matrix(w.moe.latent_up, {{p + "ffn_latent_up.weight", N}}, g.latent_dim);
        const Tensor& up = find(p + "ffn_up_exps.weight", {g.latent_dim, g.n_ff_exp, g.n_expert});
        const Tensor& down = find(p + "ffn_down_exps.weight", {g.n_ff_exp, g.latent_dim, g.n_expert});
        if (up.info->type == kNvfp4 || down.info->type == kNvfp4 ||
            !kernels::native_expert_supported((int) up.info->type, (int) down.info->type, g.latent_dim, g.n_ff_exp))
            throw std::runtime_error(p + "ffn_*_exps are " + up.info->type_name() + " and " +
                                     down.info->type_name() + ", which no kernel of this engine takes together");
        w.moe.expert = kernels::native_relu_expert_layout((int) up.info->type, (int) down.info->type, g.latent_dim,
                                                          g.n_ff_exp, kReluLimit);
        e.n_exp = (int) g.n_expert;
        e.blob = w.moe.expert.bytes;
        const uint64_t up_bytes = w.moe.expert.down_off;
        const auto place_expert = [&](int matrix, const Tensor& t, uint64_t at, uint64_t bytes) {
            e.file[matrix] = (int) t.file_index;
            e.off[matrix] = t.file->data_start() + t.info->offset;
            e.bytes[matrix] = e.stride[matrix] = bytes;
            e.tr[matrix] = at;
        };
        place_expert(1, up, 0, up_bytes);
        place_expert(2, down, up_bytes, e.blob - up_bytes);
    }

    void place_drafter(DrafterWeights& w, const Geometry& g, core::ExpertFileLayout& experts) {
        const int64_t N = g.n_embd;
        const std::string p = find_layer_of("nextn.eh_proj.weight");
        place_floats(w.embedding_norm, p + "nextn.enorm.weight", {N});
        place_floats(w.hidden_norm, p + "nextn.hnorm.weight", {N});
        place_floats(w.out_norm, p + "nextn.shared_head_norm.weight", {N});
        place_matrix(w.join, {{p + "nextn.eh_proj.weight", N}}, 2 * N);
        place_floats(w.layer.mixer.norm, p + "attn_norm.weight", {N});
        place_floats(w.layer.ff.norm, p + "ffn_norm.weight", {N});
        place_mqa(w.layer.mqa, p, g);
        place_experts(w.layer, p, g, experts);
    }

    /// Copies every placed tensor to the GPU.
    void fill() {
        w_.gpu_bytes_ = bytes_;
        w_.memory_ = core::gpu_alloc((size_t) bytes_, "Dense weights");
        void* const staging = core::gpu_alloc((size_t) kStagingBytes, "Weights being converted");
        const bool has_memory = w_.memory_ && staging;
        bool ok = has_memory;
        for (const Copy& c : copies_) {
            uint8_t* to = (uint8_t*) w_.memory_ + c.to;
            for (uint64_t at = 0; ok && at < c.bytes; at += kStagingBytes) {
                const uint64_t n = std::min(kStagingBytes, c.bytes - at);
                if (c.converts) {
                    ok = core::gpu_copy(staging, c.from + at, (size_t) n);
                    kernels::quantize_weights_q8_0((const uint16_t*) staging, to + at / 64 * 34, (int64_t) (n / 64),
                                                   nullptr);
                    ok = ok && core::gpu_stream_synchronize(nullptr);   // the next piece overwrites the staging buffer
                } else {
                    ok = core::gpu_copy(to + at, c.from + at, (size_t) n);
                }
            }
        }
        core::gpu_free(staging);
        if (!has_memory)
            throw std::runtime_error("the GPU has no room for the " + std::to_string(bytes_ >> 20) +
                                     " MiB of dense weights");
        if (!ok)
            throw std::runtime_error("copying the weights to the GPU failed");
        for (const Pointer& p : pointers_)
            *p.at = (const uint8_t*) w_.memory_ + p.to;
    }

private:
    struct Copy {
        const uint8_t* from;
        uint64_t bytes, to;
        bool converts;   ///< from BF16 to Q8_0
    };
    struct Pointer {
        const void** at;
        uint64_t to;
    };
    uint64_t reserve(uint64_t bytes) {
        const uint64_t at = bytes_;
        bytes_ += (bytes + kAlign - 1) / kAlign * kAlign;
        return at;
    }

    Weights& w_;
    const bool keeps_bf16_ = settings().is_on("keep-bf16", false);
    std::map<std::string, Tensor> tensors_;
    std::vector<Copy> copies_;
    std::vector<Pointer> pointers_;
    uint64_t bytes_ = 0;
};

Weights::~Weights() { core::gpu_free(memory_); }

bool Weights::load(const std::string& path, const std::string& drafter, std::string& err) {
    try {
        Loader loader(*this);
        loader.open(path);
        err = read_geometry(*files_[0], geometry_);
        if (!err.empty())
            return false;
        const Geometry& g = geometry_;
        const int64_t N = g.n_embd, heads = g.gdp_heads, gdp_width = heads * g.gdp_value_dim;
        const auto place_residual = [&](ResidualWeights& r, const std::string& p, const char* half, const char* norm) {
            loader.place_floats(r.read, p + half + "_read.weight", {g.streams});
            loader.place_floats(r.norm, p + norm, {N});
            loader.place_floats(r.mix, p + half + "_mix.weight", {g.streams, g.streams});
            loader.place_floats(r.write, p + half + "_write.weight", {g.streams});
        };
        layers_.resize(g.layers.size());   // (the loader keeps pointers into it)
        experts_.resize(g.layers.size());
        for (size_t l = 0; l < layers_.size(); ++l) {
            LayerWeights& w = layers_[l];
            const std::string p = "blk." + std::to_string(l) + ".";
            place_residual(w.mixer, p, "hc_attn", "attn_norm.weight");
            if (g.layers[l].mixer == Mixer::Gdp) {
                loader.place_matrix(w.gdp.qkv, {{p + "attn_q.weight", heads * g.gdp_key_dim},
                                                {p + "attn_k.weight", kGdpUpdates * heads * g.gdp_key_dim},
                                                {p + "attn_v.weight", kGdpUpdates * gdp_width}}, N);
                loader.place_matrix(w.gdp.alpha, {{p + "ssm_alpha.weight", heads}}, N);
                loader.place_matrix(w.gdp.beta, {{p + "ssm_beta.weight", kGdpUpdates * heads}}, N);
                loader.place_matrix(w.gdp.gate, {{p + "attn_gate.weight", gdp_width}}, N);
                loader.place_matrix(w.gdp.out, {{p + "attn_output.weight", N}}, gdp_width);
                loader.place_floats(w.gdp.conv, p + "ssm_conv1d.weight", {g.gdp_taps, g.gdp_conv_channels()});
                loader.place_floats(w.gdp.dt, p + "ssm_dt.bias", {heads});
                loader.place_floats(w.gdp.decay, p + "ssm_a.weight", {heads});
                loader.place_floats(w.gdp.norm, p + "ssm_norm.weight", {gdp_width});
            } else {
                loader.place_mqa(w.mqa, p, g);
            }
            if (g.layers[l].ff == FeedForward::None)
                continue;
            place_residual(w.ff, p, "hc_ffn", "ffn_norm.weight");
            if (g.layers[l].ff == FeedForward::Dense) {
                loader.place_matrix(w.ff_up, {{p + "ffn_up.weight", g.n_ff}}, N);
                loader.place_matrix(w.ff_down, {{p + "ffn_down.weight", N}}, g.n_ff);
                continue;
            }
            loader.place_floats(w.moe.read, p + "hc_moe_read.weight", {g.streams});
            loader.place_experts(w, p, g, experts_[l]);
        }
        loader.place_floats(head_read_, "hc_head_read.weight", {g.streams});
        loader.place_floats(head_norm_, "output_norm.weight", {N});
        loader.place_matrix(head_, {{"output.weight", g.n_vocab}}, N);
        const Tensor& embedding = loader.find("token_embd.weight", {N, g.n_vocab});
        if (!kernels::embed_type_supported((int) embedding.info->type))
            throw std::runtime_error(std::string("token_embd.weight is ") + embedding.info->type_name() +
                                     ", which this engine cannot read");
        embedding_ = embedding.info;
        embedding_rows_ = embedding.data();
        if (!drafter.empty()) {
            loader.open(drafter);
            loader.place_drafter(drafter_, g, experts_.emplace_back());
            has_drafter_ = true;
        }
        loader.fill();
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

void Weights::copy_embeddings(const int32_t* tokens, int n, uint8_t* out) const {
    const size_t row = get_embedding_bytes();
    for (int i = 0; i < n; ++i)
        std::memcpy(out + (size_t) i * row, embedding_rows_ + (size_t) tokens[i] * row, row);
}

size_t Weights::get_embedding_bytes() const { return get_row_bytes(embedding_->type, geometry_.n_embd); }

std::vector<std::string> Weights::get_file_paths() const {
    std::vector<std::string> paths;
    for (const std::unique_ptr<GgufFile>& f : files_)
        paths.push_back(f->path());
    return paths;
}

std::vector<core::ExpertFileLayout> Weights::get_expert_files() const { return experts_; }

}  // namespace strata::nemochonk
