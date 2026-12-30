// src/models/common/dense_weights.cpp - see include/strata/models/common/dense_weights.hpp.
#include "strata/models/common/dense_weights.hpp"

#include "strata/base/gpu/runtime.hpp"
#include "strata/common/artifact/gguf_split.hpp"
#include "strata/common/kernels/iq_kernels.hpp"
#include "strata/common/kernels/quantize_weights.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace strata::models {
namespace {

constexpr uint32_t kF32 = 0, kQ8_0 = 8, kBf16 = 30, kMxfp4 = 39, kNvfp4 = 40;
constexpr uint64_t kAlign = 256;
constexpr uint64_t kStagingBytes = 32ull << 20;   ///< the piece of BF16 weights that is converted at a time

/// Gets the bytes of a row of `n` weights.
size_t get_row_bytes(uint32_t type, int64_t n) {
    return type == kBf16 ? (size_t) n * 2 : kernels::iq_row_bytes((int) type, n);
}

}  // namespace

DenseWeights::~DenseWeights() {
    for (const auto& [id, block] : blocks_)
        core::gpu_free(block.memory);
}

uint64_t DenseWeights::get_gpu_bytes() const {
    uint64_t bytes = 0;
    for (const auto& [id, block] : blocks_)
        bytes += block.bytes;
    return bytes;
}

const GgufFile& DenseWeights::open(const std::string& path) {
    const size_t first = files_.size();
    for (const std::string& part : gguf_split_paths(path)) {
        files_.push_back(std::make_unique<GgufFile>(part, files_.size() > first ? files_[first].get() : nullptr));
        const GgufFile& file = *files_.back();
        for (const TensorInfo& t : file.tensors())
            tensors_.insert({t.name, {&t, &file, files_.size() - 1}});
    }
    return *files_[first];
}

int64_t DenseWeights::find_rows(const std::string& name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end() || it->second.info->shape.size() < 2)
        throw std::runtime_error("the model has no matrix " + name);
    return (int64_t) it->second.info->shape[1];
}

std::string DenseWeights::find_layer_of(const std::string& name) const {
    for (const auto& [full, tensor] : tensors_)
        if (full.starts_with("blk.") && full.ends_with("." + name))
            return full.substr(0, full.size() - name.size());
    throw std::runtime_error("the file has no " + name);
}

const DenseWeights::Tensor& DenseWeights::find(const std::string& name, const std::vector<int64_t>& shape) const {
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

void DenseWeights::place_floats(const float*& at, const std::string& name, const std::vector<int64_t>& shape) {
    const Tensor& t = find(name, shape);
    const bool is_bf16 = t.info->type == kBf16;
    if (t.info->type != kF32 && !is_bf16)
        throw std::runtime_error(name + " is " + t.info->type_name() + ", this engine takes F32 or BF16 there");
    const uint64_t n = t.info->elements();
    copies_.push_back({t.data(), n * (is_bf16 ? 2 : 4), reserve(n * 4), is_bf16 ? Copy::Widened : Copy::AsIs});
    pointers_.push_back({(const void**) &at, copies_.back().to});
}

void DenseWeights::place_matrix(Matrix& m, const std::vector<std::pair<std::string, int64_t>>& names, int64_t n_in) {
    const TensorInfo& first = *find(names[0].first, {n_in, names[0].second}).info;
    const bool converts = first.type == kBf16 && !keeps_bf16_;
    // (only experts have kernels for MXFP4; NVFP4 matrices have a scale of their own, which nothing here reads)
    if (first.type != kBf16 && (!kernels::iq_supported((int) first.type) || first.type == kMxfp4 ||
                                first.type == kNvfp4))
        throw std::runtime_error(first.name + " is " + first.type_name() + ", which no kernel of this engine takes");
    has_converted_ |= converts;
    m = {nullptr, (int) (converts ? kQ8_0 : first.type), (int) n_in, 0};
    for (const auto& [name, n_out] : names)
        m.n_out += (int) n_out;
    const uint64_t row_in_file = get_row_bytes(first.type, n_in), row = get_row_bytes((uint32_t) m.type, n_in);
    uint64_t to = reserve((uint64_t) m.n_out * row);
    pointers_.push_back({(const void**) &m.rows, to});
    for (const auto& [name, n_out] : names) {
        const Tensor& t = find(name, {n_in, n_out});
        if (t.info->type != first.type)
            throw std::runtime_error(name + " and " + first.name + " have different formats");
        copies_.push_back({t.data(), (uint64_t) n_out * row_in_file, to, converts ? Copy::Quantized : Copy::AsIs});
        to += (uint64_t) n_out * row;
    }
}

void DenseWeights::set_embedding(const std::string& name, int64_t n_embd, int64_t n_vocab) {
    embedding_ = find(name, {n_embd, n_vocab});
    if (!kernels::embed_type_supported(get_embedding_type()))
        throw std::runtime_error(name + " is " + embedding_.info->type_name() + ", which this engine cannot read");
}

void DenseWeights::fill(int64_t block) {
    const std::vector<Copy> copies = std::exchange(copies_, {});
    const std::vector<Pointer> pointers = std::exchange(pointers_, {});
    const uint64_t bytes = std::exchange(placed_bytes_, 0);
    const bool converts = std::any_of(copies.begin(), copies.end(), [](const Copy& c) {
        return c.how == Copy::Quantized;
    });
    uint8_t* const memory = (uint8_t*) core::gpu_alloc((size_t) bytes, "Dense weights");
    void* const staging = converts ? core::gpu_alloc((size_t) kStagingBytes, "Weights being converted") : nullptr;
    const bool has_memory = memory && (staging || !converts);
    const bool ok = has_memory && std::all_of(copies.begin(), copies.end(), [&](const Copy& c) {
        return copy(c, memory + c.to, staging);
    });
    core::gpu_free(staging);
    if (!ok)
        core::gpu_free(memory);
    if (!has_memory)
        throw std::runtime_error("the GPU has no room for " + std::to_string(bytes >> 20) + " MiB of dense weights");
    if (!ok)
        throw std::runtime_error("copying the weights to the GPU failed");
    for (const Pointer& p : pointers)
        *p.at = memory + p.to;
    blocks_[block] = {memory, bytes};
}

uint64_t DenseWeights::forget_places() {
    copies_.clear();
    pointers_.clear();
    return std::exchange(placed_bytes_, 0);
}

void DenseWeights::release(int64_t block) {
    const auto it = blocks_.find(block);
    if (it == blocks_.end())
        return;
    core::gpu_free(it->second.memory);
    blocks_.erase(it);
}

/// Copies the weights of `c` to `to` on the GPU, through its buffer `staging` if they are quantized.
bool DenseWeights::copy(const Copy& c, uint8_t* to, void* staging) {
    if (c.how == Copy::AsIs)
        return core::gpu_copy(to, c.from, (size_t) c.bytes);
    if (c.how == Copy::Widened) {   // (a BF16 number is the upper half of the same F32 one)
        std::vector<uint32_t> wide((size_t) c.bytes / 2);
        const uint16_t* const from = (const uint16_t*) c.from;
        std::transform(from, from + wide.size(), wide.begin(), [](uint16_t v) { return (uint32_t) v << 16; });
        return core::gpu_copy(to, wide.data(), wide.size() * sizeof(uint32_t));
    }
    for (uint64_t at = 0; at < c.bytes; at += kStagingBytes) {
        const uint64_t n = std::min(kStagingBytes, c.bytes - at);
        if (!core::gpu_copy(staging, c.from + at, (size_t) n))
            return false;
        kernels::quantize_weights_q8_0((const uint16_t*) staging, to + at / 64 * 34, (int64_t) (n / 64), nullptr);
        if (!core::gpu_stream_synchronize(nullptr))   // the next piece overwrites the staging buffer
            return false;
    }
    return true;
}

std::vector<std::string> DenseWeights::get_file_paths() const {
    std::vector<std::string> paths;
    for (const std::unique_ptr<GgufFile>& f : files_)
        paths.push_back(f->path());
    return paths;
}

void DenseWeights::copy_embeddings(const int32_t* tokens, int n, uint8_t* out) const {
    const size_t row = get_embedding_bytes();
    const uint8_t* const rows = embedding_.data();
    for (int i = 0; i < n; ++i)
        std::memcpy(out + (size_t) i * row, rows + (size_t) tokens[i] * row, row);
}

size_t DenseWeights::get_embedding_bytes() const {
    return get_row_bytes(embedding_.info->type, (int64_t) embedding_.info->shape[0]);
}

uint64_t DenseWeights::reserve(uint64_t bytes) {
    const uint64_t at = placed_bytes_;
    placed_bytes_ += (bytes + kAlign - 1) / kAlign * kAlign;
    return at;
}

}  // namespace strata::models
