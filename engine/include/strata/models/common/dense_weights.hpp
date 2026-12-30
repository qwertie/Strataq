// include/strata/models/common/dense_weights.hpp - the weights of a GGUF model that every token uses, on the GPU.  A
// family's class derives from it, finds its tensors by name and gives each a place, then fills them all: in one buffer,
// or in blocks that it can load and release while the engine runs (the layers of one card of a layer split).
#pragma once

#include "strata/common/artifact/gguf_reader.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace strata::models {

/// A matrix on the GPU: `n_out` rows of `n_in` weights of ggml type `type`.
struct Matrix {
    const uint8_t* rows = nullptr;
    int type = 0, n_in = 0, n_out = 0;
};

class DenseWeights {
public:
    DenseWeights() = default;
    ~DenseWeights();
    DenseWeights(const DenseWeights&) = delete;
    DenseWeights& operator=(const DenseWeights&) = delete;

    uint64_t get_gpu_bytes() const;
    /// Tells whether matrices were converted from BF16 to Q8_0.
    bool has_converted() const { return has_converted_; }
    std::vector<std::string> get_file_paths() const;
    /// Copies the embedding rows of `tokens` to `out` as the file holds them (get_embedding_bytes each).
    void copy_embeddings(const int32_t* tokens, int n, uint8_t* out) const;
    size_t get_embedding_bytes() const;
    int get_embedding_type() const { return (int) embedding_.info->type; }

protected:
    struct Tensor {
        const TensorInfo* info = nullptr;
        const GgufFile* file = nullptr;
        size_t file_index = 0;   ///< in get_file_paths
        const uint8_t* data() const { return file->tensor_data(*info); }
    };

    // Each throws std::runtime_error with the reason when the file does not hold what the kernels need.

    /// Opens the parts of the GGUF model at `path` (any of them), whose tensors the functions below then find too;
    /// where a model opened before has a tensor of the same name, they find that one.  Returns the first part, which
    /// has the metadata.
    const GgufFile& open(const std::string& path);
    /// Finds how many rows matrix `name` has.
    int64_t find_rows(const std::string& name) const;
    /// Finds the start of the names of the layer that holds tensor `name` ("blk.40.").
    std::string find_layer_of(const std::string& name) const;
    /// Finds a tensor of shape `shape` (its first dimension varies fastest).
    const Tensor& find(const std::string& name, const std::vector<int64_t>& shape) const;
    /// Gives the F32 or BF16 tensor `name` a place as F32, which `fill` writes to `at`; so `at` must stay where it is.
    void place_floats(const float*& at, const std::string& name, const std::vector<int64_t>& shape);
    /// Gives the matrices `names` (each with its rows), of `n_in` columns, places one after the other as one matrix
    /// of the rows of all of them.  BF16 weights become Q8_0 unless `keeps_bf16_`.
    void place_matrix(Matrix& m, const std::vector<std::pair<std::string, int64_t>>& names, int64_t n_in);
    /// Takes `name` as the embedding, which stays in the file.
    void set_embedding(const std::string& name, int64_t n_embd, int64_t n_vocab);
    /// Copies the tensors that were given places since the last call to a new buffer on the current GPU: block `block`,
    /// which must not be held.
    void fill(int64_t block = 0);
    /// Forgets the places given since the last fill instead; returns the bytes they would take.
    uint64_t forget_places();
    bool holds(int64_t block) const { return blocks_.contains(block); }
    /// Gives a block's memory back; what was placed in it then points nowhere.
    void release(int64_t block);

    bool keeps_bf16_ = false;   ///< for a family whose products take BF16; to set before place_matrix

private:
    struct Copy {
        const uint8_t* from;
        uint64_t bytes, to;
        enum { AsIs, Widened, Quantized } how;   ///< as the file has them, or BF16 weights as F32 or as Q8_0
    };
    struct Pointer {
        const void** at;
        uint64_t to;
    };
    uint64_t reserve(uint64_t bytes);
    static bool copy(const Copy& c, uint8_t* to, void* staging);

    std::vector<std::unique_ptr<GgufFile>> files_;
    std::map<std::string, Tensor> tensors_;
    std::vector<Copy> copies_;
    std::vector<Pointer> pointers_;
    Tensor embedding_;
    uint64_t placed_bytes_ = 0;   ///< what `copies_` take
    struct Block {
        void* memory;
        uint64_t bytes;
    };
    std::map<int64_t, Block> blocks_;
    bool has_converted_ = false;
};

}  // namespace strata::models
