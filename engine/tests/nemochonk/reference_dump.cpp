// tests/nemochonk/reference_dump.cpp - runs llama.cpp on a list of token ids and writes the values that
// layer_compare.cpp compares with.  It is built against llama.cpp (the pin in third_party/llama.cpp.commit), not by this
// project's CMake:
//
//     clang++ -O2 -std=c++17 -I<llama.cpp>/include -I<llama.cpp>/ggml/include reference_dump.cpp \
//         -lllama -lggml -lggml-base
//     reference_dump MODEL.gguf TOKENS.txt DIR GPU_LAYERS [TOKENS_A_RUN]
//
// DIR gets l_out-<layer>.bin, the residual's streams after each layer ([token][n_embd][3] floats), and logits.bin, the
// scores after every 64th token and the last.  With GPU_LAYERS 0 llama.cpp still runs large products on a GPU: for its
// CPU values hide the GPU too (HIP_VISIBLE_DEVICES=-1, CUDA_VISIBLE_DEVICES=-1).
#include "ggml-backend.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace {

std::string directory;
std::map<std::string, std::FILE*> files;

/// Appends a layer's output to its file (called by llama.cpp before, with `ask`, and after it computes a tensor).
bool on_tensor(ggml_tensor* t, bool ask, void*) {
    const bool wanted = !std::strncmp(t->name, "l_out-", 6);
    if (ask || !wanted)
        return wanted || !ask;
    std::vector<uint8_t> values(ggml_nbytes(t));
    ggml_backend_tensor_get(t, values.data(), 0, values.size());
    std::FILE*& f = files[t->name];
    if (!f)
        f = std::fopen((directory + "/" + t->name + ".bin").c_str(), "wb");
    return f && std::fwrite(values.data(), 1, values.size(), f) == values.size();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: reference_dump MODEL.gguf TOKENS.txt DIR GPU_LAYERS [TOKENS_A_RUN]\n");
        return 2;
    }
    directory = argv[3];
    std::vector<llama_token> ids;
    std::ifstream tokens(argv[2]);
    for (int id; tokens >> id;)
        ids.push_back(id);

    ggml_backend_load_all();
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = std::atoi(argv[4]);
    llama_model* const model = llama_model_load_from_file(argv[1], model_params);
    if (!model)
        return 1;
    llama_context_params params = llama_context_default_params();
    params.n_ctx = (uint32_t) ids.size() + 64;
    params.n_batch = (uint32_t) ids.size();
    params.n_ubatch = argc > 5 ? (uint32_t) std::atoi(argv[5]) : 512;
    params.type_k = params.type_v = GGML_TYPE_F32;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    params.cb_eval = on_tensor;
    llama_context* const context = llama_init_from_model(model, params);
    if (!context)
        return 1;

    llama_batch batch = llama_batch_init((int) ids.size(), 0, 1);
    batch.n_tokens = (int) ids.size();
    for (int i = 0; i < batch.n_tokens; ++i) {
        batch.token[i] = ids[(size_t) i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = i % 64 == 63 || i + 1 == batch.n_tokens;
    }
    if (llama_decode(context, batch) != 0)
        return 1;
    const size_t vocab = (size_t) llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::FILE* const f = std::fopen((directory + "/logits.bin").c_str(), "wb");
    for (int i = 0; f && i < batch.n_tokens; ++i)
        if (batch.logits[i])
            std::fwrite(llama_get_logits_ith(context, i), sizeof(float), vocab, f);
    std::fflush(nullptr);
    std::_Exit(f ? 0 : 1);   // the files are written: skip llama.cpp's clean-up
}
