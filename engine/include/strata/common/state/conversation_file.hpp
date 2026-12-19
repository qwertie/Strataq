// Session identity hashing, model-input fingerprinting, and pause-file status helpers. Pure host code: no CUDA.
#pragma once

#include "strata/common/state/conversation_cache.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

// What a paused conversation file is bound to: the model files it was computed with, and the engine settings that
// change what the saved bytes mean.
struct SessionFileIdentity {
    uint64_t model = 0, config = 0;
};

// Non-cryptographic 64-bit hash with xxHash64-style rounds (NOT the standard XXH64 stream): corruption and identity
// checks, not adversarial input. Streaming and one-shot agree.
class SessionHasher {
public:
    explicit SessionHasher(uint64_t seed = 0);
    void update(const void* data, size_t n);
    uint64_t digest() const;

private:
    void block(const uint8_t* p);
    uint64_t lane_[4];
    uint8_t pending_[32];
    size_t npending_ = 0;
    uint64_t total_ = 0;
};
uint64_t session_hash64(const void* data, size_t n, uint64_t seed);

// Typed, length-delimited fields for an identity hash: each field is (tag, type, length, bytes), so two different
// field lists never give the same byte stream, and a double is hashed by its exact bits (no decimal rounding).
class SessionIdentityBuilder {
public:
    explicit SessionIdentityBuilder(uint64_t seed) : hash_(seed) {}
    void str(const std::string& tag, const std::string& value);
    void i64(const std::string& tag, int64_t value);
    void u64(const std::string& tag, uint64_t value);
    void f64(const std::string& tag, double value);
    void bytes(const std::string& tag, const void* data, size_t n);
    uint64_t digest() const { return hash_.digest(); }

private:
    void field(const std::string& tag, uint8_t type, const void* data, uint64_t n);
    SessionHasher hash_;
};

// The resolved RoPE configuration (rope_scaling.hpp, after the CLI flags and model keys met).
struct SessionRope {
    int64_t type = 0;
    double freq_base = 0, factor = 0, freq_scale = 0, orig_ctx = 0, ext_factor = 0, attn_factor = 0, beta_fast = 0,
           beta_slow = 0;
};

// Engine settings that change what the saved KV/state bytes mean.
struct SessionConfig {
    std::string engine_version;
    std::string backend;
    std::string kv;
    int64_t kv_resident = 0, mtp_window = 0;
    bool kv_rot = false;
    SessionRope rope;
    std::vector<std::pair<std::string, int64_t>> switches;
};
uint64_t session_config_fingerprint(const SessionConfig& config);

// One model input the engine loaded and the role it plays. The role, not the path, enters the fingerprint, so a moved
// model folder still matches.
struct SessionModelFile {
    std::string role, path;
    bool optional = false;
};

// Sampled fingerprint of the model inputs: role, size, first and last MiB of each entry, in order.
bool session_model_fingerprint(const std::vector<SessionModelFile>& files, uint64_t& fingerprint, std::string& error,
                               const std::function<void()>& beat = {});

// What the engine loaded, as its loaders resolved it.
struct SessionInputs {
    std::vector<std::string> native_shards, native_dense, native_head;
    std::string embedding, ple, pack, mtp;
    std::vector<std::pair<std::string, std::string>> experts;
};
std::vector<SessionModelFile> session_model_inputs(const SessionInputs& inputs);

// Why a session file operation failed, for the caller's answer (mapped to HTTP status by the server).
enum class SessionError { none, invalid, storage, memory, io };
const char* session_error_name(SessionError e);

// Longest a non-streaming pause/resume step over `bytes` may take before both sides call it stuck: 60 s plus 1 s per
// 4 MiB, capped at an hour.
int64_t session_phase_limit_s(uint64_t bytes);

}  // namespace strata::core
