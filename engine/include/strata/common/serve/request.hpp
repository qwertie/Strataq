// strata/common/serve/request.hpp - the arguments of a `generate` command (docs/contracts/protocol.md) that every
// model reads: sampling, log probabilities and restore points. An engine skips an argument it does not know. Absent
// ones keep greedy decoding without penalties.
#pragma once

#include "strata/base/json.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace strata::serve {

/// The sampling options of a request: temperature=F top_p=F top_k=N min_p=F seed=N penalty_last_n=N
/// penalty_repeat=F penalty_freq=F penalty_present=F.
struct Sampling {
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 20;                ///< Qwen's sampler default (its sampled path needs 1..64)
    unsigned long long seed = 0;   ///< 0: the engine picks one
    int penalty_last_n = 0;        ///< how many recent tokens the penalties look at
    float penalty_repeat = 1.0f, penalty_freq = 0.0f, penalty_present = 0.0f;
};

/// Stores `value` in `s` if `key` names a sampling option; false for any other key.
bool read_sampling_key(const std::string& key, const std::string& value, Sampling& s);

/// The log probabilities a request asks for, which the engine sends with its tokens:
/// logprobs=K and allowed=a,b,c.
struct LogprobRequest {
    int top = -1;                    ///< K (0..20): how many of the most likely tokens to list; -1: none
    std::vector<int32_t> allowed;    ///< token ids listed instead of the K most likely (the server renormalises them)
};

/// Stores `value` in `r` if `key` is logprobs or allowed; false for any other key.
bool read_logprob_key(const std::string& key, const std::string& value, LogprobRequest& r);

/// The restore points a request asks the engine to keep (strata/common/state/restore_points.hpp): marks=a,b,... (the
/// start of the last user message), tail=P (a point near the prompt's tail) and shared=P or pin=N (the end of a start
/// that other conversations share, given up last).
struct RestorePointRequest {
    std::vector<int64_t> marks;   ///< positions
    int64_t tail = -1, shared = -1;   ///< -1: none
    int64_t pin = 0;              ///< pin=N: the first N prompt tokens are a shared start (strata_prefix)
    /// Gets where the shared start ends: shared=, else a pin=N of at least 256 tokens (a shorter start is read again
    /// in about the time its point takes, as strata-dsv41 judged it); -1: none.
    int64_t get_shared() const { return shared >= 0 ? shared : pin >= 256 ? pin : -1; }
};

/// Stores `value` in `r` if `key` is marks, tail, shared or pin; false for any other key.
bool read_restore_point_key(const std::string& key, const std::string& value, RestorePointRequest& r);

/// One written token's log probabilities, as a `tokens` line sends them.
struct TokenLogprobs {
    /// [<the token's>, [<id>, <log probability>], ...]; [null] when its logits were lost.
    Json row = Json::array().add(nullptr);
    std::string hash;   ///< of the row's logits, for a forced token
};

/// Gets the log probabilities of `token` from the `vocab` logits of the row it was picked after (before penalties and
/// temperature), and those of r.allowed (but `token` and ids past the vocabulary) or else the r.top most likely tokens.
/// `logits` may be null: they were lost.
TokenLogprobs get_token_logprobs(const float* logits, int64_t vocab, int32_t token, const LogprobRequest& r);

/// One conversation's log probabilities in the paged engine: the model notes them for each token it picks (note), the
/// engine sends those of the tokens a step kept (take).  A step's rejected guesses leave some that a later row at the
/// same position replaces.
class RowLogprobs {
public:
    /// Starts a request that asked for `r` and whose first answer token follows the row at `first`; `forced` are the
    /// tokens its answer is made of (spec::Decoding::forced), which replace the model's picks here, with a hash of each
    /// row's logits for checking bitwise equality (subject to hash collisions).
    void start(LogprobRequest r, int64_t first, std::vector<int32_t> forced = {});
    /// Tells whether the request asked for log probabilities.
    bool are_wanted() const { return request_.top >= 0; }
    /// Notes `token`, picked after the row at `pos`, when they are wanted and the row is past its prompt; `copy` then
    /// writes that row's `vocab` head logits on the host (false: they are lost).
    void note(int64_t pos, int32_t token, int64_t vocab, const std::function<bool(float*)>& copy);
    /// Gets and forgets what was noted for the token picked after the row at `pos`.
    TokenLogprobs take(int64_t pos);

private:
    LogprobRequest request_;
    int64_t first_ = 0;
    std::vector<int32_t> forced_;                ///< start's
    std::map<int64_t, TokenLogprobs> noted_;     ///< by the row's position
    std::vector<float> logits_;                  ///< note's host copy of one row
};

/// Reads comma-separated hexadecimal numbers (the img_keys option: one key per picture); empty if any is malformed.
std::vector<uint64_t> parse_hex_list(const std::string& text);
/// Reads comma- or space-separated token ids from `s` into `out`; false (with `err`) for a malformed or empty list.
bool parse_i64_list(const char* s, std::vector<int64_t>& out, std::string& err);

}  // namespace strata::serve
