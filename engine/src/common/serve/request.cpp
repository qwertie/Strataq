// strata/common/serve/request.cpp - see request.hpp.
#include "strata/common/serve/request.hpp"

#include "strata/base/hash.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <sstream>

namespace strata::serve {

bool read_sampling_key(const std::string& key, const std::string& value, Sampling& s) {
    const char* v = value.c_str();
    if (key == "temperature") s.temperature = std::strtof(v, nullptr);
    else if (key == "top_p") s.top_p = std::strtof(v, nullptr);
    else if (key == "top_k") s.top_k = std::atoi(v);
    else if (key == "min_p") s.min_p = std::strtof(v, nullptr);
    else if (key == "penalty_last_n") s.penalty_last_n = std::atoi(v);
    else if (key == "penalty_repeat") s.penalty_repeat = std::strtof(v, nullptr);
    else if (key == "penalty_freq") s.penalty_freq = std::strtof(v, nullptr);
    else if (key == "penalty_present") s.penalty_present = std::strtof(v, nullptr);
    else if (key == "seed") s.seed = std::strtoull(v, nullptr, 10);
    else return false;
    return true;
}

bool read_logprob_key(const std::string& key, const std::string& value, LogprobRequest& r) {
    if (key == "logprobs") {
        r.top = std::atoi(value.c_str());
        return true;
    }
    if (key != "allowed")
        return false;
    std::istringstream list(value);
    for (std::string one; std::getline(list, one, ',');)
        if (!one.empty())
            r.allowed.push_back((int32_t) std::atoi(one.c_str()));
    return true;
}

bool read_restore_point_key(const std::string& key, const std::string& value, RestorePointRequest& r) {
    if (key == "tail" || key == "shared" || key == "pin")
        (key == "tail" ? r.tail : key == "shared" ? r.shared : r.pin) = std::atoll(value.c_str());
    else if (key == "marks") {
        std::istringstream list(value);
        for (std::string one; std::getline(list, one, ',');)
            if (const long long p = std::atoll(one.c_str()); p > 0)
                r.marks.push_back(p);
    } else
        return false;
    return true;
}

TokenLogprobs get_token_logprobs(const float* logits, int64_t vocab, int32_t token, const LogprobRequest& r) {
    TokenLogprobs out;
    if (logits == nullptr || token < 0 || token >= vocab)
        return out;
    const float most = *std::max_element(logits, logits + vocab);
    double sum = 0.0;
    for (int64_t v = 0; v < vocab; ++v)
        sum += std::exp((double) logits[v] - (double) most);
    const double lse = (double) most + std::log(sum);
    // (a millionth is finer than any reader needs, and keeps the line short)
    const auto get_logprob = [&](int32_t id) { return std::round(((double) logits[id] - lse) * 1e6) / 1e6; };
    out.row = Json::array().add(get_logprob(token));
    const auto add = [&](int32_t id) { out.row.add(Json::array().add(id).add(get_logprob(id))); };
    if (!r.allowed.empty()) {
        for (const int32_t id : r.allowed)
            if (id != token && id >= 0 && id < vocab)
                add(id);
    } else if (r.top > 0) {
        std::vector<int32_t> order((size_t) vocab);
        std::iota(order.begin(), order.end(), 0);
        const int64_t k = std::min<int64_t>(r.top, vocab);
        std::partial_sort(order.begin(), order.begin() + k, order.end(),
                          [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
        for (int64_t j = 0; j < k; ++j)
            add(order[(size_t) j]);
    }
    return out;
}

void RowLogprobs::start(LogprobRequest r, int64_t first, std::vector<int32_t> forced) {
    request_ = std::move(r);
    first_ = first;
    forced_ = std::move(forced);
    noted_.clear();
}

void RowLogprobs::note(int64_t pos, int32_t token, int64_t vocab, const std::function<bool(float*)>& copy) {
    if (!are_wanted() || pos < first_ || token < 0)
        return;
    logits_.resize((size_t) vocab);
    const float* logits = copy(logits_.data()) ? logits_.data() : nullptr;
    const size_t answer = (size_t) (pos - first_);   // the answer token's index
    TokenLogprobs& noted = noted_[pos] =
        get_token_logprobs(logits, vocab, answer < forced_.size() ? forced_[answer] : token, request_);
    if (answer < forced_.size() && logits) {
        char hash[20];
        std::snprintf(hash, sizeof hash, "%016llx",
                      (unsigned long long) strata::core::fnv1a64(logits, sizeof(float) * (size_t) vocab));
        noted.hash = hash;
    }
}

TokenLogprobs RowLogprobs::take(int64_t pos) {
    auto noted = noted_.extract(pos);
    return noted.empty() ? TokenLogprobs{} : std::move(noted.mapped());
}

std::vector<uint64_t> parse_hex_list(const std::string& text) {
    std::vector<uint64_t> out;
    const char* q = text.c_str();
    while (*q != '\0') {
        char* qe = nullptr;
        const unsigned long long v = std::strtoull(q, &qe, 16);
        if (qe == q || (*qe != ',' && *qe != '\0')) return {};
        out.push_back((uint64_t) v);
        q = *qe == ',' ? qe + 1 : qe;
    }
    return out;
}

bool parse_i64_list(const char* s, std::vector<int64_t>& out, std::string& err) {
    out.clear();
    std::string text(s);
    for (char& c : text) if (c == ',') c = ' ';
    std::istringstream input(text);
    std::string token;
    while (input >> token) {
        int32_t id = 0;
        const auto parsed = std::from_chars(token.data(), token.data() + token.size(), id);
        if (parsed.ec != std::errc{} || parsed.ptr != token.data() + token.size() || id < 0) {
            err = "invalid token id: expected an integer in [0, 2147483647]";
            out.clear();
            return false;
        }
        out.push_back(id);
    }
    if (out.empty()) { err = "token list was empty"; return false; }
    return true;
}

}  // namespace strata::serve
