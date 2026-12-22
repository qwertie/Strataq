// The arguments of a `generate` command (request.hpp).
#include "strata/common/serve/request.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

using namespace strata::serve;

namespace {
int checks = 0;
void check(bool value, const char* description) {
    ++checks;
    if (!value) {
        std::fprintf(stderr, "FAIL: %s\n", description);
        std::exit(1);
    }
}
}  // namespace

int main() {
    check(parse_hex_list("a,ff") == std::vector<uint64_t>{0xa, 0xff} && parse_hex_list("a,x").empty(), "img_keys");
    std::vector<int64_t> ids;
    std::string err;
    check(parse_i64_list("1,2,3", ids, err) && ids == std::vector<int64_t>{1, 2, 3}, "token ids");
    check(!parse_i64_list("1,x", ids, err) && !parse_i64_list("", ids, err), "malformed and empty token lists");

    Sampling s;
    check(read_sampling_key("top_k", "40", s) && s.top_k == 40, "a sampling key");
    check(!read_sampling_key("pin", "4", s), "another key");

    LogprobRequest lp;
    check(read_logprob_key("logprobs", "2", lp) && lp.top == 2 && !read_logprob_key("top_k", "4", lp), "logprobs");
    const float logits[4] = {0.0f, 2.0f, 1.0f, 0.0f};   // log-softmax: -2.4938 -0.4938 -1.4938 -2.4938
    const auto format = [&](const float* from, int32_t token) {
        return get_token_logprobs(from, 4, token, lp).row.text();
    };
    check(format(logits, 2) == "[-1.493812,[1,-0.493812],[2,-1.493812]]", "the top two");
    check(format(nullptr, 2) == "[null]" && format(logits, 4) == "[null]",
          "lost logits and a token past the vocabulary");
    check(read_logprob_key("allowed", "3,9,,2", lp) && lp.allowed == std::vector<int32_t>{3, 9, 2}, "allowed");
    check(format(logits, 2) == "[-1.493812,[3,-2.493812]]",
          "allowed: the picked token and an id past the vocabulary are left out");

    RestorePointRequest rp;
    check(rp.get_shared() == -1 && !read_restore_point_key("top_k", "4", rp), "no restore points");
    check(read_restore_point_key("marks", "3000,,0,4000", rp) && rp.marks == std::vector<int64_t>{3000, 4000} &&
          read_restore_point_key("tail", "5000", rp) && rp.tail == 5000, "marks and tail");
    check(read_restore_point_key("pin", "255", rp) && rp.get_shared() == -1 &&
          read_restore_point_key("pin", "256", rp) && rp.get_shared() == 256, "a pin of 256 tokens or more");
    check(read_restore_point_key("shared", "200", rp) && rp.get_shared() == 200, "shared before pin");

    RowLogprobs rows;
    rows.start({}, 5);
    rows.note(5, 1, 4, [&](float*) -> bool { return check(false, "not asked: no copy"), false; });
    check(!rows.are_wanted(), "not asked");
    rows.start({1, {}}, 5);
    const auto copy = [&](float* out) { return std::copy(logits, logits + 4, out), true; };
    rows.note(4, 1, 4, copy);   // a prompt row
    rows.note(6, 2, 4, copy);   // a rejected guess, then the row that replaced it
    rows.note(6, 1, 4, copy);
    rows.note(5, 1, 4, [](float*) { return false; });
    const std::string likely = "[-0.493812,[1,-0.493812]]";
    check(rows.take(4).row.text() == "[null]", "a prompt row has none");
    check(rows.take(5).row.text() == "[null]", "lost logits");
    check(rows.take(6).row.text() == likely && rows.take(6).row.text() == "[null]",
          "the last pick at a position wins, and is taken once");
    rows.start({1, {}}, 5, {3});
    rows.note(5, 1, 4, copy);   // the model picked 1, the answer is forced to 3
    rows.note(6, 1, 4, copy);   // past the forced tokens
    const TokenLogprobs forced = rows.take(5), past = rows.take(6);
    check(forced.row.text() == "[-2.493812,[1,-0.493812]]" && forced.hash.size() == 16,
          "a forced token: its log probability, and the logits' hash");
    check(past.row.text() == likely && past.hash.empty(), "past the forced tokens: no hash");
    float other[4] = {0.0f, 2.0f, 1.0f, 0.0f};
    other[3] = std::nextafter(0.0f, 1.0f);   // one bit away, the same printed log probabilities
    rows.note(5, 1, 4, [&](float* out) { return std::copy(other, other + 4, out), true; });
    const TokenLogprobs near = rows.take(5);
    check(near.row.text() == forced.row.text() && near.hash != forced.hash, "the hash tells logits one bit apart");
    std::printf("request_test: %d checks passed\n", checks);
    return 0;
}
