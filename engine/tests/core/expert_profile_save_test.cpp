// --expert-profile-save's profile - rank_learned_profile's order (the counted routing, then the profile the engine
// started from), write_expert_profile's file (tools/make_profile.py's format, byte for byte, then the routing counts),
// read back by read_expert_profile, and save_learned_profile's merge of a run's counts into the file's.  CPU only: no
// device is touched.
#include "strata/common/experts/expert_profile.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++fails;
    }
}
}  // namespace

int main() {
    using Pair = std::pair<int32_t, int32_t>;
    const int64_t L = 3, E = 4;   // 12 pairs, index = layer * 4 + expert
    std::vector<float> heat(12, 0.0f);
    heat[2] = 1.0f;
    heat[5] = 7.0f;
    heat[11] = 9.0f;
    heat[0] = 3.0f;
    const std::vector<Pair> prior = {{2, 0}, {1, 3}, {0, 1}};   // a profile that ranks three pairs
    const std::vector<Pair> r = strata::core::rank_learned_profile(L, E, heat, prior);
    check(r.size() == 12, "every pair is ranked");
    const std::vector<Pair> head = {{2, 3}, {1, 1}, {0, 0}, {0, 2}, {2, 0}, {1, 3}, {0, 1}, {0, 3}};
    for (size_t i = 0; i < head.size() && i < r.size(); ++i)
        check(r[i] == head[i], "by heat, then the prior, then the index");
    // no counts at all: the prior's order, then the index
    const std::vector<Pair> r0 = strata::core::rank_learned_profile(L, E, {}, prior);
    check(r0.size() == 12 && r0[0] == Pair(2, 0) && r0[1] == Pair(1, 3) && r0[2] == Pair(0, 1) &&
          r0[3] == Pair(0, 0) && r0[4] == Pair(0, 2), "without heat: the prior, then the index");

    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "strata_profile_save_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const std::string path = (dir / "learned.bin").string();
    std::string err;
    check(strata::core::write_expert_profile(path, L, E, r, err), "written");
    check(!std::filesystem::exists(path + ".tmp"), "no temporary file left");
    // the bytes make_profile.write_profile would write for the same ranking
    std::vector<uint8_t> want(4);
    std::memcpy(want.data(), "STRP", 4);
    auto u32 = [&](uint32_t v) { for (int b = 0; b < 4; ++b) want.push_back((uint8_t) (v >> (8 * b))); };
    auto u16 = [&](uint32_t v) { want.push_back((uint8_t) v); want.push_back((uint8_t) (v >> 8)); };
    for (uint32_t v : {1u, 3u, 4u, 12u, 12u}) u32(v);
    for (const Pair& p : r) { u16((uint32_t) p.first); u16((uint32_t) p.second); }
    std::vector<int32_t> table(12, -1);
    for (size_t i = 0; i < r.size(); ++i) table[(size_t) (r[i].first * E + r[i].second)] = (int32_t) i;
    for (int32_t v : table) u32((uint32_t) v);
    auto read_bytes = [](const std::string& file) {
        std::vector<uint8_t> got(1 << 16);
        std::FILE* f = std::fopen(file.c_str(), "rb");
        got.resize(f != nullptr ? std::fread(got.data(), 1, got.size(), f) : 0);
        if (f != nullptr)
            std::fclose(f);
        return got;
    };
    check(read_bytes(path) == want, "the file is make_profile.py's format, byte for byte");
    std::vector<Pair> back;
    std::vector<float> use = {1.0f};
    int64_t slots = 0;
    check(strata::core::read_expert_profile(path, L, E, back, slots, err, &use) && back == r && slots == 12 &&
          use.empty(), "read back by the loader, without routing counts");
    // a second save replaces the first (the rename over an existing file)
    check(strata::core::write_expert_profile(path, L, E, r0, err), "written again");
    check(strata::core::read_expert_profile(path, L, E, back, slots, err) && back == r0, "replaced");
    check(!strata::core::write_expert_profile(path, L, E, {{3, 0}}, err), "a pair out of range is refused");
    check(strata::core::read_expert_profile(path, L, E, back, slots, err) && back == r0,
          "a refused save keeps the file");

    // the routing counts follow make_profile.py's bytes, which a reader that does not ask for them still loads
    check(strata::core::write_expert_profile(path, L, E, r, err, heat), "written with counts");
    want.insert(want.end(), {'U', 'S', 'E', 'S'});
    for (float h : heat) {
        uint32_t bits = 0;
        std::memcpy(&bits, &h, 4);
        u32(bits);
    }
    check(read_bytes(path) == want, "the counts are USES and float32 after the rank table");
    check(strata::core::read_expert_profile(path, L, E, back, slots, err, &use) && back == r && use == heat,
          "the counts are read back");
    check(strata::core::read_expert_profile(path, L, E, back, slots, err) && back == r, "and may be passed over");
    check(!strata::core::write_expert_profile(path, L, E, r, err, {1.0f}), "counts of another size are refused");
    std::filesystem::resize_file(path, want.size() - 4);
    check(!strata::core::read_expert_profile(path, L, E, back, slots, err, &use) && use.empty(),
          "truncated counts are refused");

    for (float invalid : {-1.0f, std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::quiet_NaN()}) {
        std::vector<float> bad = heat;
        bad[0] = invalid;
        check(strata::core::write_expert_profile(path, L, E, r, err, bad), "writes malformed test counts");
        check(!strata::core::read_expert_profile(path, L, E, back, slots, err, &use) && use.empty(),
              "negative and nonfinite counts are refused");
    }

    // save_learned_profile: a run's counts are kept only when every layer has enough of them, with the earlier runs'
    const std::string saved = (dir / "saved.bin").string();
    const std::vector<Pair> start = {{0, 3}, {1, 2}};
    std::vector<float> routed(12, 12.0f);
    routed[4] = routed[5] = routed[6] = routed[7] = 0.0f;
    check(strata::core::save_learned_profile(saved, L, E, routed, start).find("layer, 1, has 0 in all") !=
          std::string::npos && !std::filesystem::exists(saved), "a layer without counts saves nothing");
    routed.assign(12, 1.0f);
    check(strata::core::save_learned_profile(saved, L, E, routed, start).starts_with("not saved: 12 routings") &&
          !std::filesystem::exists(saved), "too few routings save nothing");
    check(strata::core::save_learned_profile(saved, L, E, {}, start).starts_with("not saved: no routing"),
          "no counts save nothing");
    routed.assign(12, 12.0f);
    check(strata::core::save_learned_profile((dir / "missing" / "profile.bin").string(), L, E, routed, start)
              .starts_with("error:"), "a failed profile write identifies itself as an error");
    routed[9] = 20.0f;   // (2, 1)
    routed[3] = 0.0f;    // (0, 3): never routed, first in the start's ranking
    check(strata::core::save_learned_profile(saved, L, E, routed, start).starts_with("saved"), "enough are saved");
    // by share of the layer: (2, 1) 20/56, layer 0's 12/36, layer 1's 12/48 (the start's (1, 2) first), the rest of
    // layer 2's 12/56, then (0, 3)
    check(strata::core::read_expert_profile(saved, L, E, back, slots, err, &use) && use == routed &&
          back.size() == 12 && back[0] == Pair(2, 1) && back[1] == Pair(0, 0) && back[4] == Pair(1, 2) &&
          back[5] == Pair(1, 0) && back[8] == Pair(2, 0) && back[11] == Pair(0, 3),
          "ranked by each layer's shares, the start's ranking breaking ties");
    // a short later run adds to the earlier counts instead of replacing them, even in layers it did not count
    std::vector<float> later(12, 0.0f);
    later[4] = 30.0f;   // (1, 0)
    later[9] = 0.5f;
    check(strata::core::save_learned_profile(saved, L, E, later, start).starts_with("saved"),
          "a short run adds to the file's counts");
    check(strata::core::read_expert_profile(saved, L, E, back, slots, err, &use) && use[4] == 42.0f &&
          use[9] == 20.5f && use[0] == 12.0f && back[0] == Pair(1, 0) && back[1] == Pair(2, 1) &&
          back[2] == Pair(0, 0), "the counts are summed");
    std::filesystem::remove_all(dir);
    if (fails == 0) std::puts("expert_profile_save_test: OK");
    return fails == 0 ? 0 : 1;
}
