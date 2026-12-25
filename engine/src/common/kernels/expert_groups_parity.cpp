// src/common/kernels/expert_groups_parity.cpp - group_experts against a sort on the host: no model, needs a GPU.
#include "../../../tests/gpu_test.hpp"
#include "strata/common/kernels/expert_groups.hpp"

#include <algorithm>
#include <numeric>

using namespace strata::kernels;
using namespace gpu_test;

namespace {

void test_group_experts() {
    constexpr int k = 10;
    std::mt19937 rng(3);
    for (int n : {k, 7 * k, 2048 * k}) {
        std::vector<int32_t> ids;
        while ((int) ids.size() < n)   // few experts, so that tokens share them
            ids.push_back((int32_t) (rng() % 97) * 5);
        std::vector<unsigned long long> addresses((size_t) 512);
        std::iota(addresses.begin(), addresses.end(), 1000);
        for (size_t e = 0; e < addresses.size(); e += 3)
            addresses[e] = 0;   // left out
        Uploads gpu;
        const std::vector<int32_t> room((size_t) n + 1, -1);
        const std::vector<ExpertTile> tile_room((size_t) count_most_tiles(n, (int64_t) addresses.size()));
        const ExpertGroups groups{gpu.add(std::vector<unsigned long long>((size_t) n)), gpu.add(room), gpu.add(room),
                                  gpu.add(room), gpu.add(room), gpu.add(tile_room), gpu.add(room)};
        group_experts(gpu.add(ids), n, k, gpu.add(addresses), (int) addresses.size(), groups, nullptr);

        std::vector<int32_t> entries((size_t) n), placed, starts;
        std::vector<unsigned long long> experts;
        std::iota(entries.begin(), entries.end(), 0);
        std::stable_sort(entries.begin(), entries.end(), [&](int32_t a, int32_t b) {
            return ids[(size_t) a] < ids[(size_t) b];
        });
        for (int32_t e : entries) {
            const unsigned long long at = addresses[(size_t) ids[(size_t) e]];
            if (at == 0)
                continue;
            placed.push_back(e);
            if (experts.empty() || experts.back() != at) {
                experts.push_back(at);
                starts.push_back((int32_t) placed.size() - 1);
            }
        }
        starts.push_back((int32_t) placed.size());
        std::vector<int32_t> tiles;   // group and first place, by turns
        for (int32_t g = 0; g < (int32_t) experts.size(); ++g)
            for (int32_t at = starts[(size_t) g]; at < starts[(size_t) g + 1]; at += ExpertTile::kEntries)
                tiles.insert(tiles.end(), {g, at});
        std::vector<int32_t> got = download(groups.entry, placed.size());   // in any order within a group
        const std::vector<int32_t> got_tokens = download(groups.token, placed.size());
        bool has_tokens = true;
        for (size_t i = 0; i < got.size(); ++i)
            has_tokens = has_tokens && got_tokens[i] == got[i] / k;
        for (size_t g = 0; g < experts.size(); ++g)
            std::sort(got.begin() + starts[g], got.begin() + starts[g + 1]);
        check(download(groups.count, 1)[0] == (int32_t) experts.size() &&
                  download(groups.expert, experts.size()) == experts &&
                  download(groups.start, starts.size()) == starts && got == placed && has_tokens &&
                  download(groups.tile_count, 1)[0] == (int32_t) tiles.size() / 2 &&
                  download(&groups.tile->group, tiles.size()) == tiles,
              "group_experts, " + std::to_string(n) + " entries of " + std::to_string(experts.size()) + " experts");
    }
}

}  // namespace

int main() {
    test_group_experts();
    return report("expert_groups_parity");
}
