// The RAM's page pool (ram_experts.hpp) over an in-memory "SSD": it fills with the ranking's first experts, hands out
// their bytes and reads the others into its staging ring (once each, also after prefetch), gives experts' pages to a
// paused conversation and takes them back after it leaves, copies in an expert a GPU evicts, keeps an expert a step
// reads from the SSD in place of one used before the step's layer, replaces one expert by another in place (alone, in
// a batch), copies in several experts a GPU evicts at once, and takes a new ranking (a layer split's cut moved).  A
// pool that starts in memory with less room than asked keeps what it got.
#include "strata/common/experts/ram_experts.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

using namespace strata::core;

namespace {
int checks = 0;
void check(bool value, const char* description) {
    ++checks;
    if (!value) {
        std::fprintf(stderr, "FAIL: %s\n", description);
        std::exit(1);
    }
}

constexpr uint64_t kPage = 16384;
/// Layers 0 and 2 have experts of one page, layer 1 of two.
const std::vector<uint64_t> kBlobs = {kPage, 2 * kPage, kPage};
constexpr int64_t kExperts = 8;

/// Gets the byte at `i` of expert (`layer`, `expert`).
uint8_t get_byte(int64_t layer, int64_t expert, uint64_t i) { return (uint8_t) (layer * 31 + expert * 7 + i); }

/// The experts' bytes as the SSD would give them, counting the reads.
struct Ssd : ExpertSource {
    int reads = 0, batches = 0;
    bool fail = false;
    bool copy_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n) override {
        ++batches;
        for (size_t i = 0; i < n; ++i)
            if (!copy_blob(layers[i], experts[i], dst[i]))
                return false;
        return true;
    }
    std::vector<uint8_t> buffer = std::vector<uint8_t>(2 * kPage);
    const uint8_t* blob(int64_t layer, int64_t expert) override {
        (void) copy_blob(layer, expert, buffer.data());
        return buffer.data();
    }
    bool copy_blob(int64_t layer, int64_t expert, uint8_t* dst) override {
        ++reads;
        if (fail)
            return false;
        for (uint64_t i = 0; i < kBlobs[(size_t) layer]; ++i)
            dst[i] = get_byte(layer, expert, i);
        return true;
    }
};

/// Tells whether `bytes` are expert (`layer`, `expert`)'s.
bool is_expert(const uint8_t* bytes, int64_t layer, int64_t expert) {
    for (uint64_t i = 0; i < kBlobs[(size_t) layer]; ++i)
        if (bytes == nullptr || bytes[i] != get_byte(layer, expert, i))
            return false;
    return true;
}
}  // namespace

int main() {
    TrafficCount count;
    std::thread first([&] {
        for (int i = 0; i < 10000; ++i)
            ++count;
    });
    std::thread second([&] {
        for (int i = 0; i < 10000; ++i)
            ++count;
    });
    first.join();
    second.join();
    const TrafficCount snapshot = count;
    TrafficCount assigned;
    assigned = count;
    ++count;
    check(snapshot == 20000 && assigned == 20000 && count == 20001,
          "concurrent increments are retained and copies are independent snapshots");
    count += UINT64_MAX;
    check(count == 20000, "overflow wraps as an unsigned total");

    Ssd ssd;
    StateLayout layout;   // a conversation of a 3-page state and 1 page per 4 tokens
    layout.add(RegionKind::fixed, 3 * kPage);
    layout.add(RegionKind::per_block, kPage, 1, 4);
    std::vector<ExpertKey> ranking;
    for (int32_t e = 0; e < kExperts; ++e)
        for (int32_t l = 0; l < 3; ++l)
            ranking.push_back({l, e});
    PagePoolConfig config;
    config.page_bytes = kPage;
    config.hysteresis = 0;
    {
        Ssd staged_ssd;
        RamExperts staged;
        PagePoolConfig chunks = config;
        chunks.chunk_bytes = 4 * kPage;
        std::string err;
        const uint64_t asked = 16 * kPage;
        check(staged.open(staged_ssd, asked, 2, layout, chunks, kBlobs, kExperts, ranking, err), err.c_str());
        check(staged.get_asked_bytes() == asked && staged.pages().pool().report().total.pages == 4,
              "opening retains the requested size while allocating only one chunk");
        check(staged.resize(asked).refusal.empty() && staged.pages().pool().report().total.pages == 12,
              "deferred growth uses the requested size including the staging ring");
        uint64_t wait = 0;
        check(staged.refill(16, wait, err) == 9 && staged.holds(1, 2),
              "deferred growth admits the full ranking beyond the initial chunk");
    }
    RamExperts ram;
    std::string err;
    // room for 12 pages: experts 0-2 of every layer (12 pages)
    check(ram.open(ssd, 12 * kPage + 2 * 2 * kPage, 2, layout, config, kBlobs, kExperts, ranking, err), err.c_str());
    check(ssd.reads == 0 && ram.pages().is_refill_wanted(), "open performs no expert reads");
    uint64_t startup_wait = 0;
    check(ram.refill(16, startup_wait, err) == 9, "refill brings in the experts that fit");
    check(ssd.batches == 1, "a refill submits its experts in one SSD read");
    const ExpertTraffic& traffic = ram.pages().traffic();
    check(traffic.loads == 9 && traffic.ssd_reads == 1 && traffic.ssd_bytes == 12 * kPage,
          "the refill's experts and its SSD read are counted");
    check(ram.holds(1, 2) && !ram.holds(0, 3) && ram.pages().pool().report().experts.pages == 12,
          "the pool holds the ranking's first experts");
    {
        Ssd colder_ssd;
        RamExperts colder;
        check(colder.open(colder_ssd, 12 * kPage + 2 * 2 * kPage, 2, layout, config, kBlobs, kExperts, ranking, err),
              err.c_str());
        uint64_t ms = 0;
        check(colder.refill(16, ms, err) == 9, "the colder pool fills on request");
        PagePool& pool = colder.pages().pool();
        check(pool.grow_conversation(9, 8).empty(), "a paused conversation evicts experts");
        pool.remove_conversation(9);
        for (int32_t e = 3; e < 6; ++e)   // colder experts than those it evicted take the pages it left
            for (int32_t l = 0; l < 3; ++l)
                (void) colder.pages().admit(l, e);
        check(pool.find_expert({0, 3}) != no_page && colder.pages().is_refill_wanted() &&
                  colder.refill(16, ms, err) == 0 && pool.find_expert({0, 3}) != no_page &&
                  !colder.pages().is_refill_wanted(),
              "a refill evicts no expert: it waits for free pages");
    }
    {
        Ssd full_ssd;
        RamExperts full;
        check(full.open(full_ssd, 12 * kPage + 2 * 2 * kPage, 2, layout, config, kBlobs, kExperts, ranking, err),
              err.c_str());
        uint64_t ms = 0;
        check(full.refill(16, ms, err) == 9 && full.pages().pool().report().free.pages == 0, "the full pool fills");
        std::vector<float> usage(3 * kExperts, 1.0f);   // the adaptive tier's routing counts
        usage[2 * kExperts + 0] = 0.2f;                  // (2, 0): the least used of the one-page experts held
        usage[0 * kExperts + 5] = 0.1f;
        std::vector<uint8_t> gpu(kPage);
        for (uint64_t i = 0; i < kPage; ++i)
            gpu[i] = get_byte(0, 5, i);
        check(!full.keep_copy({0, 5}, gpu.data(), usage) && !full.holds(0, 5) && full.holds(2, 0),
              "a full pool keeps no copy of an expert used less than every one of its size it holds");
        usage[0 * kExperts + 5] = 0.2f;
        check(!full.keep_copy({0, 5}, gpu.data(), usage) && full.holds(2, 0),
              "equal routing counts do not displace a RAM expert");
        check(!full.keep_copy({0, 5}, gpu.data(), {}) && full.holds(2, 0),
              "missing routing counts count as zero and do not displace an expert");
        usage[0 * kExperts + 5] = 0.3f;
        check(full.keep_copy({0, 5}, gpu.data(), usage) && full.holds(0, 5) && !full.holds(2, 0) &&
                  is_expert(full.blob(0, 5), 0, 5) && full_ssd.reads == 9,
              "a copy takes the pages of the least used expert of its size when that is used less");
        usage[0 * kExperts + 5] = 0.9f;
        usage[0 * kExperts + 4] = 0.5f;
        for (uint64_t i = 0; i < kPage; ++i)
            gpu[i] = get_byte(0, 4, i);
        check(!full.keep_copy({0, 4}, gpu.data(), usage), "every expert of its size is used more");
        std::vector<int32_t> on_gpu(3 * kExperts, -1);
        on_gpu[2 * kExperts + 1] = 0;   // (2, 1), used as much as any: a GPU holds it too
        full.set_gpu_check([&](ExpertKey k) { return on_gpu[(size_t) (k.layer * kExperts + k.expert)] >= 0; });
        check(full.keep_copy({0, 4}, gpu.data(), usage) && full.holds(0, 4) && !full.holds(2, 1),
              "a copy takes the pages of an expert a GPU also holds first");
        full.set_gpu_check(nullptr);
    }
    {   // a copy use_blobs gave a GPU goes first, until use_if_held says the GPU dropped the expert
        Ssd order_ssd;
        RamExperts order;
        check(order.open(order_ssd, 12 * kPage + 2 * 2 * kPage, 2, layout, config, kBlobs, kExperts, ranking, err),
              err.c_str());
        uint64_t ms = 0;
        check(order.refill(16, ms, err) == 9 && order.pages().pool().report().free.pages == 0, "the pool fills");
        const ExpertKey taken[] = {{0, 0}, {0, 1}};
        const uint64_t bytes[] = {kPage, kPage};
        check(order.use_blobs(taken, bytes, 2, [](const uint8_t* const*) { return true; }) &&
                  order.use_if_held({0, 1}) && !order.use_if_held({0, 5}) && !order.use_if_held({3, 0}),
              "use_if_held counts a use of the experts the pool holds only");
        std::this_thread::sleep_for(std::chrono::milliseconds(2));   // the pool's clock counts milliseconds
        order.begin_layer(2, nullptr, 0);
        check(is_expert(order.blob(2, 5), 2, 5) && is_expert(order.blob(2, 6), 2, 6) && order.holds(2, 5) &&
                  order.holds(2, 6) && !order.holds(0, 0) && order.holds(0, 1),
              "experts read from the SSD take the pages of the demoted copy, not of the one used again");
    }
    {
        Ssd later_ssd;
        RamExperts later;
        check(later.open(later_ssd, 12 * kPage + 4 * kPage, 2, layout, config, kBlobs,
                         kExperts, ranking, err), err.c_str());
        check(later_ssd.reads == 0, "the startup pool is empty");
        std::vector<int32_t> residency(3 * kExperts, -1);
        residency[0] = 0;
        later.pages().stop_wanting_if([&](ExpertKey k) {
            return residency[(size_t) (k.layer * kExperts + k.expert)] >= 0;
        });
        uint64_t ms = 0;
        check(later.refill(1, ms, err) == 1 && later.holds(1, 0) && !later.holds(0, 0),
              "the RAM's fill skips an expert a GPU holds");
        check(!later.holds(1, 5) && later.pages().replace({1, 0}, {1, 5}, err) == 1 && later.holds(1, 0) &&
                  later.holds(1, 5) && is_expert(later.blob(1, 5), 1, 5),
              "while the pool has free pages, an expert brought in pushes none out");
        check(is_expert(later.blob(2, 7), 2, 7), "a conversation can read before refill completes");
        const uint64_t loads_before_failure = later.pages().traffic().loads;
        later_ssd.fail = true;
        check(later.refill(2, ms, err) == -1 && !later.holds(2, 0) && !later.holds(0, 1) &&
                  later.pages().traffic().loads == loads_before_failure,
              "a failed SSD batch publishes none of its experts");
        later_ssd.fail = false;
        check(later.pages().is_refill_wanted() && later.refill(2, ms, err) == 2 && later.holds(2, 0) &&
                  later.holds(0, 1), "a failed refill keeps its experts eligible for retry");
    }
    check(is_expert(ram.blob(1, 2), 1, 2) && !ram.transient(1, 2), "an expert in the pool is its bytes there");
    const int filled = ssd.reads;
    check(is_expert(ram.blob(2, 5), 2, 5) && ram.transient(2, 5) && ssd.reads == filled + 1,
          "an expert outside the pool is read into the ring");
    const int64_t wanted[] = {3, 4, 5};
    ram.prefetch(0, wanted, 3);   // two buffers: the third read takes the first one again
    check(ssd.reads == filled + 4 && is_expert(ram.blob(0, 5), 0, 5) && ssd.reads == filled + 4,
          "a prefetched expert is not read again");
    check(is_expert(ram.blob(0, 3), 0, 3) && ssd.reads == filled + 5, "a buffer the ring took back is read again");
    std::vector<uint8_t> out(2 * kPage);
    check(ram.copy_blob(1, 0, out.data()) && is_expert(out.data(), 1, 0) && ram.copy_blob(1, 6, out.data()) &&
              is_expert(out.data(), 1, 6),
          "copy_blob gives the pool's and the SSD's experts");
    check(traffic.hits == 2 && traffic.misses == 4, "each read counts a hit or, outside the pool, a miss");
    {
        const ExpertKey keys[] = {{1, 0}, {1, 6}, {2, 6}};   // one the pool holds, two it does not
        const uint64_t bytes[] = {kBlobs[1], kBlobs[1], kBlobs[2]};
        const int reads = ssd.reads, batches = ssd.batches;
        check(ram.use_blobs(keys, bytes, 3, [&](const uint8_t* const* from) {
                  return is_expert(from[0], 1, 0) && is_expert(from[1], 1, 6) && is_expert(from[2], 2, 6);
              }) && ssd.reads == reads + 2 && ssd.batches == batches + 1 &&
                  !ram.holds(1, 6) && !ram.holds(2, 6),
              "use_blobs gives held experts and reads the others in one batch");
        ssd.fail = true;
        check(!ram.use_blobs(keys, bytes, 3, [](const uint8_t* const*) {
                  check(false, "a failed read must not call the consumer");
                  return true;
              }), "use_blobs fails when the SSD read fails");
        ssd.fail = false;
    }

    {
        RamExperts trunk;
        check(trunk.open(ssd, 4 * kPage, 1, layout, config, {kBlobs[0]}, kExperts, {{0, 0}}, err), err.c_str());
        const ExpertKey key{2, 6};
        const uint64_t bytes = kBlobs[2];
        check(trunk.use_blobs(&key, &bytes, 1, [](const uint8_t* const* from) {
                  return is_expert(from[0], 2, 6);
              }), "use_blobs reads a drafter layer past the RAM pool's layers");
        check(!trunk.use_blobs(&key, &bytes, 1, [](const uint8_t* const*) { return false; }),
              "use_blobs reports a consumer failure");
    }

    PagePool& pool = ram.pages().pool();
    check(pool.grow_conversation(9, 8).empty(), "a paused conversation takes pages");
    check(pool.report().experts.pages <= 12 - 5 && traffic.evictions > 0, "it took experts' pages");
    check(is_expert(ram.blob(2, 2), 2, 2) && is_expert(ram.blob(1, 7), 1, 7), "an evicted expert is read from the SSD");
    std::vector<uint8_t> gpu(kPage);
    for (uint64_t i = 0; i < kPage; ++i)
        gpu[i] = get_byte(0, 7, i);
    pool.remove_conversation(9);
    std::vector<float> usage(3 * kExperts, 0.0f);   // the adaptive tier's routing counts
    usage[7] = 1.0f;
    ram.keep_copy({0, 7}, gpu.data(), usage);   // a GPU's evicted expert, used more than any the pool holds
    check(ram.holds(0, 7) && is_expert(ram.blob(0, 7), 0, 7),
          "an expert a GPU evicts is copied in when there is room or a less used expert of its size");
    uint64_t wait_ms = 0;
    check(ram.pages().is_refill_wanted() && ram.refill(16, wait_ms, err) >= 1, "the evicted experts come back");
    std::this_thread::sleep_for(std::chrono::milliseconds(2));   // the pool's clock counts milliseconds
    ram.begin_layer(1, nullptr, 0);
    check(!ram.holds(1, 5) && is_expert(ram.blob(1, 5), 1, 5) && ram.holds(1, 5),
          "an expert a step reads from the SSD takes the place of one used before the layer");
    int32_t gone = 0, in = 0;   // one expert of layer 2 the pool holds, one it does not
    while (!ram.holds(2, gone))
        ++gone;
    while (ram.holds(2, in))
        ++in;
    const int before = ssd.reads;
    const ExpertTraffic was = traffic;
    check(ram.pages().replace({2, gone}, {2, in}, err) == 1 && ram.holds(2, in) && !ram.holds(2, gone) &&
              ssd.reads == before + 1 && is_expert(ram.blob(2, in), 2, in) && traffic.swaps == was.swaps + 1 &&
              traffic.loads == was.loads + 1,
          "an expert replaced in place leaves, and the other takes its pages with its own bytes");
    // one expert the pool holds in `layer`, and one it does not
    const auto find_pair = [&](int32_t layer, ExpertKey& held, ExpertKey& missing) {
        held = missing = {layer, -1};
        for (int32_t e = 0; e < kExperts; ++e)
            (ram.holds(layer, e) ? held : missing).expert = e;
        check(held.expert >= 0 && missing.expert >= 0, "the layer has an expert in the pool and one outside it");
    };
    std::vector<ExpertPages::Claim> claims;
    ExpertKey outs[2], ins[2];
    for (int k = 0; k < 2; ++k) {
        find_pair(2 * k, outs[k], ins[k]);
        check(ram.pages().claim(outs[k], ins[k], claims) && !ram.holds(outs[k].layer, outs[k].expert) &&
                  !ram.holds(ins[k].layer, ins[k].expert),
              "a claimed expert waits for its batch, and the expert it replaces has left");
    }
    const int batches = ssd.batches;
    check(ram.pages().land(claims, err) == 2 && ssd.batches == batches + 1 &&
              std::all_of(ins, ins + 2, [&](ExpertKey k) {
                  return ram.holds(k.layer, k.expert) && is_expert(ram.blob(k.layer, k.expert), k.layer, k.expert);
              }),
          "a batch's experts are read together and come in with their bytes");
    // two experts a GPU evicts at once, used more than any the pool holds, are copied in with one search
    ExpertKey kept[2], unused;
    find_pair(0, unused, kept[0]);
    find_pair(2, unused, kept[1]);
    std::vector<std::vector<uint8_t>> evicted(2, std::vector<uint8_t>(kPage));
    std::vector<RamExperts::Leaving> leaving;
    for (int k = 0; k < 2; ++k) {
        for (uint64_t i = 0; i < kPage; ++i)
            evicted[(size_t) k][i] = get_byte(kept[k].layer, kept[k].expert, i);
        usage[(size_t) (kept[k].layer * kExperts + kept[k].expert)] = 5.0f;
        leaving.push_back({kept[k], evicted[(size_t) k].data()});
    }
    std::vector<bool> copied;
    check(ram.keep_copies(leaving, usage, &copied) == 2 && copied == std::vector<bool>{true, true} &&
              std::all_of(kept, kept + 2, [&](ExpertKey k) {
                  return ram.holds(k.layer, k.expert) && is_expert(ram.blob(k.layer, k.expert), k.layer, k.expert);
              }),
          "experts a GPU evicts together are copied in together, each with its own bytes");
    const auto check_bytes = [&] {
        for (int64_t l = 0; l < 3; ++l)
            for (int64_t e = 0; e < kExperts; ++e)
                check(!ram.holds(l, e) || is_expert(ram.blob(l, e), l, e), "every expert in the pool has its bytes");
    };
    check_bytes();

    // a second chunk: the experts that did not fit come in; a paused conversation in it moves when it is given back
    check(ram.resize(ram.ring_bytes() + 24 * kPage).refusal.empty() && pool.report().total.pages == 24,
          "growing adds a chunk");
    while (ram.pages().is_refill_wanted() && ram.refill(16, wait_ms, err) > 0) {
    }
    check(pool.report().experts.pages > 12, "the experts that did not fit come in");
    check(pool.grow_conversation(9, 8).empty(), "a conversation takes pages in the larger pool");
    std::vector<uint8_t*> blocks;
    for (size_t r = 0; r < 2; ++r)
        for (const PageId p : pool.conversation_blocks(9, r))
            blocks.push_back(pool.page_address(p));
    for (size_t i = 0; i < blocks.size(); ++i)
        std::memset(blocks[i], (int) (i + 1), kPage);
    pool.set_paused(9, true);
    check(ram.resize(ram.ring_bytes() + 12 * kPage).refusal.empty() && pool.report().total.pages == 12,
          "shrinking gives the chunk back");
    size_t i = 0;
    for (size_t r = 0; r < 2; ++r)
        for (const PageId p : pool.conversation_blocks(9, r))
            check(p < 12 && pool.page_address(p)[0] == (uint8_t) ++i && pool.page_address(p)[kPage - 1] == (uint8_t) i,
                  "the conversation's pages keep their bytes in the first chunk");
    check_bytes();

    // a new ranking of layer 1's experts only (a card that runs that layer alone now): the others leave
    pool.remove_conversation(9);
    std::vector<ExpertKey> layer1;
    for (int32_t e = 0; e < kExperts; ++e)
        layer1.push_back({1, e});
    ram.pages().set_ranking(layer1, 4);
    bool others_left = true;
    for (int32_t e = 0; e < kExperts; ++e)
        others_left = others_left && !ram.holds(0, e) && !ram.holds(2, e);
    check(others_left && !ram.holds(1, 7), "the experts outside the new ranking's first leave");
    while (ram.pages().is_refill_wanted() && ram.refill(16, wait_ms, err) > 0) {
    }
    check(ram.holds(1, 0) && ram.holds(1, 3) && !ram.holds(1, 4) && pool.report().experts.pages == 8,
          "the new ranking's first come in");
    check_bytes();
    const auto before_speed_test = traffic.get_counts();
    check(ram.time_ssd_reads(0) > 0 && traffic.get_counts() == before_speed_test,
          "the SSD speed probe leaves traffic counters unchanged");
    {   // async keep_copies + use_blobs staging reuse wait through before_reuse
        Ssd async_ssd;
        RamExperts async_ram;
        check(async_ram.open(async_ssd, 12 * kPage + 2 * 2 * kPage, 2, layout, config, kBlobs, kExperts, ranking, err),
              err.c_str());
        uint64_t ms = 0;
        check(async_ram.refill(16, ms, err) == 9, "async test pool fills");
        int waits = 0;
        async_ram.set_before_reuse([&] { ++waits; });
        std::vector<float> u(3 * kExperts, 1.0f);
        u[0 * kExperts + 6] = 5.0f;
        u[2 * kExperts + 0] = 0.1f;
        std::vector<uint8_t> gpu6(kPage);
        for (uint64_t j = 0; j < kPage; ++j)
            gpu6[j] = get_byte(0, 6, j);
        void* const fake_stream = (void*) (uintptr_t) 1;
        check(async_ram.keep_copies({{{0, 6}, gpu6.data(), -1, fake_stream}}, u) == 1 && async_ram.holds(0, 6),
              "async keep_copies admits the expert on the given stream");
        const uint64_t ver_pending = async_ram.get_places_version();
        check(async_ram.device_alias(0, 6) == nullptr, "device_alias hides an expert while its D2H copy is pending");
        // Reading a different held expert does not wait; reading the pending one triggers before_reuse and clears it.
        const int waits_after_keep = waits;
        (void) async_ram.blob(0, 0);
        check(waits == waits_after_keep, "reading a non-pending expert does not wait for D2H");
        check(is_expert(async_ram.blob(0, 6), 0, 6) && waits == waits_after_keep + 1 &&
                  async_ram.get_places_version() > ver_pending,
              "reading a pending D2H expert waits via before_reuse and advances places_version");
        // A second async keep_copies cleared explicitly by clear_pending_moves does not wait on subsequent reads.
        u[0 * kExperts + 7] = 6.0f;
        std::vector<uint8_t> gpu7(kPage);
        for (uint64_t j = 0; j < kPage; ++j)
            gpu7[j] = get_byte(0, 7, j);
        check(async_ram.keep_copies({{{0, 7}, gpu7.data(), -1, fake_stream}}, u) == 1,
              "second async keep_copies succeeds");
        const uint64_t ver2 = async_ram.get_places_version();
        const int waits2 = waits;
        async_ram.clear_pending_moves();
        check(async_ram.get_places_version() > ver2 && is_expert(async_ram.blob(0, 7), 0, 7) && waits == waits2,
              "clear_pending_moves publishes pending D2H copies without waiting on read");
        // use_blobs waits before reusing gpu_staging_ across consecutive SSD misses unless clear_pending_moves ran.
        const ExpertKey miss1{0, 5};
        const uint64_t b1 = kPage;
        const int w_u0 = waits;
        check(async_ram.use_blobs(&miss1, &b1, 1, [](const uint8_t* const*) { return true; }) && waits == w_u0,
              "first SSD-miss use_blobs does not wait");
        check(async_ram.use_blobs(&miss1, &b1, 1, [](const uint8_t* const*) { return true; }) && waits == w_u0 + 1,
              "consecutive SSD-miss use_blobs waits before overwriting gpu_staging_");
        async_ram.clear_pending_moves();
        check(async_ram.use_blobs(&miss1, &b1, 1, [](const uint8_t* const*) { return true; }) && waits == w_u0 + 1,
              "clear_pending_moves releases gpu_staging_ for reuse without waiting");

        // An expert that leaves a GPU takes the place of the copy that is needed least: the GPUs' most used expert's.
        std::vector<ExpertKey> held, gone;
        for (const int32_t l : {0, 2})
            for (int32_t e = 0; e < kExperts; ++e)
                (async_ram.holds(l, e) ? held : gone).push_back({l, e});
        check(held.size() >= 4 && gone.size() >= 3, "the async test pool has and lacks a few one-page experts");
        const auto is_same = [](ExpertKey a, ExpertKey b) { return a.layer == b.layer && a.expert == b.expert; };
        const auto count = [&](ExpertKey k) -> float& { return u[(size_t) (k.layer * kExperts + k.expert)]; };
        const auto holds = [&](ExpertKey k) { return async_ram.holds(k.layer, k.expert); };
        const auto leave = [&](ExpertKey k) {
            return async_ram.keep_copies({{k, gpu7.data(), -1, fake_stream}}, u) == 1;
        };
        std::fill(u.begin(), u.end(), 1.0f);
        count(held[0]) = 0.5f;   // (in RAM alone, and used least)
        count(held[1]) = 3.0f;
        count(held[2]) = 9.0f;
        async_ram.set_gpu_check([&](ExpertKey k) { return is_same(k, held[1]) || is_same(k, held[2]); });
        int before = waits;
        check(leave(gone[0]) && !holds(held[2]) && holds(held[1]) && holds(held[0]) && waits == before,
              "the copy of the GPUs' most used expert goes first, without a wait while no copy reads it");
        // While a copy into a GPU may still read a page, the page is no spare one, and its reuse waits.
        check(async_ram.use_blobs(&held[1], &b1, 1, [](const uint8_t* const*) { return true; }, true) &&
                  leave(gone[1]) && holds(held[1]) && !holds(held[0]) && waits == before,
              "an expert that is being copied to a GPU keeps its copy, and the least used one goes");
        std::fill(u.begin(), u.end(), 7.0f);
        count(held[1]) = 0.5f;
        before = waits;
        check(leave(gone[2]) && !holds(held[1]) && waits == before + 1,
              "reusing a page that is being read waits first");
        // A copy made ahead takes only a spare one's place, after those that really leave.
        async_ram.clear_pending_moves();
        for (const int32_t l : {0, 2})
            for (int32_t e = 0; e < kExperts; ++e)
                if (!async_ram.holds(l, e))
                    gone.push_back({l, e});
        const ExpertKey spare = gone[0], ahead = gone[gone.size() - 1], leaves = gone[gone.size() - 2];
        std::fill(u.begin(), u.end(), 1.0f);
        count(ahead) = 9.0f;
        count(leaves) = 2.0f;
        async_ram.set_gpu_check([&](ExpertKey k) { return is_same(k, spare); });
        const std::vector<RamExperts::Leaving> both{{ahead, gpu7.data(), -1, fake_stream, true},
                                                    {leaves, gpu7.data(), -1, fake_stream}};
        check(async_ram.keep_copies(both, u) == 1 && holds(leaves) && !holds(ahead) && !holds(spare),
              "an expert that leaves goes before one that is copied ahead, which takes no place but a spare copy's");
        async_ram.set_gpu_check(nullptr);
        async_ram.clear_pending_moves();
    }
    {
        // a start in memory that runs out after 2 of the 4 chunks asked for (another program holds the rest)
        std::vector<std::unique_ptr<uint8_t[]>> taken;
        ChunkMemory short_memory;
        short_memory.alloc = [&taken](uint64_t n) {
            return taken.size() < 2 ? taken.emplace_back(new uint8_t[n]).get() : nullptr;
        };
        short_memory.free = [&taken](uint8_t* p) {
            std::erase_if(taken, [p](const std::unique_ptr<uint8_t[]>& c) { return c.get() == p; });
        };
        short_memory.copy = [](uint8_t* to, const uint8_t* from, uint64_t n) {
            std::memcpy(to, from, (size_t) n);
            return true;
        };
        PagePoolConfig chunks = config;
        chunks.chunk_bytes = 4 * kPage;
        ExpertPages short_pages;
        check(short_pages.open(std::move(short_memory), 16 * kPage, layout, chunks, kBlobs, kExperts, kExperts * 3,
                               ranking, {}, err),
              err.c_str());
        check(short_pages.pool().report().total.pages == 8, "a start keeps the chunks the memory had room for");
    }
    std::printf("ram_experts_test: %d checks passed\n", checks);
    return 0;
}
