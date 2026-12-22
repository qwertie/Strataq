// The memory report's JSON (memory_report.hpp), which the app reads as its MemoryReport, and the memory manager's
// books.
#include "strata/common/serve/memory_report.hpp"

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
    MemoryReport r;
    Memory& gpu = r.gpu(0);
    gpu.name = "Radeon 8060S Graphics";
    gpu.total = 1000;
    gpu.shared = 600;
    gpu.free = 300;
    gpu.unified = true;
    gpu.add("weights", 100);
    gpu.add("experts", 400);
    gpu.add("drafter", 0);
    gpu.add("experts", 50);
    r.at("ram").paused_budget = 800;
    check(&r.at("gpu0") == &gpu && r.memories.size() == 2, "at() finds a memory by its id");
    r.add_settings({{"max-context-live", 32768}, {"concurrent", 1}});
    r.settings.emplace_back("gpu-mib", "18000,10000");
    r.settings.emplace_back("ram-mib", "5000");
    r.pause_directory = "C:\\pause files";
    r.conversations = {{.id = "conversation0", .count = 3, .capacity = 32768, .bytes = 9999, .last_tokens_at = 17},
                       {.id = "parked1", .place = "ram", .state = "parked", .count = 3, .capacity = 3, .bytes = 200},
                       {.id = "parked3", .place = "disk", .state = "parked", .count = 1, .capacity = 1, .bytes = 70}};
    const std::string text = format_memory_report(r).text();
    const auto has = [&](const std::string& in, const char* part) { return in.find(part) != std::string::npos; };
    check(has(text, R"({"id":"gpu0","unified":true,"name":"Radeon 8060S Graphics","total":1000,"free":300,)"
                    R"("shared":600,"extra":{},"uses":{"weights":100,"experts":450},"blocks":[]})"), "a memory and its uses");
    check(has(text, R"("id":"ram","unified":false,"pausedCount":1,"pausedBudget":800,)") &&
          has(text, R"("uses":{"paused":200})") && has(text, R"("uses":{"paused":70})"),
          "the parked conversations count where they are");
    check(has(text, R"("settings":{"max-context-live":32768,"concurrent":1,"gpu-mib":"18000,10000","ram-mib":5000})"),
          "whole numbers are numbers, lists stay text");
    check(has(text, R"({"id":"conversation0","place":"vram","state":"holding","count":3,"capacity":32768,)"
                    R"("bytes":9999,"lastTokensAt":17})") && !has(text, R"("lastTokensAt":0)"), "the conversations");
    check(has(text, R"("expertFill":{"loaded":true,"pending":0},"pauseDirectory":"C:\\pause files"})"),
          "the start-up fill and the folder; no shortfall");
    MemoryReport pool;
    pool.shortfall = "the GPU's pool: out of memory";
    Memory& card = pool.gpu(1);
    card.pool_pages = 1000;
    card.allocated_pages = 973;
    card.fragmented_pages = 2;
    card.setting = 512;
    card.smallest = 256;
    card.largest = 2048;
    card.pool_offset = 10;
    card.dedicated_room = 0;
    card.share = strata::platform::GpuLocalMemory{100, 120, 30, 8};
    card.traffic = {{"hits", 7}, {"loads", 3}};
    card.add_blocks({{{"experts", "Pool", "Layer 2"}, 20, "expert/2", {7}},
                     {{"experts", "Pool", "Layer 2"}, 20, "expert/2", {8}}});
    const std::string pooled = format_memory_report(pool).text();
    check(has(pooled, R"("setting":512,"smallest":256,"largest":2048,"poolOffset":10,)"), "a pool's setting and range");
    check(has(pooled, R"("extra":{"pool_pages":1000,"allocated_pages":973,"fragmented_pages":2,"dedicated_room":0,)"
                      R"("in_share":30,"share_free":0,"borrowed":8})"),
          "no dedicated room is distinct from an unknown one; the free share is 0 when programs commit more");
    check(has(pooled, R"("uses":{"experts":40},"blocks":[{"category":"experts","pool":"Pool","label":"Layer 2",)"
                      R"("bytes":40,"group":"expert/2","ids":[7,8]}],"traffic":{"hits":7,"loads":3})"),
          "blocks of one name add up and keep who is in them");
    check(has(pooled, R"("shortfall":"the GPU's pool: out of memory")"), "a change's shortfall");
    strata::core::MemoryManager manager;
    int allocation = 0;
    manager.add(&allocation, 42, "ram", {"other", "Drafter", "Working buffers"}, true);
    check(manager.get_blocks("ram").size() == 1 && manager.get_mapped_bytes() == 42,
          "mapped RAM is counted once with its owning labels");
    manager.set_label(&allocation, {"", "Page pool", "Backing"});
    check(manager.get_blocks("ram").empty() && manager.get_mapped_bytes() == 42,
          "pool backing is excluded from totals but retains its mapping");
    manager.remove(&allocation);
    check(manager.get_mapped_bytes() == 0, "release removes the allocation's mapping and labels");
    manager.add(&allocation, 42, "ram", {"other", "Pool", "First lifetime"});
    const uint64_t first_id = manager.get_allocation_id(&allocation);
    manager.add(&allocation, 84, "ram", {"other", "Pool", "Reused address"});
    manager.remove_if_current(&allocation, first_id);
    check(manager.get_blocks("ram").at(0).bytes == 84,
          "a completed release cannot erase another thread's new allocation at the same address");
    manager.remove_if_current(&allocation, manager.get_allocation_id(&allocation));
    check(manager.get_blocks("ram").empty(), "a matching lifetime is removed");
    uint8_t storage[128];
    manager.add(storage, sizeof storage, "ram", {"other", "Device allocations", "Engine buffers"}, true);
    check(!manager.mark_pool_backing(storage, 0, "Page pool") &&
              manager.get_blocks("ram").at(0).name.label == "Engine buffers",
          "an empty view does not claim an allocation or rename its unpooled bytes");
    check(manager.mark_pool_backing(storage + 13, 64, "Page pool") &&
              manager.mark_pool_backing(storage + 13, 64, "Page pool") &&
              manager.get_blocks("ram").at(0).bytes == 64,
          "repeated registration of an aligned view does not subtract its bytes twice");
    check(manager.mark_pool_backing(storage + 50, 40, "Page pool") &&
              manager.get_blocks("ram").at(0).bytes == 51,
          "overlapping backing ranges are counted as one union");
    check(!manager.mark_pool_backing(storage + 127, 2, "Page pool") &&
              manager.get_blocks("ram").at(0).bytes == 51,
          "a range outside its allocation changes nothing");
    check(manager.mark_pool_backing(storage, sizeof storage, "Page pool") &&
              manager.get_blocks("ram").empty() && manager.get_mapped_bytes() == sizeof storage,
          "fully covered backing disappears from categories while mapped RAM is counted once");
    manager.remove(storage);
    std::printf("memory_report_test: %d checks passed\n", checks);
    return 0;
}
