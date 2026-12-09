// The parts of strataq-util's hardware monitor that need no hardware (hardware_monitor.hpp): the JSON line, an amdgpu
// card's sysfs files, /proc/diskstats and Windows' GPU engine counters.
#include "strata/base/platform/hardware_monitor.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>

using namespace strata::platform;

namespace {
int checks = 0;
void check(bool value, const char* description) {
    ++checks;
    if (!value) {
        std::fprintf(stderr, "FAIL: %s\n", description);
        std::exit(1);
    }
}

void write_file(const std::filesystem::path& path, const char* text) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream(path) << text;
}
}  // namespace

int main() {
    HardwareReading r;
    GpuReading& g = r.gpus.emplace_back();
    g.device = 1;
    g.name = "Card \"X\"";
    g.load = 37.5;
    g.memory_used = 6ull << 30;
    check(format_hardware_line(r) ==
              "{\"gpus\":[{\"device\":1,\"name\":\"Card \\\"X\\\"\",\"load\":37.5,\"memory_used\":6442450944}]}\n",
          "a line has only the values that were read, the name escaped");
    r.disk_read = 1.5e9;
    check(format_hardware_line(r).find("],\"disk_read\":1500000000}\n") != std::string::npos,
          "the disks' read rate follows the GPUs");

    const std::filesystem::path card = std::filesystem::temp_directory_path() / "strataq_hardware_monitor_test";
    std::filesystem::remove_all(card);
    write_file(card / "gpu_busy_percent", "42\n");
    write_file(card / "mem_info_vram_used", "1073741824\n");
    write_file(card / "mem_info_vram_total", "17163091968\n");
    write_file(card / "mem_info_gtt_used", "2048\n");
    write_file(card / "hwmon" / "hwmon3" / "temp1_input", "61000\n");
    write_file(card / "hwmon" / "hwmon3" / "power1_average", "142000000\n");
    write_file(card / "current_link_speed", "16.0 GT/s PCIe\n");
    write_file(card / "current_link_width", "16\n");
    write_file(card / "max_link_speed", "32.0 GT/s PCIe\n");
    GpuReading amd;
    read_amdgpu_folder(card.string(), amd);
    check(amd.load == 42.0 && amd.memory_used == 1073741824ull && amd.memory_size == 17163091968ull &&
              amd.shared_used == 2048ull, "an amdgpu card's load and memory");
    check(amd.temperature == 61.0 && amd.power == 142.0 && !amd.power_limit, "its hwmon folder's units, without a cap");
    check(amd.pcie_gen == 4 && amd.pcie_width == 16 && amd.pcie_gen_max == 5 && !amd.pcie_width_max,
          "its PCIe link, generations from GT/s");
    GpuReading none;
    read_amdgpu_folder((card / "missing").string(), none);
    check(!none.load && !none.temperature, "a missing folder leaves the reading as it was");
    std::filesystem::remove_all(card);

    check(sum_disk_reads("   8       0 sda 100 0 1000 0 0 0 0 0 0 0 0\n"
                         "   8       1 sda1 50 0 600 0 0 0 0 0 0 0 0\n"
                         " 259       0 nvme0n1 10 0 20 0 0 0 0 0 0 0 0\n"
                         " 259       1 nvme0n1p1 10 0 20 0 0 0 0 0 0 0 0\n"
                         "   7       0 loop0 10 0 4000 0 0 0 0 0 0 0 0\n"
                         " 253       0 dm-0 10 0 4000 0 0 0 0 0 0 0 0\n") == (1000 + 20) * 512ull,
          "whole disks only: no partitions, loop or device-mapper devices");

    const auto loads = sum_engine_loads({{"pid_1_luid_0x00000000_0x0000D1F5_phys_0_eng_0_engtype_3D", 30},
                                         {"pid_2_luid_0x00000000_0x0000D1F5_phys_0_eng_0_engtype_3D", 25},
                                         {"pid_2_luid_0x00000000_0x0000D1F5_phys_0_eng_3_engtype_Compute", 40},
                                         {"pid_3_luid_0x00000000_0x0000AAAA_phys_0_eng_0_engtype_3D", 5}});
    check(loads.size() == 2 && loads.at("luid_0x00000000_0x0000d1f5") == 55 &&
              loads.at("luid_0x00000000_0x0000aaaa") == 5,
          "an adapter's load is its busiest engine's, its processes added up");
    check(get_luid_instance({0xf5, 0xd1, 0, 0, 1, 0, 0, 0}) == "luid_0x00000001_0x0000d1f5",
          "a LUID's instance name gives its high part first");

    std::printf("hardware_monitor_test: %d checks passed\n", checks);
    return 0;
}
