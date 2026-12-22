// strata/base/platform/hardware_monitor.hpp - the readings of `strataq-util --hardware-monitor`, which the app's
// Activity page shows (app/src/engine/hardware-monitor.ts): each GPU's load, memory, temperature, power and PCIe
// traffic, and the disks' read rate. The sources need no GPU context: NVIDIA's NVML library (nvml.hpp), Windows'
// performance counters (Task Manager's GPU and disk figures, found by their English names so that the system's language
// does not matter) and, on Linux, the amdgpu driver's sysfs files and /proc/diskstats.  A value no source has is left
// out.
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace strata::platform {

/// A GPU as the GPU runtime describes it, which tells the sources which card is which.
struct GpuIdentity {
    int device = 0;                 ///< the runtime's device number, as in the memory report's `gpu<N>`
    std::string name;
    std::string pci_bus_id;         ///< "0000:03:00.0"; empty when the runtime does not say
    std::optional<std::array<unsigned char, 8>> luid;   ///< the Windows display adapter's id
    uint64_t memory_size = 0;       ///< its own memory (an APU's dedicated share) in bytes; 0: unknown
};

/// One GPU's readings; a value no source has is unset.
struct GpuReading {
    int device = 0;
    std::string name;
    std::optional<double> load;               ///< percent busy (Windows: its busiest engine, as Task Manager shows)
    std::optional<uint64_t> memory_used;      ///< bytes of its own memory in use, by all programs
    std::optional<uint64_t> memory_size;
    std::optional<uint64_t> shared_used;      ///< bytes of system RAM it holds (Windows' shared GPU memory, GTT)
    std::optional<double> temperature;        ///< degrees Celsius
    std::optional<double> power, power_limit; ///< watts
    std::optional<int> pcie_gen, pcie_width, pcie_gen_max, pcie_width_max;
    std::optional<double> to_gpu, from_gpu;   ///< PCIe traffic, bytes per second
};

/// One reading of the machine.
struct HardwareReading {
    std::vector<GpuReading> gpus;
    std::optional<double> disk_read;          ///< bytes per second read from the disks, all together
};

/// Formats `reading` as one line of JSON, ending in a newline, with each set value under its field's name
/// (`load`, `memory_used`, `to_gpu`, ...).
std::string format_hardware_line(const HardwareReading& reading);

/// Reads the hardware each time it is asked.  A rate (disk reads, Windows' GPU load) is the change since the previous
/// read, so the first read lacks it.
class HardwareMonitor {
public:
    explicit HardwareMonitor(std::vector<GpuIdentity> gpus);
    ~HardwareMonitor();
    HardwareReading read();

private:
    struct Sources;
    /// Reads what NVML says of the card whose NVML handle is `device` into `g`.
    void read_nvml_card(void* device, GpuReading& g) const;

    std::vector<GpuIdentity> gpus_;
    std::unique_ptr<Sources> sources_;
};

// The parts of HardwareMonitor::read that need no hardware, for tests:

/// Reads the amdgpu driver's files in a card's sysfs folder (`/sys/bus/pci/devices/<bus id>`) into `g`: its load,
/// memory, GTT (shared) use, the temperature and power of its hwmon folder, and its PCIe link.  Leaves `g` as it was
/// where a file is missing.
void read_amdgpu_folder(const std::string& folder, GpuReading& g);

/// Gets the bytes read so far from the whole disks in `/proc/diskstats` (`text`): partitions and virtual devices
/// (loop, ram, zram, dm, md), whose reads a whole disk counts too, are left out.
uint64_t sum_disk_reads(const std::string& text);

/// Gets each display adapter's load from Windows' "GPU Engine(*)\Utilization Percentage" readings (instance name,
/// percent): each engine's processes added up, the adapter's busiest engine taken, as Task Manager does.  Keyed by
/// the adapter part of the instance names ("luid_0x00000000_0x0000d1f5"), in lower case.
std::map<std::string, double> sum_engine_loads(const std::vector<std::pair<std::string, double>>& instances);

/// Gets the adapter part of Windows' GPU counter instance names for the adapter whose LUID is `luid`.
std::string get_luid_instance(const std::array<unsigned char, 8>& luid);

}  // namespace strata::platform
