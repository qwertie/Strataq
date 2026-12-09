// src/base/platform/hardware_monitor.cpp - see strata/base/platform/hardware_monitor.hpp.
#include "strata/base/platform/hardware_monitor.hpp"

#include "strata/base/platform/nvml.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

#if defined(_WIN32)
#include <pdh.h>
#include <pdhmsg.h>
#endif

namespace strata::platform {

namespace {

/// Builds a JSON object one field at a time.
class JsonObject {
public:
    void add_raw(const char* key, const std::string& value) {
        text_ += text_.empty() ? "{" : ",";
        text_ += '"';
        text_ += key;
        text_ += "\":" + value;
    }
    void add(const char* key, const std::string& value) { add_raw(key, quote(value)); }
    template <typename Number>
    void add(const char* key, const std::optional<Number>& value) {
        if (value)
            add_raw(key, format_number(*value));
    }
    std::string get_text() const { return text_.empty() ? "{}" : text_ + "}"; }

private:
    static std::string format_number(double v) {
        char b[40];
        std::snprintf(b, sizeof b, "%.10g", v);
        return b;
    }
    static std::string format_number(uint64_t v) { return std::to_string(v); }
    static std::string format_number(int v) { return std::to_string(v); }
    static std::string quote(const std::string& s) {
        std::string out = "\"";
        for (const char c : s) {
            if (c == '"' || c == '\\') {
                out += '\\';
                out += c;
            } else if ((unsigned char) c < 0x20) {
                char b[8];
                std::snprintf(b, sizeof b, "\\u%04x", (unsigned) c);
                out += b;
            } else {
                out += c;
            }
        }
        return out + "\"";
    }

    std::string text_;
};

std::optional<std::string> read_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        return std::nullopt;
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

/// Reads a sysfs file that holds one number; unset when it is missing or holds none.
std::optional<double> read_number(const std::filesystem::path& path) {
    const std::optional<std::string> text = read_file(path);
    char* end = nullptr;
    const double v = text ? std::strtod(text->c_str(), &end) : 0;
    return text && end != text->c_str() ? std::optional<double>(v) : std::nullopt;
}

std::optional<uint64_t> to_bytes(const std::optional<double>& v) {
    return v ? std::optional<uint64_t>((uint64_t) *v) : std::nullopt;
}

/// Gets the PCIe generation of a sysfs link speed ("16.0 GT/s PCIe").
std::optional<int> read_pcie_gen(const std::filesystem::path& path) {
    const std::optional<double> gts = read_number(path);
    if (!gts)
        return std::nullopt;
    const double speeds[] = {2.5, 5, 8, 16, 32, 64};
    for (int gen = 1; gen <= 6; ++gen)
        if (*gts <= speeds[gen - 1] + 0.1)
            return gen;
    return std::nullopt;
}

std::string get_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return s;
}

/// Tells whether disk `name` of /proc/diskstats is a partition of disk `disk` ("sda1" of "sda", "nvme0n1p2" of
/// "nvme0n1").
bool is_partition_of(const std::string& name, const std::string& disk) {
    if (name.size() <= disk.size() || name.compare(0, disk.size(), disk) != 0)
        return false;
    size_t at = disk.size();
    if (std::isdigit((unsigned char) disk.back()) && name[at++] != 'p')
        return false;
    return at < name.size() && std::all_of(name.begin() + (long) at, name.end(),
                                           [](unsigned char c) { return std::isdigit(c); });
}

#if !defined(_WIN32)
/// Seconds on a steady clock, for the rates.
double get_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
#endif

}  // namespace

std::string format_hardware_line(const HardwareReading& reading) {
    std::string gpus;
    for (const GpuReading& g : reading.gpus) {
        JsonObject o;
        o.add("device", std::optional<int>(g.device));
        o.add("name", g.name);
        o.add("load", g.load);
        o.add("memory_used", g.memory_used);
        o.add("memory_size", g.memory_size);
        o.add("shared_used", g.shared_used);
        o.add("temperature", g.temperature);
        o.add("power", g.power);
        o.add("power_limit", g.power_limit);
        o.add("pcie_gen", g.pcie_gen);
        o.add("pcie_width", g.pcie_width);
        o.add("pcie_gen_max", g.pcie_gen_max);
        o.add("pcie_width_max", g.pcie_width_max);
        o.add("to_gpu", g.to_gpu);
        o.add("from_gpu", g.from_gpu);
        gpus += (gpus.empty() ? "" : ",") + o.get_text();
    }
    JsonObject line;
    line.add_raw("gpus", "[" + gpus + "]");
    line.add("disk_read", reading.disk_read);
    return line.get_text() + "\n";
}

void read_amdgpu_folder(const std::string& folder, GpuReading& g) {
    const std::filesystem::path dir(folder);
    if (const auto v = read_number(dir / "gpu_busy_percent"))
        g.load = v;
    if (const auto v = to_bytes(read_number(dir / "mem_info_vram_used")))
        g.memory_used = v;
    if (const auto v = to_bytes(read_number(dir / "mem_info_vram_total")))
        g.memory_size = v;
    if (const auto v = to_bytes(read_number(dir / "mem_info_gtt_used")))
        g.shared_used = v;
    std::error_code error;
    for (const auto& hwmon : std::filesystem::directory_iterator(dir / "hwmon", error)) {
        if (const auto v = read_number(hwmon.path() / "temp1_input"))
            g.temperature = *v / 1000;
        auto power = read_number(hwmon.path() / "power1_average");
        if (!power)
            power = read_number(hwmon.path() / "power1_input");
        if (power)
            g.power = *power / 1e6;
        if (const auto v = read_number(hwmon.path() / "power1_cap"))
            g.power_limit = *v / 1e6;
        break;   // (an amdgpu card has one hwmon folder)
    }
    if (const auto v = read_pcie_gen(dir / "current_link_speed"))
        g.pcie_gen = v;
    if (const auto v = read_number(dir / "current_link_width"))
        g.pcie_width = (int) *v;
    if (const auto v = read_pcie_gen(dir / "max_link_speed"))
        g.pcie_gen_max = v;
    if (const auto v = read_number(dir / "max_link_width"))
        g.pcie_width_max = (int) *v;
}

uint64_t sum_disk_reads(const std::string& text) {
    std::vector<std::pair<std::string, uint64_t>> disks;   // (name, sectors read)
    std::istringstream lines(text);
    for (std::string line; std::getline(lines, line);) {
        std::istringstream fields(line);
        unsigned major = 0, minor = 0;
        std::string name;
        unsigned long long reads = 0, merged = 0, sectors = 0;
        if (fields >> major >> minor >> name >> reads >> merged >> sectors)
            disks.emplace_back(name, sectors);
    }
    uint64_t bytes = 0;
    for (const auto& [name, sectors] : disks) {
        const bool is_virtual = name.rfind("loop", 0) == 0 || name.rfind("ram", 0) == 0 ||
                                name.rfind("zram", 0) == 0 || name.rfind("dm-", 0) == 0 || name.rfind("md", 0) == 0;
        const bool is_partition = std::any_of(disks.begin(), disks.end(),
                                              [&](const auto& d) { return is_partition_of(name, d.first); });
        if (!is_virtual && !is_partition)
            bytes += sectors * 512;   // (diskstats counts 512-byte sectors whatever the disk's own)
    }
    return bytes;
}

std::map<std::string, double> sum_engine_loads(const std::vector<std::pair<std::string, double>>& instances) {
    // "pid_1234_luid_0x00000000_0x0000d1f5_phys_0_eng_3_engtype_3D": the adapter, then the engine
    std::map<std::string, double> engines;
    for (const auto& [instance, percent] : instances) {
        const std::string name = get_lower(instance);
        const size_t luid = name.find("luid_"), phys = name.find("_phys_"), type = name.find("_engtype_");
        if (luid == std::string::npos || phys == std::string::npos || phys < luid)
            continue;
        engines[name.substr(luid, (type == std::string::npos ? name.size() : type) - luid)] += percent;
    }
    std::map<std::string, double> adapters;
    for (const auto& [engine, percent] : engines) {
        double& load = adapters[engine.substr(0, engine.find("_phys_"))];
        load = std::min(100.0, std::max(load, percent));
    }
    return adapters;
}

std::string get_luid_instance(const std::array<unsigned char, 8>& luid) {
    // A LUID is {DWORD LowPart; LONG HighPart}, little-endian; the counters name the high part first
    const auto part = [&](int at) {
        return (unsigned) luid[at] | (unsigned) luid[at + 1] << 8 | (unsigned) luid[at + 2] << 16 |
               (unsigned) luid[at + 3] << 24;
    };
    char b[40];
    std::snprintf(b, sizeof b, "luid_0x%08x_0x%08x", part(4), part(0));
    return b;
}

/// The sources HardwareMonitor::read asks, opened once.
struct HardwareMonitor::Sources {
    Nvml nvml;
    std::vector<void*> nvml_devices;   ///< per GPU, NVML's handle; null for a card NVML does not know
    std::optional<std::pair<double, uint64_t>> last_disk;   ///< (seconds, bytes read so far), Linux

#if defined(_WIN32)
    PDH_HQUERY query = nullptr;
    PDH_HCOUNTER engine_load = nullptr, dedicated = nullptr, shared = nullptr, disk = nullptr;

    Sources() {
        if (PdhOpenQueryW(nullptr, 0, &query) != ERROR_SUCCESS) {
            query = nullptr;
            return;
        }
        PdhAddEnglishCounterW(query, L"\\GPU Engine(*)\\Utilization Percentage", 0, &engine_load);
        PdhAddEnglishCounterW(query, L"\\GPU Adapter Memory(*)\\Dedicated Usage", 0, &dedicated);
        PdhAddEnglishCounterW(query, L"\\GPU Adapter Memory(*)\\Shared Usage", 0, &shared);
        PdhAddEnglishCounterW(query, L"\\PhysicalDisk(_Total)\\Disk Read Bytes/sec", 0, &disk);
    }
    ~Sources() {
        if (query)
            PdhCloseQuery(query);
    }

    /// Gets the instances of a counter with a wildcard and their values; empty when it has none now.
    static std::vector<std::pair<std::string, double>> read_instances(PDH_HCOUNTER counter) {
        std::vector<std::pair<std::string, double>> out;
        DWORD bytes = 0, count = 0;
        if (counter == nullptr ||
            PdhGetFormattedCounterArrayA(counter, PDH_FMT_DOUBLE, &bytes, &count, nullptr) != (PDH_STATUS) PDH_MORE_DATA)
            return out;
        std::vector<unsigned char> buffer(bytes);
        auto* items = (PDH_FMT_COUNTERVALUE_ITEM_A*) buffer.data();
        if (PdhGetFormattedCounterArrayA(counter, PDH_FMT_DOUBLE, &bytes, &count, items) != ERROR_SUCCESS)
            return out;
        for (DWORD i = 0; i < count; ++i)
            if (items[i].FmtValue.CStatus == PDH_CSTATUS_VALID_DATA || items[i].FmtValue.CStatus == PDH_CSTATUS_NEW_DATA)
                out.emplace_back(items[i].szName, items[i].FmtValue.doubleValue);
        return out;
    }

    /// Adds up a memory counter's instances ("luid_..._phys_0") by adapter.
    static std::map<std::string, double> sum_by_adapter(PDH_HCOUNTER counter) {
        std::map<std::string, double> out;
        for (const auto& [instance, bytes] : read_instances(counter)) {
            const std::string name = get_lower(instance);
            out[name.substr(0, name.find("_phys_"))] += bytes;
        }
        return out;
    }
#endif
};

HardwareMonitor::HardwareMonitor(std::vector<GpuIdentity> gpus) : gpus_(std::move(gpus)), sources_(new Sources) {
    for (const GpuIdentity& g : gpus_)
        sources_->nvml_devices.push_back(g.pci_bus_id.empty() ? nullptr
                                                               : sources_->nvml.find_device(g.pci_bus_id.c_str()));
}

HardwareMonitor::~HardwareMonitor() = default;

HardwareReading HardwareMonitor::read() {
    Sources& s = *sources_;
    HardwareReading reading;
#if defined(_WIN32)
    std::map<std::string, double> loads, dedicated, shared;
    if (s.query && PdhCollectQueryData(s.query) == ERROR_SUCCESS) {
        loads = sum_engine_loads(Sources::read_instances(s.engine_load));
        dedicated = Sources::sum_by_adapter(s.dedicated);
        shared = Sources::sum_by_adapter(s.shared);
        PDH_FMT_COUNTERVALUE disk{};
        if (s.disk && PdhGetFormattedCounterValue(s.disk, PDH_FMT_DOUBLE, nullptr, &disk) == ERROR_SUCCESS &&
            (disk.CStatus == PDH_CSTATUS_VALID_DATA || disk.CStatus == PDH_CSTATUS_NEW_DATA))
            reading.disk_read = disk.doubleValue;
    }
    /// Gets an adapter's value from one of the maps above.
    const auto find = [](const std::map<std::string, double>& values, const std::string& adapter) {
        const auto it = values.find(adapter);
        return it == values.end() ? std::nullopt : std::optional<double>(it->second);
    };
#else
    if (const std::optional<std::string> text = read_file("/proc/diskstats")) {
        const std::pair<double, uint64_t> now(get_seconds(), sum_disk_reads(*text));
        if (s.last_disk && now.first > s.last_disk->first && now.second >= s.last_disk->second)
            reading.disk_read = (double) (now.second - s.last_disk->second) / (now.first - s.last_disk->first);
        s.last_disk = now;
    }
#endif
    for (size_t i = 0; i < gpus_.size(); ++i) {
        const GpuIdentity& id = gpus_[i];
        GpuReading& g = reading.gpus.emplace_back();
        g.device = id.device;
        g.name = id.name;
        if (id.memory_size)
            g.memory_size = id.memory_size;
#if defined(_WIN32)
        if (id.luid) {
            const std::string adapter = get_luid_instance(*id.luid);
            g.load = find(loads, adapter);
            g.memory_used = to_bytes(find(dedicated, adapter));
            g.shared_used = to_bytes(find(shared, adapter));
        }
#else
        if (!id.pci_bus_id.empty())
            read_amdgpu_folder("/sys/bus/pci/devices/" + get_lower(id.pci_bus_id), g);
#endif
        if (void* dev = s.nvml_devices[i])
            read_nvml_card(dev, g);
    }
    return reading;
}

void HardwareMonitor::read_nvml_card(void* dev, GpuReading& g) const {
    const Nvml& nvml = sources_->nvml;
    /// Calls NVML's `name` for a whole number, which `set` receives when the call succeeds.
    const auto ask = [&](const char* name, auto set) {
        unsigned v = 0;
        if (const auto call = nvml.find<int (*)(void*, unsigned*)>(name); call && call(dev, &v) == 0)
            set(v);
    };
    struct Utilization { unsigned gpu, memory; } use{};
    if (const auto call = nvml.find<int (*)(void*, Utilization*)>("nvmlDeviceGetUtilizationRates");
        call && call(dev, &use) == 0)
        g.load = use.gpu;
    struct Memory { unsigned long long total, free, used; } memory{};
    if (const auto call = nvml.find<int (*)(void*, Memory*)>("nvmlDeviceGetMemoryInfo"); call && call(dev, &memory) == 0) {
        g.memory_used = memory.used;
        g.memory_size = memory.total;
    }
    unsigned temperature = 0;   // (sensor 0: NVML_TEMPERATURE_GPU)
    if (const auto call = nvml.find<int (*)(void*, int, unsigned*)>("nvmlDeviceGetTemperature");
        call && call(dev, 0, &temperature) == 0)
        g.temperature = temperature;
    ask("nvmlDeviceGetPowerUsage", [&](unsigned mw) { g.power = mw / 1000.0; });
    ask("nvmlDeviceGetEnforcedPowerLimit", [&](unsigned mw) { g.power_limit = mw / 1000.0; });
    ask("nvmlDeviceGetCurrPcieLinkGeneration", [&](unsigned v) { g.pcie_gen = (int) v; });
    ask("nvmlDeviceGetCurrPcieLinkWidth", [&](unsigned v) { g.pcie_width = (int) v; });
    ask("nvmlDeviceGetMaxPcieLinkGeneration", [&](unsigned v) { g.pcie_gen_max = (int) v; });
    ask("nvmlDeviceGetMaxPcieLinkWidth", [&](unsigned v) { g.pcie_width_max = (int) v; });
    // NVML_PCIE_UTIL_TX_BYTES (0) is what the card sends, RX_BYTES (1) what it receives, in KiB per second
    const auto throughput = nvml.find<int (*)(void*, int, unsigned*)>("nvmlDeviceGetPcieThroughput");
    for (const auto& [counter, field] : {std::pair(0, &GpuReading::from_gpu), std::pair(1, &GpuReading::to_gpu)}) {
        unsigned kib = 0;
        if (throughput && throughput(dev, counter, &kib) == 0)
            g.*field = kib * 1024.0;
    }
}

}  // namespace strata::platform
