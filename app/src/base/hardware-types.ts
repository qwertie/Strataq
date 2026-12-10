/** One GPU's readings, as `strataq-util --hardware-monitor` prints them
 *  (engine/include/strata/base/platform/hardware_monitor.hpp). A value the system cannot read is absent. */
export interface GpuReading {
    /** The GPU runtime's device number, as in the memory report's `gpu<N>`. */
    device: number;
    name?: string;
    /** Percent busy. */
    load?: number;
    /** Bytes of its own memory in use, by all programs, and its size. */
    memory_used?: number;
    memory_size?: number;
    /** Bytes of system RAM it holds (Windows' shared GPU memory, Linux's GTT). */
    shared_used?: number;
    /** Degrees Celsius. */
    temperature?: number;
    /** Watts drawn now, and the most the card may draw. */
    power?: number;
    power_limit?: number;
    pcie_gen?: number;
    pcie_width?: number;
    pcie_gen_max?: number;
    pcie_width_max?: number;
    /** PCIe traffic to and from the card, bytes per second. */
    to_gpu?: number;
    from_gpu?: number;
}

/** One second's reading of the machine: strataq-util's, with the processors' and the RAM's that the server adds. */
export interface HardwareReading {
    /** When it was read, in seconds since 1970. */
    seconds: number;
    gpus: GpuReading[];
    /** Bytes per second read from the disks, all together. */
    disk_read?: number;
    /** Percent of all processor time in use. */
    cpu?: number;
    ram_used?: number;
    ram_size?: number;
}

/** GET /api/hardware's answer: the last minute of readings, oldest first, and why there are no GPU readings, if
 *  there are none. */
export interface HardwareHistory {
    readings: HardwareReading[];
    note?: string;
}
