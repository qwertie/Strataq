// include/strata/base/platform/memory.hpp - plan v0.3 P0.1/P1: keep a large host region resident.
//
// `cudaHostRegister` refuses the 31.6 GiB expert arena on Windows, and an unlocked arena is trimmed under memory
// pressure (the CPU pool then swung 2x between runs). With the n-gram table out of RAM there is headroom to lock
// it instead: raise the process's minimum working set by the region's size, then VirtualLock it (Windows needs
// only SeIncreaseWorkingSetPrivilege, which ordinary accounts hold). Linux: mlock.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace strata::platform {

struct LockResult {
    bool ok = false;
    uint64_t locked_bytes = 0;   ///< may be less than requested; the rest stays pageable
    std::string note;            ///< what was done or why it failed, for the startup print
};

/// Lock [p, p + bytes) into physical memory. Partial success is reported, not hidden.
LockResult lock_resident(void* p, uint64_t bytes);

/// Undo lock_resident for the same region (best effort).
void unlock_resident(void* p, uint64_t bytes);

/// A GPU's own memory: its memory segments, not its apertures onto system RAM (on a GPU whose memory is the system
/// RAM, the share the BIOS gives it), as gpu_local_memory reads it.
struct GpuLocalMemory {
    uint64_t size = 0;
    uint64_t all = 0;              ///< committed in it by every process
    uint64_t mine = 0;             ///< committed in it by this process
    /// What this process holds in the GPU's apertures instead: system RAM, page-locked host memory the GPU maps too
    uint64_t mine_elsewhere = 0;
};
/// Windows: reads the own memory (`m`) of the GPU whose LUID is at `luid` from D3DKMTQueryStatistics.  False (and
/// `why` says so) when the query is not possible - always elsewhere than Windows.
bool gpu_local_memory(const void* luid, GpuLocalMemory& m, std::string& why);
/// Windows: reads into `bytes` the memory size the display driver states for the GPU whose LUID is at `luid` (the
/// HardwareInformation.qwMemorySize value of its registry key): on a GPU whose memory is the system RAM, the share
/// the BIOS gives it, a little more than GpuLocalMemory::size, which leaves out what the driver keeps.  False (and
/// `why` says so) when the driver states none - always elsewhere than Windows.
bool read_driver_memory_size(const void* luid, uint64_t& bytes, std::string& why);

/// The machine's physical RAM in bytes (0 when unknown).
uint64_t total_physical_memory();

/// Whether `advise_willneed` asks the OS for anything: not on Windows, nor with STRATA_READ_AHEAD=0.
bool read_ahead_enabled();
/// Asks the OS to start reading [p, p + bytes) of a file mapping, without waiting.  Linux reads at most one
/// readahead window per request, so the range is asked for in 128 KiB steps.
void advise_willneed(const void* p, uint64_t bytes);
/// The same for [offset, offset + bytes) of an open file.
void advise_willneed(int fd, uint64_t offset, uint64_t bytes);

/// What the OS says this process read from storage: `read_bytes` (/proc/self/io: bytes fetched from the block layer on
/// its behalf, page faults on a mapping included, page-cache hits not) and `major_faults` (/proc/self/stat).  Linux
/// only; `valid` is false elsewhere.  Take one at the start of a request and one at its end.
struct ProcIo {
    bool valid = false;
    uint64_t read_bytes = 0, major_faults = 0;
};
ProcIo proc_io_sample();

}  // namespace strata::platform
