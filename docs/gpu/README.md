# Per-architecture GPU observations

Hardware-specific performance measurements, driver quirks, bandwidth ceilings, and tried-and-dropped ideas, kept in one
file per GPU architecture (e.g. `gfx1151.md`, `sm_86.md`). Part of [ENGINE_NOTES.md](../ENGINE_NOTES.md).

## Standard context

Each file starts with a hardware and transfer profile matching the fields `app/scripts/benchmark.ts`
([benchmarks.ts](../../app/src/base/benchmarks.ts)) captures automatically (`Hardware`, `TransferSpeeds`), plus driver
and toolchain versions:

- **Architecture / Backend:** target ISA and backend (`gfx1151` HIP, `sm_86` CUDA, etc.)
- **Machine:** OS, CPU architecture, CPU model, total OS RAM, SSD
- **GPUs:** GPU name, VRAM GiB (plus shared GiB on APUs), bus / PCIe link
- **Driver & Toolchain:** GPU driver, CUDA or ROCm/HIP SDK, compiler
- **Measured transfer speeds (`--measure-memory 1` or engine probe):** SSD read, host↔GPU link (H2D / D2H + RTT),
  CPU RAM read, GPU VRAM read (and rated peak)

## Recording an observation

Every dated entry should state:

1. **Date & commit** (exact 8+ hex SHA, plus whether it was paired against a baseline commit).
2. **Model, quant, and settings** (`model`, `quant`, `modelSpec`, GPU/RAM pool sizes, MTP/drafter on or off, sampling).
3. **Measured numbers** (wall ms/tok, tok/s, relevant profile counters — never invented or carried across architectures).
4. **What worked** and **what was tried and dropped** (with why, so later work does not repeat dead ends).

## Architecture files

- [gfx1151.md](gfx1151.md) — AMD Radeon 8060S (Strix Halo, RDNA 3.5, Windows 11 HIP)
- [sm_86.md](sm_86.md) — NVIDIA RTX 3080 20 GB + RTX 3060 12 GB (Ampere, NixOS Linux CUDA)
