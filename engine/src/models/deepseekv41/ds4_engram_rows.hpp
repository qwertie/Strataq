// Strata. src/models/deepseekv41/ds4_engram_rows.hpp - the Engram tables' row formats: which types of a pack's
// engram.embed.weight the reader takes, and the bytes a row takes in the file and in the engine's buffers.  No GPU.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::ds4 {

/// An Engram layer's row format (Model::Impl::eg_fmt, engram_dequant's fmt), as the pack stores its rows
enum EngramFormat : int {
    kEgMxfp8 = 0,       // MXFP8: [E8M0 scale, 32 FP8 E4M3 codes] blocks, 33 bytes a 32 values
    kEgQ6K = 1,         // ggml Q6_K: 210 bytes a 256 values
    kEgIq4Nl = 2,       // ggml IQ4_NL: 18 bytes a 32 values (an fp16 d and 16 nibble bytes)
    kEgFp8Scales = 3,   // an old pack: FP8 E4M3 codes in one tensor, their E8M0 scales (one a 32) in another
    kEgQ5K = 4,         // ggml Q5_K: 176 bytes a 256 values
    kEgQ8_0 = 5,        // ggml Q8_0: 34 bytes a 32 values (an fp16 d and 32 int8)
};

/// The format of an engram.embed.weight of type `dtype` (has_scales: the pack has its engram.embed.scale), or -1: a
/// type the reader does not take
inline int find_engram_format(const std::string& dtype, bool has_scales) {
    if (dtype == "MXFP8") return kEgMxfp8;
    if (dtype == "Q6_K") return kEgQ6K;
    if (dtype == "IQ4_NL") return kEgIq4Nl;
    if (dtype == "Q5_K") return kEgQ5K;
    if (dtype == "Q8_0") return kEgQ8_0;
    return has_scales ? kEgFp8Scales : -1;
}

/// The values one block of the format holds: a row must be whole blocks
inline int engram_block_values(int fmt) { return fmt == kEgQ6K || fmt == kEgQ5K ? 256 : 32; }

/// The bytes a row of hd values takes in the table's file (kEgFp8Scales: its codes; its scales are in another tensor)
inline uint32_t engram_file_row_bytes(int fmt, int hd) {
    switch (fmt) {
    case kEgMxfp8: return (uint32_t) (hd / 32 * 33);
    case kEgQ6K: return (uint32_t) (hd / 256 * 210);
    case kEgIq4Nl: return (uint32_t) (hd / 32 * 18);
    case kEgQ5K: return (uint32_t) (hd / 256 * 176);
    case kEgQ8_0: return (uint32_t) (hd / 32 * 34);
    default: return (uint32_t) hd;
    }
}

/// The bytes the engine keeps for a row's codes.  h_eg, the row cache and the devices' copies keep each row as these
/// bytes, then hd / 32 scale bytes (the FP8 formats' scales; unused by the formats whose scales are in their blocks).
/// The FP8 formats' codes are hd bytes; the others keep the file's row, in hd bytes unless it is longer (Q8_0's 34
/// bytes a 32 values).  Layers of different formats share the largest.
inline int get_engram_code_bytes(const std::vector<uint8_t>& fmts, int hd) {
    int n = hd;
    for (uint8_t f : fmts)
        if (f != kEgMxfp8 && f != kEgFp8Scales)
            n = std::max(n, (int) engram_file_row_bytes(f, hd));
    return n;
}

}  // namespace strata::ds4
