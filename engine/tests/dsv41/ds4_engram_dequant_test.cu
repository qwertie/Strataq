// The Engram rows' decode (ds4_kernels.cu engram_dequant, engram_dequant_tok) against ggml's own: rows that ggml's
// quantizer made from random values, laid out as the engine keeps them (each row's codes `row` bytes apart, then the
// scale bytes), must decode to dequantize_row_*'s values bit for bit, in every format the pack may store and at
// DeepSeek V4.1's Engram shape (24 hash columns of 256 values a token).  The FP8 formats, which ggml lacks, against
// their E4M3 x E8M0 arithmetic.  Each format also at the widest row stride (a model whose layers mix formats).  Needs a
// GPU, no model.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "../../src/models/deepseekv41/ds4_engram_rows.hpp"
#include "../../src/models/deepseekv41/ds4_kernels.cuh"

#include "ggml.h"   // ggml_quantize_chunk, and ggml_get_type_traits(type)->to_float: ggml's decode of the same blocks

using namespace strata::ds4;

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));      \
            std::exit(2);                                                                        \
        }                                                                                        \
    } while (0)

static int fails = 0;
static std::mt19937 rng(1214);

constexpr int kHd = 256, kCols = 24, kTokens = 3;   // DeepSeek V4.1: hd 256, (4 - 1) n-grams x 8 heads
constexpr int kRows = kCols * kTokens;

struct EngramRows {
    std::vector<uint8_t> file;    // kRows rows as the table's file holds them
    std::vector<uint8_t> scales;  // kRows x hd / 32 scale bytes (the FP8 formats'; noise for the others)
    std::vector<float> want;      // kRows x hd values
};

static EngramRows make_rows(int fmt);
static void check_layouts(int fmt, int row, const EngramRows& r, const char* name);
static std::vector<float> decode_rows(int fmt, int row, const EngramRows& r);
static std::vector<float> decode_tokens(int fmt, int row, const EngramRows& r);
static void check(bool ok, const std::string& what);

int main() {
    const struct {
        int fmt;
        const char* name;
    } formats[] = {{kEgMxfp8, "MXFP8"}, {kEgFp8Scales, "FP8 + scales"}, {kEgQ6K, "Q6_K"},
                   {kEgIq4Nl, "IQ4_NL"}, {kEgQ5K, "Q5_K"},          {kEgQ8_0, "Q8_0"}};
    std::vector<uint8_t> all;
    for (const auto& f : formats)
        all.push_back((uint8_t) f.fmt);
    const int widest = get_engram_code_bytes(all, kHd);
    for (const auto& f : formats) {
        const EngramRows r = make_rows(f.fmt);
        const int own = get_engram_code_bytes({(uint8_t) f.fmt}, kHd);
        check_layouts(f.fmt, own, r, f.name);
        if (widest != own)
            check_layouts(f.fmt, widest, r, f.name);
    }
    std::printf("%s\n", fails ? "ds4_engram_dequant_test: FAILED" : "ds4_engram_dequant_test: all ok");
    return fails ? 1 : 0;
}

static void check_layouts(int fmt, int row, const EngramRows& r, const char* name) {
    const std::string at = std::string(name) + " rows " + std::to_string(row) + " bytes apart";
    const auto same = [&](const std::vector<float>& got) {
        return std::memcmp(got.data(), r.want.data(), got.size() * sizeof(float)) == 0;
    };
    check(same(decode_rows(fmt, row, r)), "engram_dequant: " + at);
    check(same(decode_tokens(fmt, row, r)), "engram_dequant_tok: " + at);
}

// Random values: a ggml type's quantized and decoded by ggml, the FP8 formats' random codes and scales decoded here
static EngramRows make_rows(int fmt) {
    EngramRows r;
    const uint32_t file_row = engram_file_row_bytes(fmt, kHd);
    r.file.resize((size_t) kRows * file_row);
    r.scales.resize((size_t) kRows * (kHd / 32));
    r.want.resize((size_t) kRows * kHd);
    for (auto& b : r.scales)
        b = (uint8_t) (rng() & 0xff);
    const int ggml = fmt == kEgQ6K ? GGML_TYPE_Q6_K : fmt == kEgIq4Nl ? GGML_TYPE_IQ4_NL
                   : fmt == kEgQ5K ? GGML_TYPE_Q5_K : fmt == kEgQ8_0 ? GGML_TYPE_Q8_0 : -1;
    if (ggml >= 0) {
        std::normal_distribution<float> nd(0.0f, 0.02f);   // (the size of the real tables' values)
        std::vector<float> x(r.want.size());
        for (auto& v : x)
            v = nd(rng);
        const size_t n = ggml_quantize_chunk((ggml_type) ggml, x.data(), r.file.data(), 0, kRows, kHd, nullptr);
        check(n == r.file.size(), "ggml's rows are engram_file_row_bytes long");
        ggml_get_type_traits((ggml_type) ggml)->to_float(r.file.data(), r.want.data(), (int64_t) r.want.size());
        return r;
    }
    // E4M3 codes (no NaN: 0x7f / 0xff) times E8M0 scales 2^(s - 127) (no 0 or 0xff, which the kernel reads apart)
    for (size_t i = 0; i < (size_t) kRows * (kHd / 32); ++i)
        r.scales[i] = (uint8_t) (110 + rng() % 30);
    std::vector<uint8_t> codes((size_t) kRows * kHd);
    for (auto& q : codes)
        do q = (uint8_t) (rng() & 0xff);
        while ((q & 0x7f) == 0x7f);
    for (size_t i = 0; i < codes.size(); ++i) {
        const uint8_t q = codes[i];
        const int e = (q >> 3) & 15, m = q & 7;
        const float v = e == 0 ? std::ldexp((float) m, -9) : std::ldexp(1.0f + (float) m / 8.0f, e - 7);
        const float s = std::ldexp(1.0f, (int) r.scales[(i / kHd) * (kHd / 32) + (i % kHd) / 32] - 127);
        r.want[i] = ((q & 0x80) ? -v : v) * s;
    }
    if (fmt == kEgFp8Scales) {
        r.file = codes;
        return r;
    }
    for (size_t b = 0; b < (size_t) kRows * (kHd / 32); ++b) {   // MXFP8's file: [scale, 32 codes] blocks
        r.file[b * 33] = r.scales[b];
        std::memcpy(&r.file[b * 33 + 1], &codes[b * 32], 32);
    }
    return r;
}

// Row i's codes as the reader leaves them in the engine's buffers: the file's row, but MXFP8's without its scales
static void put_codes(int fmt, const EngramRows& r, size_t i, uint8_t* dst) {
    const uint32_t n = engram_file_row_bytes(fmt, kHd);
    const uint8_t* src = &r.file[i * n];
    if (fmt != kEgMxfp8) {
        std::memcpy(dst, src, n);
        return;
    }
    for (int k = 0; k < kHd / 32; ++k)
        std::memcpy(dst + (size_t) k * 32, src + (size_t) k * 33 + 1, 32);
}

template <typename F>
static std::vector<float> run_on_device(const std::vector<uint8_t>& bytes, F&& launch) {
    uint8_t* d_bytes = nullptr;
    float* d_out = nullptr;
    CK(cudaMalloc(&d_bytes, bytes.size()));
    CK(cudaMalloc(&d_out, (size_t) kRows * kHd * sizeof(float)));
    CK(cudaMemcpy(d_bytes, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_out, 0xff, (size_t) kRows * kHd * sizeof(float)));
    launch(d_bytes, d_out);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<float> got((size_t) kRows * kHd);
    CK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaFree(d_bytes));
    CK(cudaFree(d_out));
    return got;
}

// The verify path's layout: all rows (row bytes each, the bytes a format leaves unused 0xab), then all scales
static std::vector<float> decode_rows(int fmt, int row, const EngramRows& r) {
    std::vector<uint8_t> bytes((size_t) kRows * (row + kHd / 32), 0xab);
    for (size_t i = 0; i < (size_t) kRows; ++i)
        put_codes(fmt, r, i, &bytes[i * row]);
    std::memcpy(&bytes[(size_t) kRows * row], r.scales.data(), r.scales.size());
    return run_on_device(bytes, [&](const uint8_t* d, float* out) {
        engram_dequant(d, d + (size_t) kRows * row, kRows, kHd, row, out, 0, fmt);
    });
}

// The host's per-token layout (h_eg, a chunk's rows): token t's cols rows, then their scales, per bytes a token
static std::vector<float> decode_tokens(int fmt, int row, const EngramRows& r) {
    const size_t per = (size_t) kCols * (row + kHd / 32);
    std::vector<uint8_t> bytes((size_t) kTokens * per, 0xab);
    for (int t = 0; t < kTokens; ++t)
        for (int c = 0; c < kCols; ++c) {
            const size_t i = (size_t) t * kCols + c;
            put_codes(fmt, r, i, &bytes[t * per + (size_t) c * row]);
            std::memcpy(&bytes[t * per + (size_t) kCols * row + (size_t) c * (kHd / 32)], &r.scales[i * (kHd / 32)],
                        kHd / 32);
        }
    return run_on_device(bytes, [&](const uint8_t* d, float* out) {
        engram_dequant_tok(d, per, kCols, kTokens, kHd, row, out, 0, fmt);
    });
}

static void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++fails;
}
