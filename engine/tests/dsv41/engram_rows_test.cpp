// Strata. The Engram tables' row formats (src/models/deepseekv41/ds4_engram_rows.hpp): the types the reader takes, the
// bytes a row takes in the file (ggml's own row sizes) and the bytes the engine keeps for it.  No GPU, no model.
#include "ds4_engram_rows.hpp"

#include "ggml.h"   // ggml_row_size

#include <cstdio>

using namespace strata::ds4;

static int fails = 0;
#define CHECK(c)                                                     \
    do {                                                             \
        if (!(c)) {                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++fails;                                                 \
        }                                                            \
    } while (0)

int main() {
    // the types the reader takes; a type it does not is -1, unless the pack has the old scale tensor
    CHECK(find_engram_format("MXFP8", false) == kEgMxfp8);
    CHECK(find_engram_format("MXFP8", true) == kEgMxfp8);
    CHECK(find_engram_format("Q6_K", false) == kEgQ6K);
    CHECK(find_engram_format("IQ4_NL", false) == kEgIq4Nl);
    CHECK(find_engram_format("Q5_K", false) == kEgQ5K);
    CHECK(find_engram_format("Q8_0", false) == kEgQ8_0);
    CHECK(find_engram_format("U8", true) == kEgFp8Scales);
    CHECK(find_engram_format("Q4_K", false) == -1);
    CHECK(find_engram_format("", false) == -1);

    for (int hd : {256, 512}) {   // (DeepSeek V4.1's Engram rows are 256 values)
        // a ggml type's row as long as ggml says
        const struct {
            int fmt;
            ggml_type type;
        } ggml_formats[] = {{kEgQ6K, GGML_TYPE_Q6_K}, {kEgIq4Nl, GGML_TYPE_IQ4_NL}, {kEgQ5K, GGML_TYPE_Q5_K},
                            {kEgQ8_0, GGML_TYPE_Q8_0}};
        for (const auto& f : ggml_formats) {
            CHECK(engram_file_row_bytes(f.fmt, hd) == ggml_row_size(f.type, hd));
            CHECK(hd % engram_block_values(f.fmt) == 0);
            CHECK(hd % ggml_blck_size(f.type) == 0);
            CHECK(engram_block_values(f.fmt) == ggml_blck_size(f.type));
        }
        // the FP8 formats' codes are hd bytes, and MXFP8's file row is them with their hd / 32 scales
        CHECK(engram_file_row_bytes(kEgMxfp8, hd) == (uint32_t) (hd + hd / 32));
        CHECK(engram_file_row_bytes(kEgFp8Scales, hd) == (uint32_t) hd);
        CHECK(get_engram_code_bytes({kEgMxfp8}, hd) == hd);
        CHECK(get_engram_code_bytes({kEgFp8Scales}, hd) == hd);
        // the existing formats keep hd bytes of codes; Q8_0's row is longer and is kept whole
        CHECK(get_engram_code_bytes({kEgQ6K}, hd) == hd);
        CHECK(get_engram_code_bytes({kEgIq4Nl}, hd) == hd);
        CHECK(get_engram_code_bytes({kEgQ5K}, hd) == hd);
        CHECK(get_engram_code_bytes({kEgQ8_0}, hd) == hd / 32 * 34);
        // every format's row fits in what is kept, and layers of different formats share the largest
        for (const auto& f : ggml_formats)
            CHECK((int) engram_file_row_bytes(f.fmt, hd) <= get_engram_code_bytes({(uint8_t) f.fmt}, hd));
        CHECK(get_engram_code_bytes({kEgIq4Nl, kEgQ8_0}, hd) == hd / 32 * 34);
        CHECK(get_engram_code_bytes({kEgQ8_0, kEgMxfp8}, hd) == hd / 32 * 34);
        CHECK(get_engram_code_bytes({kEgQ5K, kEgQ6K}, hd) == hd);
    }
    std::printf("%s\n", fails ? "ds4_engram_rows_test: FAILED" : "ds4_engram_rows_test: all ok");
    return fails ? 1 : 0;
}
