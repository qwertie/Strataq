// The cell selection's host side (kernels/qsa.hpp, kernels/qsa_cells.hpp): with an indexer a query reads its
// selection's `ids`, without one (dense attention) all its cells and no buffer is sized for a selection.  CPU only.
#include "strata/models/qwen38/kernels/qsa.hpp"
#include "strata/models/qwen38/kernels/qsa_cells.hpp"

#include <cstdio>
#include <cstdlib>

namespace k = strata::kernels;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (ok)
        return;
    std::fprintf(stderr, "FAIL: %s\n", label);
    std::exit(1);
}
int get_all_cells(const int32_t* ids) {
    return k::with_kernel_shape_and_cells(ids, []<class Shape, bool ALL_CELLS>() { return ALL_CELLS ? 1 : 0; });
}
}  // namespace

int main() {
    k::QsaShapes idx = k::qsa_real_shapes();   // Flash-Next's: indexer 4 x 128, block 4, top-k 2048
    k::QsaShapes dense = idx;
    dense.idx_n_head = 0;
    check(k::qsa_has_indexer(idx) && !k::qsa_has_indexer(dense), "the indexer follows its head count");
    check(k::qsa_selection_width(100, idx) == 100 && k::qsa_selection_width(100000, idx) == 2051,
          "with an indexer the width is capped at top-k + block - 1");
    check(k::qsa_selection_width(100000, dense) == 100000, "dense attention reads every cell");
    check(k::qsa_attention_capacity(idx, 262144) == 2051, "with an indexer the capacity is the largest width");
    check(k::qsa_attention_capacity(dense, 262144) == 262144, "dense attention's capacity is the context");
    check(k::qsa_indexer_key_floats(idx) == 128 && k::qsa_indexer_tail_floats(idx) == 3 * 128,
          "the indexer's key and tail");
    check(k::qsa_indexer_key_floats(dense) == 0 && k::qsa_indexer_tail_floats(dense) == 0,
          "no indexer buffers for dense attention");
    int32_t ids[6] = {};
    check(k::get_selection_row(ids, 2, 3) == ids + 6, "a selection's row");
    check(k::get_selection_row(nullptr, 2, 3) == nullptr, "no selection: no row");
    check(get_all_cells(ids) == 0 && get_all_cells(nullptr) == 1, "the kernels read all cells only without ids");
    std::printf("qsa_cells_test: %d checks passed\n", checks);
    return 0;
}
