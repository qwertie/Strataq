// The prompt path's CPU share rule (cpu_share_rule.hpp): no GPU, no model.
#include <cmath>
#include <cstdio>

#include "strata/common/experts/cpu_share_rule.hpp"

using namespace strata::core::cpu_share;

static int failed = 0;
#define CHECK(x) \
    do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

static bool near(double a, double b) { return std::fabs(a - b) < 1e-6 * (1 + std::fabs(b)); }

int main() {
    // exact samples of y = 0.04 x1 + 0.024 x2 give the two prices back
    FadingFit f;
    CHECK(!f.is_known());
    for (int i = 1; i <= 40; ++i)
        f.add(100 + 7 * (i % 5), 300 + 50 * (i % 3), 0.04 * (100 + 7 * (i % 5)) + 0.024 * (300 + 50 * (i % 3)));
    double p, q;
    f.get(p, q);
    CHECK(f.is_known() && near(p, 0.04) && near(q, 0.024));
    // samples whose x1 and x2 move together: one variable explains y, none comes out negative
    FadingFit g;
    for (int i = 1; i <= 10; ++i)
        g.add(i, 3 * i, 0.1 * i);
    g.get(p, q);
    CHECK(p >= 0 && q >= 0 && (near(p, 0.1) || near(q, 0.1 / 3)));

    // the fewest-token experts until the CPU's time passes the GPU's for the rest
    const int32_t tokens[] = {1, 1, 2, 4, 8, 20, 40};
    Prices pr;
    pr.cpu_row = 1;
    pr.gpu_expert = 2;
    // 10 lacked experts: 4 cost the CPU 8 and leave the GPU 6 x 2; a fifth would cost 16 against 5 x 2
    CHECK(count_cpu_experts(tokens, 7, 10, pr).experts == 4);
    pr.margin = 0.5;   // a CPU that missed by half: 3 (4 against 7 x 2 x 0.5)
    CHECK(count_cpu_experts(tokens, 7, 10, pr).experts == 3);
    pr.margin = 0;
    pr.cpu_fixed = 100;   // a start dearer than all the GPU's copies: nothing
    CHECK(count_cpu_experts(tokens, 7, 10, pr).experts == 0);
    pr = Prices{};
    pr.gpu_fixed = 1000;   // a GPU busy with what it holds: the CPU takes every candidate
    pr.cpu_row = 1;
    CHECK(count_cpu_experts(tokens, 7, 7, pr).experts == 7);

    // the book: a 2.8 GB/s link, 2 MB blobs (0.714 ms each), 10 KB rows; readings that fit 0.04 ms an expert and
    // 0.024 ms a row on the CPU, a 3 ms start, and 20 ms of GPU work beside its copies
    PriceBook book;
    CHECK(!book.is_known());
    book.set_link(2.8, 10240);
    for (int i = 0; i < 30; ++i) {
        const int64_t e = 100 + 10 * (i % 4), r = 400 + 100 * (i % 3), copied = 200 - e;
        book.add(1024, e, r, 3, 3 + 0.04 * (double) e + 0.024 * (double) r, copied, 2e6,
                 20 + (double) copied * 2e6 / 2.8e6, Pick{});
    }
    const Prices b = book.get(1024, 2e6);
    CHECK(book.is_known());
    CHECK(near(b.cpu_expert, 0.04) && near(b.cpu_row, 0.024 + 10240 / 2.8e6) && near(b.gpu_expert, 2e6 / 2.8e6));
    CHECK(std::fabs(b.cpu_fixed - 3) < 1e-3 && std::fabs(b.gpu_fixed - 20) < 1e-3 && b.margin == 0);
    // a CPU that ends 6 ms later against the GPU's 60 than the pick said: a margin of 0.1
    const Pick said{100, 25 + 500 * 10240 / 2.8e6 - 6, 60};
    book.add(1024, 100, 500, 3, 25, 100, 2e6, 60, said);
    CHECK(near(book.get(1024, 2e6).margin, 0.1));
    // a book without the link prices a GPU expert at its measured time per copy
    PriceBook blind;
    blind.add(1024, 10, 30, 1, 5, 100, 2e6, 80, Pick{});
    CHECK(near(blind.get(1024, 2e6).gpu_expert, 0.8) && blind.get(1024, 2e6).gpu_fixed == 0);

    if (failed == 0) std::printf("cpu_share_rule_test: all passed\n");
    return failed == 0 ? 0 : 1;
}
