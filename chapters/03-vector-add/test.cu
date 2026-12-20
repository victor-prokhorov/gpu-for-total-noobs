#include "minitest.h"
#include "kernels.cuh"

// [snippet:tests]
TEST(adds_small_arrays) {
    auto c = addOnGpu({1, 2, 3}, {10, 20, 30});
    EXPECT_EQ(c[0], 11.0f);
    EXPECT_EQ(c[1], 22.0f);
    EXPECT_EQ(c[2], 33.0f);
}

TEST(size_not_multiple_of_block_size) {
    // 1000 is not a multiple of 256: the `if (i < n)` guard matters here
    std::vector<float> a(1000, 1.0f), b(1000, 2.0f);
    auto c = addOnGpu(a, b);
    EXPECT_EQ(c.size(), (size_t)1000);
    for (float x : c) EXPECT_EQ(x, 3.0f);
}

TEST(one_million_elements) {
    int n = 1 << 20;
    std::vector<float> a(n), b(n);
    for (int i = 0; i < n; i++) { a[i] = (float)i; b[i] = 2.0f * i; }
    auto c = addOnGpu(a, b);
    int bad = 0;
    for (int i = 0; i < n; i++) if (c[i] != 3.0f * i) bad++;
    EXPECT_EQ(bad, 0);
}
// [/snippet]

MINITEST_MAIN
