#include <vector>
#include "minitest.h"
#include "kernels.cuh"

// [snippet:tests]
TEST(result_is_still_correct) {
    int n = 100000;
    std::vector<float> a(n, 1.5f), b(n, 2.5f), c(n);
    addTimed(a.data(), b.data(), c.data(), n);
    for (float x : c) EXPECT_EQ(x, 4.0f);
}

TEST(timings_are_positive_and_sane) {
    int n = 1 << 22;
    std::vector<float> a(n, 1), b(n, 1), c(n);
    Timings t = addTimed(a.data(), b.data(), c.data(), n);
    EXPECT_TRUE(t.copyIn > 0 && t.kernel > 0 && t.copyOut > 0);
    EXPECT_TRUE(t.copyIn + t.kernel + t.copyOut < 5000);   // well under 5 s
}
// [/snippet]

MINITEST_MAIN
