#include "minitest.h"
#include "kernels.cuh"

// [snippet:tests]
TEST(ptx_file_is_found) {
    EXPECT_TRUE(addPtxSource().find(".entry add") != std::string::npos);
}

TEST(hand_written_ptx_adds) {
    CUfunction add = loadPtxKernel(addPtxSource(), "add");
    auto c = addWithPtx(add, {1, 2, 3}, {10, 20, 30});
    EXPECT_EQ(c[0], 11.0f); EXPECT_EQ(c[1], 22.0f); EXPECT_EQ(c[2], 33.0f);
}

TEST(bounds_check_in_ptx_works) {
    // 1000 elements -> 4 blocks of 256 = 1024 threads; 24 must branch to DONE
    CUfunction add = loadPtxKernel(addPtxSource(), "add");
    std::vector<float> a(1000, 1), b(1000, 2);
    auto c = addWithPtx(add, a, b);
    for (float x : c) EXPECT_EQ(x, 3.0f);
}
// [/snippet]

MINITEST_MAIN
