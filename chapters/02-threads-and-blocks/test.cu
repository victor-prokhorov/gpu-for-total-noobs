#include "minitest.h"
#include "kernels.cuh"

// [snippet:tests]
TEST(three_blocks_of_four_cover_0_to_11) {
    Ids ids = launchAndRecord(3, 4);
    for (int i = 0; i < 12; i++) EXPECT_EQ(ids.global[i], i);
}

TEST(index_7_is_block_1_thread_3) {
    Ids ids = launchAndRecord(3, 4);
    EXPECT_EQ(ids.block[7], 1);
    EXPECT_EQ(ids.thread[7], 3);
}

TEST(shape_changes_but_coverage_does_not) {
    // 2x8, 4x4, 16x1: always 16 threads, always indices 0..15
    int shapes[][2] = {{2, 8}, {4, 4}, {16, 1}};
    for (auto& s : shapes) {
        Ids ids = launchAndRecord(s[0], s[1]);
        for (int i = 0; i < 16; i++) EXPECT_EQ(ids.global[i], i);
    }
}
// [/snippet]

MINITEST_MAIN
