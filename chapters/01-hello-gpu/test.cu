#include "minitest.h"
#include "kernels.cuh"

// [snippet:test]
TEST(gpu_writes_42) {
    EXPECT_EQ(answerFromGpu(), 42);
}
// [/snippet]

MINITEST_MAIN
