#include "minitest.h"
#include "kernels.cuh"

// [snippet:tests]
TEST(sum_of_1_to_10_is_55) {
    std::vector<int> v = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    EXPECT_EQ(sumOnGpu(v, Method::Atomic), 55ULL);
    EXPECT_EQ(sumOnGpu(v, Method::Shared), 55ULL);
}

TEST(not_a_multiple_of_block_size) {
    std::vector<int> v(1000, 3);   // 1000 = 3 full blocks + a partial one
    EXPECT_EQ(sumOnGpu(v, Method::Shared), 3000ULL);
}

TEST(works_at_other_block_sizes) {
    // sumShared sizes its scratchpad at launch, so 64, 512 and 1024 all work.
    std::vector<int> v(5000, 7);
    for (int threads : {64, 256, 512, 1024})
        EXPECT_EQ(sumOnGpu(v, Method::Shared, nullptr, threads), 35000ULL);
}

TEST(both_methods_agree_on_16M_numbers) {
    std::vector<int> v(1 << 24);
    unsigned long long expected = 0;
    for (size_t i = 0; i < v.size(); i++) { v[i] = i % 100; expected += v[i]; }
    EXPECT_EQ(sumOnGpu(v, Method::Atomic), expected);
    EXPECT_EQ(sumOnGpu(v, Method::Shared), expected);
}
// [/snippet]

MINITEST_MAIN
