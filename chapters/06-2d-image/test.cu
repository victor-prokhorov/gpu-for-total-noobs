#include "minitest.h"
#include "kernels.cuh"

// [snippet:tests]
TEST(black_becomes_white) {
    auto out = invertOnGpu({0, 0, 0, 0}, 2, 2);
    for (auto p : out) EXPECT_EQ(p, 255);
}

TEST(pixel_at_x_y_is_the_right_one) {
    // 3 wide, 2 tall. Only pixel (x=2, y=1) is 10.
    std::vector<unsigned char> img(6, 0);
    img[1 * 3 + 2] = 10;
    auto out = invertOnGpu(img, 3, 2);
    EXPECT_EQ(out[5], 245);
    EXPECT_EQ(out[0], 255);
}

TEST(odd_size_not_multiple_of_16) {
    int w = 37, h = 23;   // edges: some threads fall outside and must do nothing
    std::vector<unsigned char> img(w * h);
    for (int i = 0; i < w * h; i++) img[i] = (unsigned char)i;
    auto out = invertOnGpu(img, w, h);
    for (int i = 0; i < w * h; i++) EXPECT_EQ(out[i], (unsigned char)(255 - img[i]));
}
// [/snippet]

MINITEST_MAIN
