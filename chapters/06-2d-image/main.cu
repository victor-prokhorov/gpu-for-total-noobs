#include <cstdio>
#include "kernels.cuh"

void savePGM(const char* path, const std::vector<unsigned char>& img, int w, int h) {
    FILE* f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", path); exit(1); }
    fprintf(f, "P5\n%d %d\n255\n", w, h);   // PGM = the simplest grayscale image format
    fwrite(img.data(), 1, img.size(), f);
    fclose(f);
}

int main() {
    const int W = 640, H = 480;
    std::vector<unsigned char> img(W * H);
    // test pattern: diagonal gradient with a black square in the middle
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            bool square = x > 220 && x < 420 && y > 140 && y < 340;
            img[y * W + x] = square ? 0 : (unsigned char)((x + y) * 255 / (W + H));
        }

    auto out = invertOnGpu(img, W, H);
    savePGM("before.pgm", img, W, H);
    savePGM("after.pgm", out, W, H);

    int errors = 0;
    for (int i = 0; i < W * H; i++) if (out[i] != 255 - img[i]) errors++;
    printf("grid of %dx%d blocks, each 16x16 threads\n", (W + 15) / 16, (H + 15) / 16);
    printf("wrote before.pgm and after.pgm\n");
    printf(errors == 0 ? "PASS\n" : "FAIL\n");
    return 0;
}
