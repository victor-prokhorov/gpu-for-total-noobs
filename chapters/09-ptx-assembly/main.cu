#include "kernels.cuh"

int main() {
    std::string ptx = addPtxSource();
    printf("Loaded %zu bytes of PTX from %s/add.ptx\n", ptx.size(), CHAPTER_DIR);
    CUfunction add = loadPtxKernel(ptx, "add");

    int n = 1 << 20;
    std::vector<float> a(n), b(n);
    for (int i = 0; i < n; i++) { a[i] = (float)i; b[i] = 0.5f; }
    auto c = addWithPtx(add, a, b);

    int errors = 0;
    for (int i = 0; i < n; i++) if (c[i] != a[i] + b[i]) errors++;
    printf("c[777] = %.1f (expected 777.5)\n", c[777]);
    printf(errors == 0 ? "PASS\n" : "FAIL\n");
    return 0;
}
