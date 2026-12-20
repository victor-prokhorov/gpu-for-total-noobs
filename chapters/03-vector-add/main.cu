#include <cstdio>
#include "kernels.cuh"

int main() {
    const int n = 1 << 20;
    std::vector<float> a(n), b(n);
    for (int i = 0; i < n; i++) { a[i] = (float)i; b[i] = 2.0f * i; }

    std::vector<float> c = addOnGpu(a, b);

    int errors = 0;
    for (int i = 0; i < n; i++) if (c[i] != a[i] + b[i]) errors++;
    printf("%d elements, %d blocks of 256 threads\n", n, (n + 255) / 256);
    printf("c[12345] = %.0f (expected %.0f)\n", c[12345], a[12345] + b[12345]);
    printf(errors == 0 ? "PASS\n" : "FAIL\n");
    return 0;
}
