#include <chrono>
#include <vector>
#include "kernels.cuh"

int main() {
    const int n = 1 << 24;   // 16M floats = 64 MB per array
    std::vector<float> a(n), b(n), c(n), ref(n);
    for (int i = 0; i < n; i++) { a[i] = (float)(i % 1000); b[i] = 1.0f; }

    // [snippet:cpu]
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < n; i++) ref[i] = a[i] + b[i];
    auto stop = std::chrono::high_resolution_clock::now();
    double cpuMs = std::chrono::duration<double, std::milli>(stop - start).count();
    // [/snippet]

    // [snippet:warmup]
    addTimed(a.data(), b.data(), c.data(), 1024);   // warm-up: pays the one-time setup cost
    Timings t = addTimed(a.data(), b.data(), c.data(), n);   // the measurement
    // [/snippet]

    int errors = 0;
    for (int i = 0; i < n; i++) if (c[i] != ref[i]) errors++;
    // [snippet:bandwidth]
    // 3 arrays touched: a and b read, c written
    double gbps = 3.0 * n * sizeof(float) / (t.kernel / 1e3) / 1e9;
    // [/snippet]

    printf("CPU loop        : %8.3f ms\n", cpuMs);
    printf("GPU copy in     : %8.3f ms\n", t.copyIn);
    printf("GPU kernel      : %8.3f ms   <- the actual compute (%.0f GB/s)\n", t.kernel, gbps);
    printf("GPU copy out    : %8.3f ms\n", t.copyOut);
    printf("GPU total       : %8.3f ms\n", t.copyIn + t.kernel + t.copyOut);
    printf(errors == 0 ? "PASS\n" : "FAIL\n");
    return 0;
}
