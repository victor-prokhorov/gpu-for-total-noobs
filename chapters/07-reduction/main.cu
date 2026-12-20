#include <cstdio>
#include "kernels.cuh"

int main() {
    std::vector<int> v(1 << 24);
    unsigned long long expected = 0;
    for (size_t i = 0; i < v.size(); i++) { v[i] = i % 100; expected += v[i]; }

    sumOnGpu(v, Method::Shared);   // warm-up
    float msA, msS;
    auto a = sumOnGpu(v, Method::Atomic, &msA);
    auto s = sumOnGpu(v, Method::Shared, &msS);
    printf("expected              : %llu\n", expected);
    printf("v1 atomic per element : %llu  %7.3f ms\n", a, msA);
    printf("v2 shared memory tree : %llu  %7.3f ms\n", s, msS);
    printf(a == expected && s == expected ? "PASS\n" : "FAIL\n");
    return 0;
}
