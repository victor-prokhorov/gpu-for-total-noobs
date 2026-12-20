#include "kernels.cuh"

int main() {
    whoAmI<<<3, 4>>>();              // 3 blocks x 4 threads = 12 threads
    CHECK(cudaDeviceSynchronize());

    Ids ids = launchAndRecord(3, 4);
    bool ok = true;
    for (int i = 0; i < 12; i++) ok = ok && ids.global[i] == i;
    printf(ok ? "PASS\n" : "FAIL\n");
    return 0;
}
