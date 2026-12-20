#include "kernels.cuh"

int main() {
    // [snippet:device_info]
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s\n", prop.name);
    printf("  compute capability : %d.%d\n", prop.major, prop.minor);
    printf("  SMs (core groups)  : %d\n", prop.multiProcessorCount);
    printf("  max threads/block  : %d\n", prop.maxThreadsPerBlock);
    printf("  memory             : %.1f GiB\n", prop.totalGlobalMem / (1024.0 * 1024 * 1024));
    // [/snippet]

    int n = 1000;
    int* d_out;
    CHECK(cudaMalloc(&d_out, n * sizeof(int)));

    // [snippet:silent]
    printf("\nLaunching with 2048 threads per block (limit is 1024)...\n");
    fill<<<1, 2048>>>(d_out, n);          // nothing is printed, nothing crashes...
    printf("cudaGetLastError says: %s\n", cudaGetErrorString(cudaGetLastError()));
    // [/snippet]

    printf("\nLaunching correctly...\n");
    bool ok = tryFill(d_out, n, (n + 255) / 256, 256) == cudaSuccess;
    int last;
    CHECK(cudaMemcpy(&last, d_out + n - 1, sizeof(int), cudaMemcpyDeviceToHost));
    printf("out[%d] = %d\n", n - 1, last);
    printf(ok && last == n - 1 ? "PASS\n" : "FAIL\n");
    CHECK(cudaFree(d_out));
    return 0;
}
