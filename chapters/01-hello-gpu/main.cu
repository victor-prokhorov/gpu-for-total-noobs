#include "kernels.cuh"

// [snippet:main]
int main() {
    printf("Hello from the CPU!\n");
    hello<<<1, 1>>>();               // ask the GPU to run hello() once
    CHECK(cudaDeviceSynchronize());  // the CPU does not wait by default: wait now
    int answer = answerFromGpu();
    printf("The GPU says the answer is %d\n", answer);
    printf(answer == 42 ? "PASS\n" : "FAIL\n");
    return 0;
}
// [/snippet]
