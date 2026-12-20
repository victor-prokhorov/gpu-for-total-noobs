#pragma once
#include <cuda.h>      // the low-level "driver API" (cu* functions)
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "check.h"

#define CU_CHECK(call)                                                    \
    do {                                                                  \
        CUresult r = (call);                                              \
        if (r != CUDA_SUCCESS) {                                          \
            const char* msg; cuGetErrorString(r, &msg);                   \
            fprintf(stderr, "CUDA error %s at %s:%d\n", msg, __FILE__, __LINE__); \
            exit(1);                                                      \
        }                                                                 \
    } while (0)

std::string readFile(const std::string& path) {
    std::ifstream f(path);
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path.c_str());
        exit(1);
    }
    std::stringstream ss; ss << f.rdbuf();
    return ss.str();
}

// [snippet:load]
// Load PTX text, let the driver JIT-compile it for this GPU, find the kernel.
CUfunction loadPtxKernel(const std::string& ptx, const char* name) {
    CHECK(cudaFree(0));                        // make sure a GPU context exists
    CUmodule module;
    CU_CHECK(cuModuleLoadData(&module, ptx.c_str()));   // PTX -> SASS happens here
    CUfunction fn;
    CU_CHECK(cuModuleGetFunction(&fn, module, name));
    return fn;
}
// [/snippet]

// [snippet:launch]
std::vector<float> addWithPtx(CUfunction add, const std::vector<float>& a,
                              const std::vector<float>& b) {
    int n = (int)a.size();
    size_t bytes = n * sizeof(float);
    float *d_a, *d_b, *d_c;
    CHECK(cudaMalloc(&d_a, bytes)); CHECK(cudaMalloc(&d_b, bytes)); CHECK(cudaMalloc(&d_c, bytes));
    CHECK(cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice));

    // add<<<blocks, 256>>>(d_a, d_b, d_c, n) written out by hand:
    void* args[] = {&d_a, &d_b, &d_c, &n};     // pointers to each parameter
    int blocks = (n + 255) / 256;
    CU_CHECK(cuLaunchKernel(add,
                            blocks, 1, 1,      // grid  (x, y, z)
                            256, 1, 1,         // block (x, y, z)
                            0, nullptr,        // shared memory bytes, stream
                            args, nullptr));
    CHECK(cudaDeviceSynchronize());

    std::vector<float> c(n);
    CHECK(cudaMemcpy(c.data(), d_c, bytes, cudaMemcpyDeviceToHost));
    CHECK(cudaFree(d_a)); CHECK(cudaFree(d_b)); CHECK(cudaFree(d_c));
    return c;
}
// [/snippet]

std::string addPtxSource() { return readFile(std::string(CHAPTER_DIR) + "/add.ptx"); }
