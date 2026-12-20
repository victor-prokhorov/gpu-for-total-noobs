// Shared by every CUDA chapter. Explained in chapter 04.
#pragma once
#include <cstdio>
#include <cstdlib>

// [snippet:check]
#define CHECK(call)                                                       \
    do {                                                                  \
        cudaError_t err = (call);                                         \
        if (err != cudaSuccess) {                                         \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                   \
                    cudaGetErrorString(err), __FILE__, __LINE__);         \
            exit(1);                                                      \
        }                                                                 \
    } while (0)
// [/snippet]
