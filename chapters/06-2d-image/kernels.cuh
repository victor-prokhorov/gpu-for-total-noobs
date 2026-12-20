#pragma once
#include <vector>
#include "check.h"

// [snippet:kernel]
__global__ void invert(unsigned char* img, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;   // column
    int y = blockIdx.y * blockDim.y + threadIdx.y;   // row
    if (x < width && y < height) {
        int i = y * width + x;                       // 2D -> 1D
        img[i] = 255 - img[i];
    }
}
// [/snippet]

// [snippet:host]
std::vector<unsigned char> invertOnGpu(const std::vector<unsigned char>& img, int w, int h) {
    size_t bytes = (size_t)w * h;
    unsigned char* d_img;
    CHECK(cudaMalloc(&d_img, bytes));
    CHECK(cudaMemcpy(d_img, img.data(), bytes, cudaMemcpyHostToDevice));

    dim3 threads(16, 16);                            // a 16x16 block of threads = 256
    dim3 blocks((w + threads.x - 1) / threads.x,     // tiles across
                (h + threads.y - 1) / threads.y);    // tiles down
    invert<<<blocks, threads>>>(d_img, w, h);
    CHECK(cudaGetLastError());

    std::vector<unsigned char> out(bytes);
    CHECK(cudaMemcpy(out.data(), d_img, bytes, cudaMemcpyDeviceToHost));
    CHECK(cudaFree(d_img));
    return out;
}
// [/snippet]
