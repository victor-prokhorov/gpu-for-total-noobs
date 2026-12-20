# Chapter 01 — Hello from the GPU

**Goal:** run one function on the GPU and prove it ran.

## The one picture to keep in your head

```
        CPU (host)                          GPU (device)
   ┌──────────────────┐              ┌───────────────────────┐
   │  your main()     │              │  thousands of small   │
   │  runs one thing  │  ── launch ─▶│  threads run the SAME │
   │  at a time, fast │              │  function at once     │
   │                  │◀─── copy ────│                       │
   │    system RAM    │              │      its own VRAM     │
   └──────────────────┘              └───────────────────────┘
```

Two separate computers in one box, with their own memory. Everything that
follows is about those two arrows: **launch** and **copy**.

## The code

A function that runs on the GPU is called a **kernel** and is marked `__global__`:

<!-- snippet: kernels.cuh#hello -->
```cpp
// __global__ = "runs on the GPU, launched from the CPU". This is a kernel.
__global__ void hello() {
    printf("Hello from the GPU!\n");
}
```

A kernel cannot return a value. There is no `return 42` to the CPU, because
there are many threads and no single answer. Instead it **writes into GPU memory**,
and the CPU copies that back:

<!-- snippet: kernels.cuh#write_answer -->
```cpp
// Kernels can't return a value. They write results into GPU memory instead.
__global__ void writeAnswer(int* out) {
    *out = 42;
}

// Host (CPU) helper: run the kernel and bring the answer back.
int answerFromGpu() {
    int* d_out;                                    // d_ = lives on the device (GPU)
    CHECK(cudaMalloc(&d_out, sizeof(int)));        // allocate 4 bytes on the GPU
    writeAnswer<<<1, 1>>>(d_out);                  // 1 block of 1 thread
    CHECK(cudaGetLastError());
    int h_out = 0;                                 // h_ = lives on the host (CPU)
    CHECK(cudaMemcpy(&h_out, d_out, sizeof(int), cudaMemcpyDeviceToHost));
    CHECK(cudaFree(d_out));
    return h_out;
}
```

And `main`:

<!-- snippet: main.cu#main -->
```cpp
int main() {
    printf("Hello from the CPU!\n");
    hello<<<1, 1>>>();               // ask the GPU to run hello() once
    CHECK(cudaDeviceSynchronize());  // the CPU does not wait by default: wait now
    int answer = answerFromGpu();
    printf("The GPU says the answer is %d\n", answer);
    printf(answer == 42 ? "PASS\n" : "FAIL\n");
    return 0;
}
```

`cudaDeviceSynchronize()` matters: launching a kernel is *asynchronous*. The CPU
hands the work over and immediately moves to the next line. Without the wait,
`main` can return and the process can exit before the GPU has printed anything.

## The test

<!-- snippet: test.cu#test -->
```cpp
TEST(gpu_writes_42) {
    EXPECT_EQ(answerFromGpu(), 42);
}
```

## Run it

```
cmake -B build
cmake --build build --config Release
ctest --test-dir build -C Release -R 01 --output-on-failure
```

Or just `./build/01-hello-gpu` (on Windows: `.\build\Release\01-hello-gpu.exe`).

## Try it yourself

1. Delete `cudaDeviceSynchronize()`. Does the GPU line still appear? (Often not.)
2. Change `hello<<<1, 1>>>()` to `hello<<<1, 5>>>()`. How many lines? That is chapter 02.
3. Make `writeAnswer` write `threadIdx.x` instead of `42` and launch it with
   `<<<1, 32>>>`. What ends up in `*out`? (Any of them. Welcome to races.)

Next: [chapter 02 — threads and blocks](../02-threads-and-blocks/README.md)
