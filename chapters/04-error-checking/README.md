# Chapter 04 — Checking for errors

**Goal:** stop writing CUDA that fails silently. Do this from now on, always.

## The trap

```
   cudaMalloc(...)      ──▶ returns cudaError_t   ← you ignored it
   kernel<<<...>>>()    ──▶ returns NOTHING       ← nothing to ignore
   cudaMemcpy(...)      ──▶ returns cudaError_t   ← you ignored it

   Result: your program prints zeros and exits 0. Nothing ran.
```

A kernel launch is asynchronous and returns `void`. If the configuration is
invalid (too many threads, zero blocks) or the kernel crashes mid-flight
(out-of-bounds write, illegal address), you find out only if you ask:

| question                              | how to ask                 |
|---------------------------------------|----------------------------|
| was the *launch* accepted?            | `cudaGetLastError()`       |
| did the kernel *run* without crashing?| `cudaDeviceSynchronize()`  |
| did this `cuda*` call work?           | its return value           |

## The macro

Copy this into everything you write. It is in `chapters/common/check.h`:

<!-- snippet: ../common/check.h#check -->
```cpp
#define CHECK(call)                                                       \
    do {                                                                  \
        cudaError_t err = (call);                                         \
        if (err != cudaSuccess) {                                         \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                   \
                    cudaGetErrorString(err), __FILE__, __LINE__);         \
            exit(1);                                                      \
        }                                                                 \
    } while (0)
```

Wrapped in `do { } while (0)` so that `if (x) CHECK(...); else ...` still
compiles. `__FILE__` and `__LINE__` tell you *where*, which is the whole point.

## Seeing the silence

<!-- snippet: main.cu#silent -->
```cpp
    printf("\nLaunching with 2048 threads per block (limit is 1024)...\n");
    fill<<<1, 2048>>>(d_out, n);          // nothing is printed, nothing crashes...
    printf("cudaGetLastError says: %s\n", cudaGetErrorString(cudaGetLastError()));
```

Prints `cudaGetLastError says: invalid argument` (on CUDA 13.3; older toolkits
word it `invalid configuration argument` — see below). Without that line you
would have seen nothing at all.

## Reporting instead of exiting, so tests can check it

<!-- snippet: kernels.cuh#launch -->
```cpp
// Launch fill<<<blocks, threads>>> and REPORT what happened instead of crashing.
cudaError_t tryFill(int* d_out, int n, int blocks, int threads) {
    fill<<<blocks, threads>>>(d_out, n);
    cudaError_t err = cudaGetLastError();      // was the launch itself OK?
    if (err != cudaSuccess) return err;
    return cudaDeviceSynchronize();            // did the kernel run OK?
}
```

## Two kinds of error: the kind that clears, and the kind that sticks

`cudaGetLastError()` returns the last error **and resets it**, so a second call
returns `cudaSuccess`. That is fine for a rejected launch like the one above:
nothing ran, nothing broke, and the next launch works.

A kernel that *crashes* (an out-of-bounds write that hits an illegal address,
say) is different. That error is **sticky**: the GPU context is now broken, and
every CUDA call after it in this process fails with the same error, including
`cudaMalloc` and `cudaMemcpy` calls that have nothing to do with the bug. The
only cure is to restart the process. So when the *first* `CHECK` that fires is
on an innocent-looking `cudaMemcpy`, the real culprit is usually the kernel
launched just before it.

## Asking the GPU about itself

<!-- snippet: main.cu#device_info -->
```cpp
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s\n", prop.name);
    printf("  compute capability : %d.%d\n", prop.major, prop.minor);
    printf("  SMs (core groups)  : %d\n", prop.multiProcessorCount);
    printf("  max threads/block  : %d\n", prop.maxThreadsPerBlock);
    printf("  memory             : %.1f GiB\n", prop.totalGlobalMem / (1024.0 * 1024 * 1024));
```

Useful numbers: `multiProcessorCount` is how many SMs the chip has — each SM
holds *several* blocks at once (up to 16-32, depending on architecture and how
much shared memory and how many registers each block needs), so the number of
blocks actually resident is SMs x blocks-per-SM. Launch many more blocks than
SMs, not the same number. `maxThreadsPerBlock` is 1024 on every GPU since 2010, and
`major.minor` is the "compute capability" you pass to `nvcc -arch=sm_XY`
(e.g. 8.6 → `sm_86`).

## One error code, or several?

A trap worth knowing before you write the tests: **the exact error code for an
impossible launch is not stable across CUDA versions.** The same 2048-thread
launch reports `cudaErrorInvalidConfiguration` on older toolkits and
`cudaErrorInvalidValue` ("invalid argument") on CUDA 13.3. So assert that an
error was reported, not which one:

<!-- snippet: kernels.cuh#isbad -->
```cpp
// Which code you get for an impossible launch depends on the CUDA version:
// older toolkits say cudaErrorInvalidConfiguration, CUDA 13.3 says
// cudaErrorInvalidValue ("invalid argument"). Either way it is not success.
// Check for "an error was reported", not for one exact code.
bool isBadLaunch(cudaError_t err) {
    return err == cudaErrorInvalidConfiguration || err == cudaErrorInvalidValue;
}
```

(This is not hypothetical: the first version of this chapter asserted the exact
code, passed review, and failed the moment it was run on a real GPU with
CUDA 13.3.)

## The tests

<!-- snippet: test.cu#tests -->
```cpp
TEST(valid_launch_succeeds) {
    int* d; CHECK(cudaMalloc(&d, 1000 * sizeof(int)));
    EXPECT_EQ(tryFill(d, 1000, 4, 256), cudaSuccess);
    CHECK(cudaFree(d));
}

TEST(too_many_threads_per_block_is_reported) {
    int* d; CHECK(cudaMalloc(&d, 2048 * sizeof(int)));
    // The hardware limit is 1024 threads per block.
    EXPECT_TRUE(isBadLaunch(tryFill(d, 2048, 1, 2048)));
    CHECK(cudaFree(d));
}

TEST(zero_blocks_is_reported) {
    int* d; CHECK(cudaMalloc(&d, sizeof(int)));
    EXPECT_TRUE(isBadLaunch(tryFill(d, 1, 0, 256)));
    CHECK(cudaFree(d));
}
```

## Also in your toolbox

- `compute-sanitizer ./your_program` — the GPU's valgrind. Catches out-of-bounds
  writes and races that `CHECK` cannot. Slow, but it finds the real bug.
  Ships with the CUDA toolkit; nothing to install.
- `cuda-gdb` — breakpoints inside kernels. Also with the toolkit.
- `nsys profile ./your_program` and `ncu ./your_program` — NVIDIA's timeline and
  kernel profilers, for when you reach chapter 08 and want to know *why* it's
  slow. These are **separate downloads** (Nsight Systems / Nsight Compute), and
  `ncu` needs root or a driver setting on Linux to read hardware counters.

## Run it

From the repository root:

```
ctest --test-dir build -C Release -R 04 --output-on-failure
```

`./build/04-error-checking` prints your GPU's details, then deliberately fails
a launch, then succeeds. The first block is whatever card you have:

```
GPU: NVIDIA GeForce RTX 3070 Laptop GPU
  compute capability : 8.6
  SMs (core groups)  : 40
  max threads/block  : 1024
  memory             : 8.0 GiB

Launching with 2048 threads per block (limit is 1024)...
cudaGetLastError says: invalid argument

Launching correctly...
out[999] = 999
PASS
```

Next: [chapter 05 — is the GPU actually faster?](../05-timing/README.md)
