# Chapter 07 — Threads working together: reduction

**Goal:** add up 16 million numbers. Up to now every thread worked alone.

## Why this is hard

One thread per element is easy when each element has its own output. A sum has
*one* output that 16M threads all want to write. Two new tools:

- **`atomicAdd(ptr, v)`** — a read-modify-write that no other thread can
  interleave with. Without it, two threads doing `*p += 1` can both read 5,
  both write 6, and one update is lost.
- **`__shared__` memory** — a small (48-228 KB) scratchpad per block, roughly
  100x lower latency than global VRAM. The threads of one block share it;
  other blocks cannot see it.
- **`__syncthreads()`** — a barrier. Every thread of the block waits until all
  have arrived. You need it before reading what other threads wrote.

## Version 1: correct but slow

<!-- snippet: kernels.cuh#atomic -->
```cpp
// v1: every thread adds its number straight into ONE global total.
__global__ void sumAtomic(const int* in, unsigned long long* total, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(total, (unsigned long long)in[i]);
}
```

16 million threads serialising on one memory address. It works, and on modern
GPUs it is not as catastrophic as it sounds (atomics run in the L2 cache), but
it is the wrong shape.

## Version 2: a tree in shared memory

<!-- snippet: kernels.cuh#shared -->
```cpp
#define BLOCK 256
// v2: each block sums its own chunk in fast shared memory (a tree),
//     then only thread 0 of the block does ONE atomicAdd.
//
// `extern __shared__` = the size is given at launch time, as the third
// <<<>>> argument, so this kernel works with any power-of-two block size,
// not just the 256 it was written for.
__global__ void sumShared(const int* in, unsigned long long* total, int n) {
    extern __shared__ unsigned long long s[];   // one scratchpad per block
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    s[tid] = (i < n) ? in[i] : 0;             // each thread loads one value
    __syncthreads();                          // wait: whole block has loaded

    // Halving tree. blockDim.x must be a power of two, or the halving skips
    // elements (100 -> 50 -> 25 -> 12 would drop s[24] and s[49]).
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();                      // wait before the next round
    }
    if (tid == 0) atomicAdd(total, s[0]);
}
```

One atomic per *block* instead of per element: 65,536 instead of 16,777,216.

### The tree, with a block of 8

```
   s[]  3   1   4   1   5   9   2   6
        │   │   │   │   ╱   ╱   ╱   ╱     stride 4: s[i] += s[i+4]
        ▼   ▼   ▼   ▼
        8  10   6   7   .   .   .   .
        │   │   ╱   ╱                     stride 2: s[i] += s[i+2]
        ▼   ▼
       14  17   .   .
        │   ╱                             stride 1: s[i] += s[i+1]
        ▼
       31
```

log2(256) = 8 rounds instead of 256 sequential adds, and half the threads drop
out each round.

## The bug this chapter exists to teach

Remove the `__syncthreads()` inside the loop. The tests will pass. Then they
will fail, on a different machine, next Tuesday. Threads of a warp run in
lockstep so small cases *look* fine, but across warps there is no ordering
guarantee at all. **Race conditions in GPU code are not reliably reproducible.**
`compute-sanitizer --tool racecheck ./build/07-reduction` finds them.

A second rule: `__syncthreads()` must be reached by **every** thread of the
block. Putting it inside `if (tid < stride)` is a deadlock (or undefined
behaviour), which is why the barrier in the loop is outside the `if`.

## The tests

<!-- snippet: test.cu#tests -->
```cpp
TEST(sum_of_1_to_10_is_55) {
    std::vector<int> v = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    EXPECT_EQ(sumOnGpu(v, Method::Atomic), 55ULL);
    EXPECT_EQ(sumOnGpu(v, Method::Shared), 55ULL);
}

TEST(not_a_multiple_of_block_size) {
    std::vector<int> v(1000, 3);   // 1000 = 3 full blocks + a partial one
    EXPECT_EQ(sumOnGpu(v, Method::Shared), 3000ULL);
}

TEST(works_at_other_block_sizes) {
    // sumShared sizes its scratchpad at launch, so 64, 512 and 1024 all work.
    std::vector<int> v(5000, 7);
    for (int threads : {64, 256, 512, 1024})
        EXPECT_EQ(sumOnGpu(v, Method::Shared, nullptr, threads), 35000ULL);
}

TEST(both_methods_agree_on_16M_numbers) {
    std::vector<int> v(1 << 24);
    unsigned long long expected = 0;
    for (size_t i = 0; i < v.size(); i++) { v[i] = i % 100; expected += v[i]; }
    EXPECT_EQ(sumOnGpu(v, Method::Atomic), expected);
    EXPECT_EQ(sumOnGpu(v, Method::Shared), expected);
}
```

Both versions must agree with a CPU-computed expected value. That is the whole
TDD trick for GPU code: a slow, obviously-correct reference, and an assertion
that the fast version matches it.

## Run it

```
ctest --test-dir build -C Release -R 07 --output-on-failure
./build/07-reduction       # compare the two timings
```

## Going further

Production reductions go further still: `__shfl_down_sync` exchanges values
between threads of a warp with no shared memory at all, and CUB
(`cub::DeviceReduce::Sum`) is a header-only library that ships with CUDA and
beats anything you will hand-write. Know how it works, then use the library.

Next: [chapter 08 — matrix multiply](../08-matmul/README.md)
