# Chapter 07 — Threads working together: reduction

**Goal:** add up 16 million numbers. Up to now every thread worked alone.

## Why this is hard

One thread per element is easy when each element has its own output. A sum has
*one* output that 16M threads all want to write. Three new tools:

- **`atomicAdd(ptr, v)`** — a read-modify-write that no other thread can
  interleave with. Without it, two threads doing `*p += 1` can both read 5,
  both write 6, and one update is lost.
- **`__shared__` memory** — a small scratchpad on the chip itself: tens of
  clock cycles to read, against hundreds for the GPU's main memory. The threads of one block share it;
  other blocks cannot see it. A block gets **48 KB** by default (recent chips
  have 100-228 KB per SM available, but going above 48 KB in one block needs an
  explicit `cudaFuncSetAttribute` opt-in).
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

    // Halving tree. blockDim.x must be a power of two, or an odd half gets
    // dropped: with 100 threads the strides go 50, 25, 12, ... and the stride-12
    // round only adds s[12..23] into s[0..11], so s[24] is never counted.
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();                      // wait before the next round
    }
    if (tid == 0) atomicAdd(total, s[0]);
}
```

One atomic per *block* instead of per element: 65,536 instead of 16,777,216.

### The tree, with a block of 8

Each round, the lower half of the array absorbs the upper half. Everything above
the line that round is dead afterwards and never read again.

```
   index    0    1    2    3    4    5    6    7
   s[]      3    1    4    1    5    9    2    6
            └────┴────┴────┴────┘    │    │    │    stride 4:
                 s[0]+=s[4]  s[1]+=s[5]  s[2]+=s[6]  s[3]+=s[7]

   s[]      8   10    6    7    ·    ·    ·    ·    (4..7 now dead)
            └────┴────┘                            stride 2:
                 s[0]+=s[2]   s[1]+=s[3]

   s[]     14   17    ·    ·                        (2..3 now dead)
            └────┘                                 stride 1:
                 s[0]+=s[1]

   s[]     31                          <- thread 0 atomicAdds this to the total
```

log2(256) = 8 rounds instead of 256 sequential adds, and half the threads drop
out each round.

## Launching it

Dynamic shared memory means the size is a **third `<<<>>>` argument**, in bytes:

<!-- snippet: kernels.cuh#host -->
```cpp
// `threads` must be a power of two (the tree halves the stride each round).
unsigned long long sumOnGpu(const std::vector<int>& v, Method m, float* ms = nullptr,
                            int threads = BLOCK) {
    int n = (int)v.size();
    int* d_in; unsigned long long* d_total;
    CHECK(cudaMalloc(&d_in, n * sizeof(int)));
    CHECK(cudaMalloc(&d_total, sizeof(unsigned long long)));
    CHECK(cudaMemcpy(d_in, v.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemset(d_total, 0, sizeof(unsigned long long)));

    cudaEvent_t a, b; CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
    int blocks = (n + threads - 1) / threads;
    CHECK(cudaEventRecord(a));
    if (m == Method::Atomic) {
        sumAtomic<<<blocks, threads>>>(d_in, d_total, n);
    } else {
        // third <<<>>> argument = bytes of dynamic shared memory per block
        sumShared<<<blocks, threads, threads * sizeof(unsigned long long)>>>(d_in, d_total, n);
    }
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(b)); CHECK(cudaEventSynchronize(b));
    if (ms) CHECK(cudaEventElapsedTime(ms, a, b));
    // ... then copy the total back, free everything, return it (see kernels.cuh)
```

(The `float* ms` parameter is an optional out-parameter for the kernel time; the
tests below pass `nullptr` when they do not care.)

## The bug this chapter exists to teach

Remove the `__syncthreads()` inside the loop. The tests may well still pass.
Then they fail, on a different machine, next Tuesday. Threads of one warp
*usually* move together, so a run can look fine, but nothing guarantees it, and
across warps there is no ordering at all. **Race conditions in GPU code are not reliably reproducible.**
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

From the repository root:

```
ctest --test-dir build -C Release -R 07 --output-on-failure
./build/07-reduction       # compare the two timings
```

```
expected              : 830471520
v1 atomic per element : 830471520   13.694 ms
v2 shared memory tree : 830471520    0.631 ms
PASS
```

22x, for the same answer. The shared-memory version does 65,536 atomic
operations where the first does 16,777,216.

## Try it yourself

1. Delete the `__syncthreads()` **inside** the loop and run the tests twenty
   times. Some or all of the runs may pass. That is the lesson.
2. Put that `__syncthreads()` back, but *inside* the `if (tid < stride)` braces.
   Now only some threads of the block reach the barrier, which is undefined
   behaviour: the kernel may hang, return nonsense, or appear to work.
3. Run `compute-sanitizer --tool racecheck ./build/07-reduction` on the broken
   version and read what it reports.

## Going further

Production reductions go further still: `__shfl_down_sync` exchanges values
between threads of a warp with no shared memory at all, and CUB
(`cub::DeviceReduce::Sum`) is a header-only library that ships with CUDA and
beats anything you will hand-write. Know how it works, then use the library.

Next: [chapter 08 — matrix multiply](../08-matmul/README.md)
