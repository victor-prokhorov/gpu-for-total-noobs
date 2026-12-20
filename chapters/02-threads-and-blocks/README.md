# Chapter 02 — Threads and blocks

**Goal:** understand how one launch becomes thousands of threads.

## Launch configuration

```
            kernel<<< blocks , threadsPerBlock >>>()
                       │              │
                       │              └── threads in each block (1 … 1024)
                       └── how many blocks (up to ~2 billion)

   total threads = blocks * threadsPerBlock
```

Every thread runs the *same code* and tells itself apart with three built-ins:

| built-in      | meaning                           | with `<<<3, 4>>>` |
|---------------|-----------------------------------|-------------------|
| `threadIdx.x` | my index inside my block          | 0…3               |
| `blockIdx.x`  | which block I am in               | 0…2               |
| `blockDim.x`  | threads per block                 | 4                 |
| `gridDim.x`   | number of blocks                  | 3                 |

## The most important line in GPU programming

<!-- snippet: kernels.cuh#who_am_i -->
```cpp
__global__ void whoAmI() {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // THE line of GPU programming
    printf("block %d, thread %d  ->  global index %2d\n", blockIdx.x, threadIdx.x, i);
}
```

Why the multiply-add? Because blocks are laid end to end:

```
   blockIdx.x:      0                1                2
                ┌───────────┐    ┌───────────┐    ┌───────────┐
   threadIdx.x: │ 0  1  2  3│    │ 0  1  2  3│    │ 0  1  2  3│
                └───────────┘    └───────────┘    └───────────┘
   global i:      0  1  2  3        4  5  6  7       8  9 10 11
                                   ▲
                      i = blockIdx.x * blockDim.x + threadIdx.x
                        =     1      *     4      +     3        = 7
```

`i` is "which element of the array am I responsible for". Almost every kernel
you will ever write starts with that line.

## Why blocks exist at all

A GPU is built of **SMs** (streaming multiprocessors) — think of them as
near-independent cores, 20 to 150 of them. One block runs entirely on one SM, and
the threads of a block can talk to each other through fast shared memory
(chapter 07). Threads in *different* blocks cannot, and the blocks may run in
any order, on any SM, even at different times. That is what lets the same
program scale from a laptop GPU to an H100 without changes.

Inside a block, threads run in groups of 32 called a **warp**, in lockstep.
That is why 256 (= 8 warps) is the usual default for threads per block.

## Recording who is who

<!-- snippet: kernels.cuh#record -->
```cpp
// Every thread writes down who it is, at its own global index.
__global__ void recordIds(int* globalIdx, int* blockIds, int* threadIds) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    globalIdx[i] = i;
    blockIds[i]  = blockIdx.x;
    threadIds[i] = threadIdx.x;
}
```

## The tests

<!-- snippet: test.cu#tests -->
```cpp
TEST(three_blocks_of_four_cover_0_to_11) {
    Ids ids = launchAndRecord(3, 4);
    for (int i = 0; i < 12; i++) EXPECT_EQ(ids.global[i], i);
}

TEST(index_7_is_block_1_thread_3) {
    Ids ids = launchAndRecord(3, 4);
    EXPECT_EQ(ids.block[7], 1);
    EXPECT_EQ(ids.thread[7], 3);
}

TEST(shape_changes_but_coverage_does_not) {
    // 2x8, 4x4, 16x1: always 16 threads, always indices 0..15
    int shapes[][2] = {{2, 8}, {4, 4}, {16, 1}};
    for (auto& s : shapes) {
        Ids ids = launchAndRecord(s[0], s[1]);
        for (int i = 0; i < 16; i++) EXPECT_EQ(ids.global[i], i);
    }
}
```

## Run it

From the repository root:

```
ctest --test-dir build -C Release -R 02 --output-on-failure
```

`./build/02-threads-and-blocks` prints the 12 threads (in some order) and then
`PASS`:

```
block 2, thread 0  ->  global index  8
block 2, thread 1  ->  global index  9
...
block 1, thread 3  ->  global index  7
block 0, thread 3  ->  global index  3
PASS
```

On the run above the blocks came out 2, 1, 0. Yours may come out in any order at
all — that is the lesson, not a glitch.

Note the printed lines are **not** in order. Threads run in parallel, there is
no "first". Never write a kernel that depends on thread ordering.

## Try it yourself

1. Launch `<<<1, 2048>>>`. Nothing happens — chapter 04 explains why.
2. Print `gridDim.x` and `blockDim.x` too, and check they match your launch.
3. Work out on paper which `(blockIdx, threadIdx)` holds global index 100 with
   `<<<10, 32>>>`, then verify with the test helper.

Next: [chapter 03 — vector add](../03-vector-add/README.md)
