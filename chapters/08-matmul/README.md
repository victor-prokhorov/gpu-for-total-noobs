# Chapter 08 — Matrix multiply: naive vs tiled

**Goal:** `C = A × B` for 1024x1024 matrices, and the single most important
optimisation in GPU programming.

This is the kernel that pays for the GPU. 1024³ ≈ 1.07 billion multiply-adds,
counted as 2 x 1024³ ≈ 2.1 **GFLOP** (a multiply-add is two floating point
operations), over only 12 MB of data: finally, lots of math per byte.

## Version 1: naive

<!-- snippet: kernels.cuh#naive -->
```cpp
// One thread computes one C[row][col]: dot product of a row of A and a column of B.
__global__ void matmulNaive(const float* A, const float* B, float* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < N) {
        float sum = 0;
        for (int k = 0; k < N; k++) sum += A[row * N + k] * B[k * N + col];
        C[row * N + col] = sum;
    }
}
```

One thread per output element, reading one row of A and one column of B
straight from global memory.

Count the reads: each thread reads 2N floats, and there are N² threads, so
**2N³ reads** for N² useful outputs. Every element of A is read N times by
different threads. The data is tiny; the traffic is enormous.

## Version 2: tiled

The fix: the threads of a block need overlapping data, so let them load it
**once** into shared memory and share.

One block (16x16 threads) owns one 16x16 square of C, marked ■ below. Drawn
here with N = 4 tiles, so each matrix is a 4x4 grid of 16x16 tiles. To compute
its square, the block needs *its row strip* of A and *its column strip* of B,
and it walks along them one tile at a time: step `t` loads tile `t` of each.

```
                                    B  (N x N)
                              ┌────┬────┬────┬────┐
                              │    │ t0 │    │    │  │ step t walks
                              ├────┼────┼────┼────┤  │ DOWN this
                              │    │ t1 │    │    │  │ column strip
                              ├────┼────┼────┼────┤  │ of B
                              │    │ t2 │    │    │  │
                              ├────┼────┼────┼────┤  ▼
                              │    │ t3 │    │    │
                              └────┴────┴────┴────┘
          A  (N x N)                C = A x B  (N x N)
   ┌────┬────┬────┬────┐      ┌────┬────┬────┬────┐
   │ t0 │ t1 │ t2 │ t3 │      │    │ ■■ │    │    │ ← this block's square:
   ├────┼────┼────┼────┤      ├────┼────┼────┼────┤   row strip 0 of A
   │    │    │    │    │      │    │    │    │    │   x column strip 1 of B
   ├────┼────┼────┼────┤      ├────┼────┼────┼────┤
   │    │    │    │    │      │    │    │    │    │
   ├────┼────┼────┼────┤      ├────┼────┼────┼────┤
   │    │    │    │    │      │    │    │    │    │
   └────┴────┴────┴────┘      └────┴────┴────┴────┘
   ──────────────────▶
   step t walks ACROSS this row strip of A

   step t = 0:   tA = A tile t0,  tB = B tile t0   ┐
   step t = 1:   tA = A tile t1,  tB = B tile t1   │ each step adds
   step t = 2:   tA = A tile t2,  tB = B tile t2   │ tA x tB into the
   step t = 3:   tA = A tile t3,  tB = B tile t3   ┘ block's running sum
```

Inside one step: each of the block's 256 threads copies exactly **one** element
of A and one of B into shared memory, they all wait at a barrier, and then each
thread reads 16 values from `tA` and 16 from `tB` — all from shared memory
instead of from the GPU's main memory.

<!-- snippet: kernels.cuh#tiled -->
```cpp
#define TILE 16
// Same result, but the block first copies a TILE x TILE piece of A and of B
// into shared memory, and every thread reuses it TILE times.
__global__ void matmulTiled(const float* A, const float* B, float* C, int N) {
    __shared__ float tA[TILE][TILE];
    __shared__ float tB[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;
    float sum = 0;

    for (int t = 0; t < (N + TILE - 1) / TILE; t++) {     // walk the tiles along k
        int aCol = t * TILE + tx, bRow = t * TILE + ty;
        tA[ty][tx] = (row < N && aCol < N) ? A[row * N + aCol] : 0;   // load 1 value of A
        tB[ty][tx] = (bRow < N && col < N) ? B[bRow * N + col] : 0;   // load 1 value of B
        __syncthreads();                                   // tile fully loaded
        for (int k = 0; k < TILE; k++) sum += tA[ty][k] * tB[k][tx];
        __syncthreads();                                   // done before overwriting
    }
    if (row < N && col < N) C[row * N + col] = sum;
}
```

Global reads drop from 2N³ to 2N³/TILE — a 16x reduction in memory traffic for
exactly the same arithmetic. Do not expect a 16x speed-up, though: the caches
were already catching many of the naive version's repeated reads, so the real
gain is much smaller (1.3x on the GPU measured below).

## The two barriers

```cpp
tA[ty][tx] = ...; tB[ty][tx] = ...;
__syncthreads();          // (1) nobody computes before the tile is fully loaded
for (k...) sum += ...;
__syncthreads();          // (2) nobody overwrites the tile while others still read it
```

Both are needed. Dropping (2) is the subtler bug: a fast warp races ahead to the
next tile and overwrites values a slow warp is still reading. It produces
*slightly* wrong numbers, intermittently, which is the worst kind.

## The tests

<!-- snippet: test.cu#tests -->
```cpp
TEST(two_by_two_by_hand) {
    // [1 2] x [5 6] = [1*5+2*7  1*6+2*8] = [19 22]
    // [3 4]   [7 8]   [3*5+4*7  3*6+4*8]   [43 50]
    std::vector<float> A = {1, 2, 3, 4}, B = {5, 6, 7, 8}, want = {19, 22, 43, 50};
    EXPECT_TRUE(matmulOnGpu(A, B, 2, Kind::Naive) == want);
    EXPECT_TRUE(matmulOnGpu(A, B, 2, Kind::Tiled) == want);
}

TEST(identity_changes_nothing) {
    int N = 33;   // not a multiple of TILE on purpose
    std::vector<float> A(N * N), I(N * N, 0);
    for (int i = 0; i < N * N; i++) A[i] = (float)(i % 13);
    for (int i = 0; i < N; i++) I[i * N + i] = 1;
    EXPECT_TRUE(matmulOnGpu(A, I, N, Kind::Tiled) == A);
}

TEST(gpu_matches_cpu_on_random_100x100) {
    int N = 100;
    std::vector<float> A(N * N), B(N * N);
    for (int i = 0; i < N * N; i++) { A[i] = (i * 37 % 11) * 0.1f; B[i] = (i * 53 % 7) * 0.2f; }
    auto want = matmulCpu(A, B, N);
    auto naive = matmulOnGpu(A, B, N, Kind::Naive);
    auto tiled = matmulOnGpu(A, B, N, Kind::Tiled);
    for (int i = 0; i < N * N; i++) {
        EXPECT_NEAR(naive[i], want[i], 1e-3);
        EXPECT_NEAR(tiled[i], want[i], 1e-3);
    }
}
```

Three levels, deliberately:
1. a 2x2 case you can check by hand on paper,
2. an algebraic property (`A × I = A`) at a size that is **not** a multiple of
   the tile, so the edge handling is exercised,
3. agreement with a plain triple-loop CPU implementation.

Note `EXPECT_NEAR`, not `EXPECT_EQ`, for the random case: floating point addition
is not associative, so the GPU's different summation order gives a different
last bit. Exact equality works for the small integral cases and would be flaky
for the rest.

## Run it

From the repository root:

```
ctest --test-dir build -C Release -R 08 --output-on-failure
./build/08-matmul
```

```
1024x1024 matrices, 2.1 GFLOP of work
naive  :   2.813 ms     763.5 GFLOP/s
tiled  :   2.173 ms     988.2 GFLOP/s
cuBLAS :   0.370 ms    5809.3 GFLOP/s
PASS
```

(Measured on an RTX 3070 Laptop. Your numbers will differ; what should hold on
any GPU is that tiled is faster for identical arithmetic. The gap here is only
1.3x because at N=1024 the naive version's re-reads largely hit in the L2 cache;
the advantage of tiling grows with N.)

## Try it yourself

1. Delete the **second** `__syncthreads()` and run the tests repeatedly. The
   2x2 test cannot fail (it has only one tile); the larger ones *may* start
   failing now and then, or may keep passing on your GPU. That uncertainty is
   the race described above.
2. Change `TILE` from 16 to 8 and to 32 and re-time. (32x32 = 1024 threads is
   the maximum block size, and the shared arrays grow as TILE².)
3. Time `matmulCpu` from `kernels.cuh` on a 1024x1024 matrix for the honest
   CPU-versus-GPU comparison: expect it to be dozens to hundreds of times
   slower than the GPU kernels.

## Reality check

Then stop writing your own. NVIDIA's cuBLAS library (it ships with the
toolkit) has a matrix multiply, `cublasSgemm`, built from much larger tiles per
block, several outputs per thread kept in registers, loads overlapped with
compute, and per-architecture hand tuning. The demo times it on the same
matrices:

<!-- snippet: main.cu#cublas -->
```cpp
        // cuBLAS is column-major; our matrices are row-major. Swapping A and B
        // makes cuBLAS compute C^T = B^T x A^T in its order = C = A x B in ours.
        const float alpha = 1.0f, beta = 0.0f;   // C = alpha * (A x B) + beta * C
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                 N, N, N,         // the sizes: m, n, k
                                 &alpha,
                                 d_B, N,          // B first...
                                 d_A, N,          // ...then A
                                 &beta,
                                 d_C, N));
```

The one surprise is the argument order. cuBLAS comes from Fortran and stores
matrices **column by column**; ours are stored row by row. A row-major matrix
read as column-major is its transpose, so asking cuBLAS for `Bᵀ × Aᵀ` produces
`(A × B)ᵀ` in its order, which is exactly `A × B` in ours. No data is moved.

| kernel | GFLOP/s, RTX 3070 Laptop, N=1024 |
|---|---|
| naive (yours) | 764 |
| tiled (yours) | 988 |
| cuBLAS SGEMM | 5,600-6,200 (three runs) |
| the chip's FP32 peak | 13,200-16,600 |

The peak is 5,120 CUDA cores x 2 FLOP per fused multiply-add x the 1.29-1.62 GHz
boost clock, which depends on the laptop's power limit
([NVIDIA's spec page](https://www.nvidia.com/en-us/geforce/laptops/compare/30-series/)).
cuBLAS is about 6x your tiled kernel here, and still well under the chip's
peak. Change `N` to 4096 in `main.cu` and see how close it gets with more work
per launch. Tensor Cores (TF32, FP16) go faster still, at reduced precision; plain SGEMM
does not use them unless you opt in.

The point of writing the kernel by hand is to understand *why* the library is
fast, so you can tell when your own kernel is leaving performance on the table.

Next: [chapter 09 — PTX, the GPU's assembly](../09-ptx-assembly/README.md)
