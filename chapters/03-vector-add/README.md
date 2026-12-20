# Chapter 03 — Your first real computation

**Goal:** `c[i] = a[i] + b[i]` for a million elements, one thread per element.

## The 5 steps every GPU program has

```
   CPU memory                                        GPU memory
   ──────────                                        ──────────
   h_a, h_b  ──┐
               │  1. cudaMalloc  ───────────────────▶ d_a, d_b, d_c allocated
               └─ 2. cudaMemcpy HostToDevice ───────▶ d_a, d_b filled
                                                          │
                  3. add<<<blocks, threads>>>          one thread
                                                       per element
                                                          │
   h_c    ◀──── 4. cudaMemcpy DeviceToHost ───────────  d_c
                  5. cudaFree    ───────────────────▶ (released)
```

The naming convention everybody uses: `h_` for host (CPU) pointers, `d_` for
device (GPU) pointers. Mixing them up is the number one beginner crash:
dereferencing a `d_` pointer on the CPU is a segfault, and the compiler will
not stop you.

## The kernel

<!-- snippet: kernels.cuh#kernel -->
```cpp
__global__ void add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {             // the last block may have spare threads: guard!
        c[i] = a[i] + b[i];
    }
}
```

The guard is not optional. With `n = 1000` and 256 threads per block you launch
4 blocks = 1024 threads, so 24 threads have no element to work on. Without
`if (i < n)` they write past the end of the array, which may *look* fine and
corrupt something else.

## The host side

<!-- snippet: kernels.cuh#host -->
```cpp
std::vector<float> addOnGpu(const std::vector<float>& a, const std::vector<float>& b) {
    int n = (int)a.size();
    size_t bytes = n * sizeof(float);

    // 1. allocate on the GPU
    float *d_a, *d_b, *d_c;
    CHECK(cudaMalloc(&d_a, bytes));
    CHECK(cudaMalloc(&d_b, bytes));
    CHECK(cudaMalloc(&d_c, bytes));

    // 2. copy inputs CPU -> GPU
    CHECK(cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice));

    // 3. launch enough blocks of 256 threads to cover n ("divide, round up")
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    add<<<blocks, threads>>>(d_a, d_b, d_c, n);
    CHECK(cudaGetLastError());

    // 4. copy result GPU -> CPU (this also waits for the kernel)
    std::vector<float> c(n);
    CHECK(cudaMemcpy(c.data(), d_c, bytes, cudaMemcpyDeviceToHost));

    // 5. free GPU memory
    CHECK(cudaFree(d_a)); CHECK(cudaFree(d_b)); CHECK(cudaFree(d_c));
    return c;
}
```

"Divide and round up" — `(n + threads - 1) / threads` — appears in every CUDA
program ever written. For `n = 1000`, `threads = 256`: `(1000 + 255) / 256 = 4`.

## The tests

<!-- snippet: test.cu#tests -->
```cpp
TEST(adds_small_arrays) {
    auto c = addOnGpu({1, 2, 3}, {10, 20, 30});
    EXPECT_EQ(c[0], 11.0f);
    EXPECT_EQ(c[1], 22.0f);
    EXPECT_EQ(c[2], 33.0f);
}

TEST(size_not_multiple_of_block_size) {
    // 1000 is not a multiple of 256: the `if (i < n)` guard matters here
    std::vector<float> a(1000, 1.0f), b(1000, 2.0f);
    auto c = addOnGpu(a, b);
    EXPECT_EQ(c.size(), (size_t)1000);
    for (float x : c) EXPECT_EQ(x, 3.0f);
}

TEST(one_million_elements) {
    int n = 1 << 20;
    std::vector<float> a(n), b(n);
    for (int i = 0; i < n; i++) { a[i] = (float)i; b[i] = 2.0f * i; }
    auto c = addOnGpu(a, b);
    int bad = 0;
    for (int i = 0; i < n; i++) if (c[i] != 3.0f * i) bad++;
    EXPECT_EQ(bad, 0);
}
```

The middle test is the interesting one: it is exactly the case the `if (i < n)`
guard exists for.

## Run it

From the repository root:

```
ctest --test-dir build -C Release -R 03 --output-on-failure
```

`./build/03-vector-add` prints:

```
1048576 elements, 4096 blocks of 256 threads
c[12345] = 37035 (expected 37035)
PASS
```

## Try it yourself

1. Remove `if (i < n)` and run the 1000-element test. Does it still pass?
   Run it ten times. (Chapter 04 introduces `compute-sanitizer`, which ships
   with the CUDA toolkit and catches this kind of bug reliably.)
2. Change 256 to 1, then to 1024. Does the result change? (It should not.
   Whether the *time* changes is chapter 05's question.)
3. Comment out the copy of `b` into `d_b` and see what `c` contains.
   `cudaMalloc` does **not** promise you zeroed memory: you may get zeros, or
   leftovers from earlier in your own program. Never rely on either.
   (`cudaMemset(d_b, 0, bytes)` is how you zero it.)

Next: [chapter 04 — error checking](../04-error-checking/README.md)
