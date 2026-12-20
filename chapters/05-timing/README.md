# Chapter 05 — Is the GPU actually faster?

**Goal:** measure instead of guessing, and learn the one number that decides it.

## Measure the GPU with GPU events, not a CPU clock

A CPU timer around a kernel launch measures *how long it took to ask*, not how
long the work took, because the launch returns immediately. `cudaEvent_t` is a
marker the GPU records in its own queue:

<!-- snippet: kernels.cuh#timed -->
```cpp
// Same 5 steps as chapter 03, with a GPU stopwatch (cudaEvent) between them.
Timings addTimed(const float* h_a, const float* h_b, float* h_c, int n) {
    size_t bytes = n * sizeof(float);
    float *d_a, *d_b, *d_c;
    CHECK(cudaMalloc(&d_a, bytes)); CHECK(cudaMalloc(&d_b, bytes)); CHECK(cudaMalloc(&d_c, bytes));

    cudaEvent_t t0, t1, t2, t3;
    CHECK(cudaEventCreate(&t0)); CHECK(cudaEventCreate(&t1));
    CHECK(cudaEventCreate(&t2)); CHECK(cudaEventCreate(&t3));

    CHECK(cudaEventRecord(t0));
    CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaEventRecord(t1));
    add<<<(n + 255) / 256, 256>>>(d_a, d_b, d_c, n);
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(t2));
    CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));
    CHECK(cudaEventRecord(t3));
    CHECK(cudaEventSynchronize(t3));          // wait until the last event happened

    Timings t;
    CHECK(cudaEventElapsedTime(&t.copyIn, t0, t1));
    CHECK(cudaEventElapsedTime(&t.kernel, t1, t2));
    CHECK(cudaEventElapsedTime(&t.copyOut, t2, t3));

    cudaEventDestroy(t0); cudaEventDestroy(t1); cudaEventDestroy(t2); cudaEventDestroy(t3);
    CHECK(cudaFree(d_a)); CHECK(cudaFree(d_b)); CHECK(cudaFree(d_c));
    return t;
}
```

Always do one **warm-up** launch first. The very first CUDA call in a process
initialises the driver and creates a *context* (the GPU-side state of your
process), and the first launch of each kernel loads its code onto the GPU. If
the binary holds no machine code for your exact GPU, that is also when the
driver compiles it *just in time* (chapter 09). Together that is tens to
hundreds of milliseconds that have nothing to do with your code. `main.cu` does it like
this, and this is why the snippet above has no warm-up of its own:

<!-- snippet: main.cu#warmup -->
```cpp
    addTimed(a.data(), b.data(), c.data(), 1024);   // warm-up: pays the one-time setup cost
    Timings t = addTimed(a.data(), b.data(), c.data(), n);   // the measurement
```

## What you will see

Measured on an RTX 3070 Laptop, 16M floats (64 MB per array):

```
   CPU loop     ████████████████                      14.3 ms
   copy in      ███████████████████████               21.0 ms  (2 x 64 MB over PCIe)
   kernel       ▌                                      0.7 ms  ← the compute
   copy out     ████████████                          10.6 ms
                └────────────────────────────────────┘
                 the GPU "wins" only if you ignore the copies
```

The kernel is ~21x faster than the CPU. The whole operation is not. For
`c = a + b` the GPU reads 8 bytes and writes 4 to do **one** addition, so it is
entirely limited by memory bandwidth — and **PCIe**, the slot the graphics card
plugs into and the only road between CPU memory and GPU memory, is 10-30x slower
than the GPU's own memory.

## Arithmetic intensity: the number that decides everything

```
                     FLOPs performed
   intensity  =  ─────────────────────
                   bytes moved

   vector add    0.08 FLOP/byte   ← hopeless, bandwidth-bound
                                     (1 add per 12 bytes: read a, read b, write c)
   matrix mul    ~N/6 FLOP/byte   ← great, compute-bound (chapter 08)
   neural nets   high             ← why AI runs on GPUs
```

The practical rule that follows: **keep data on the GPU**. Copy once, run many
kernels, copy the answer back. A pipeline of 20 kernels pays the PCIe cost once.

When you must copy, copy from **pinned** memory. A normal `std::vector` lives in
*pageable* memory, which the OS may move around, so the driver first copies it
into a pinned staging buffer and only then across PCIe. Allocating the host
array with `cudaMallocHost` instead of `new`/`std::vector` skips that hop and
typically makes the copies markedly faster. The copy-in figure above (128 MB in
21 ms, about 6 GB/s) is pageable memory; measure the difference yourself.

## Bandwidth as a sanity check

The demo prints GB/s, computed like this:

<!-- snippet: main.cu#bandwidth -->
```cpp
    // 3 arrays touched: a and b read, c written
    double gbps = 3.0 * n * sizeof(float) / (t.kernel / 1e3) / 1e9;
```

The `3` is the three arrays: `a` and `b` are read, `c` is written — the same 12
bytes per addition as above.

The integration test prints GB/s. Compare it to your GPU's **memory bandwidth**, which is on the card's spec sheet
(`nvidia-smi -q -d MEMORY` shows capacity and usage, not bandwidth, so it is no
help here; `nvidia-smi --query-gpu=name --format=csv` gives you the exact name to
look up). If you are getting within
~70-80% of the peak on a kernel like this, the kernel is as good as it gets and
you should stop optimising it.

## The tests

<!-- snippet: test.cu#tests -->
```cpp
TEST(result_is_still_correct) {
    int n = 100000;
    std::vector<float> a(n, 1.5f), b(n, 2.5f), c(n);
    addTimed(a.data(), b.data(), c.data(), n);
    for (float x : c) EXPECT_EQ(x, 4.0f);
}

TEST(timings_are_positive_and_sane) {
    int n = 1 << 22;
    std::vector<float> a(n, 1), b(n, 1), c(n);
    Timings t = addTimed(a.data(), b.data(), c.data(), n);
    EXPECT_TRUE(t.copyIn > 0 && t.kernel > 0 && t.copyOut > 0);
    EXPECT_TRUE(t.copyIn + t.kernel + t.copyOut < 5000);   // well under 5 s
}
```

Note what is being tested: correctness always, and timing only loosely (positive,
not absurd). Asserting "the GPU is 10x faster" would be a flaky test on a laptop
with a shared GPU — this is why the chapter's *integration* test prints numbers
for you to read rather than asserting on them.

## Run it

From the repository root:

```
ctest --test-dir build -C Release -R 05 --output-on-failure
./build/05-timing          # read the actual numbers
```

The demo prints something in this shape (your numbers will differ a lot — that
is the point of running it):

```
CPU loop        :   14.344 ms
GPU copy in     :   21.026 ms
GPU kernel      :    0.680 ms   <- the actual compute (296 GB/s)
GPU copy out    :   10.624 ms
GPU total       :   32.331 ms
PASS
```

Read that again: the **kernel is 21x faster** than the CPU loop, and the
**whole operation is 2.3x slower**. On this machine the copies cost 31.6 ms to
save 13.7 ms of arithmetic. There is no clearer illustration of why the rule is
"keep the data on the GPU".

Next: [chapter 06 — 2D grids](../06-2d-image/README.md)
