# Chapter 06 — 2D grids: processing an image

**Goal:** invert a 640x480 image, one thread per pixel, with a 2D launch.

## dim3

Blocks and grids can be 2D or 3D. Nothing new happens in the hardware — it is
pure convenience for data that is naturally 2D (images, matrices) or 3D
(volumes, simulations).

```
   dim3 threads(16, 16);        // one block: 256 threads arranged 16 x 16
   dim3 blocks(40, 30);         // 1200 blocks arranged 40 x 30
   invert<<<blocks, threads>>>(...);     // 307,200 threads = one per pixel

   image 640 x 480                  one block = 16 x 16 threads,
                                    covering 16 x 16 pixels
   ┌──────┬──────┬─────┬──────┐        ┌──────────────────┐
   │ b0,0 │ b1,0 │ ... │b39,0 │        │ t0,0  ...   t15,0│
   ├──────┼──────┼─────┼──────┤        │   .           .  │
   │ b0,1 │ b1,1 │     │      │        │   .           .  │
   ├──────┼──────┼─────┼──────┤        │ t0,15 ...  t15,15│
   │ ...  │      │     │      │        └──────────────────┘
   ├──────┼──────┼─────┼──────┤
   │b0,29 │      │     │b39,29│
   └──────┴──────┴─────┴──────┘
```

## The kernel

<!-- snippet: kernels.cuh#kernel -->
```cpp
__global__ void invert(unsigned char* img, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;   // column
    int y = blockIdx.y * blockDim.y + threadIdx.y;   // row
    if (x < width && y < height) {
        int i = y * width + x;                       // 2D -> 1D
        img[i] = 255 - img[i];
    }
}
```

**Memory is still one-dimensional.** `dim3` only changes how threads are
numbered; the image is one flat array, and you index it with
`i = y * width + x`. Getting this backwards (`x * height + y`) is the classic
bug: the image comes out transposed, or garbled if it isn't square.

### Why `x` from `.x` and not the other way round

A warp is cut from the block in `threadIdx.x`-first order: thread
`(tx, ty)` is number `ty * 16 + tx` in a 16x16 block, so one warp of 32 is
`tx = 0..15` on two consecutive rows `ty`. Because `x` comes from `threadIdx.x`
and indexes the *column*, each warp reads two runs of 16 neighbouring bytes, and
the hardware merges each run into one wide memory transaction. This is called
**coalescing**.

```
   x from threadIdx.x (as written)        x from threadIdx.y (swapped)
   one warp touches:                      one warp touches:

   row y   ████████████████  16 bytes     row y    ██
   row y+1 ████████████████  16 bytes     row y+1  ██
                                          ...       ..   16 rows,
   = 2 memory transactions                row y+15 ██    2 bytes each
                                          = 16 memory transactions
```

On a large, memory-bound kernel the right-hand pattern is several times slower.
On this 640x480 image you will struggle to see it: the whole image fits in the
GPU's cache and the kernel takes microseconds.

## The host side

<!-- snippet: kernels.cuh#host -->
```cpp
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
```

## The tests

<!-- snippet: test.cu#tests -->
```cpp
TEST(black_becomes_white) {
    auto out = invertOnGpu({0, 0, 0, 0}, 2, 2);
    for (auto p : out) EXPECT_EQ(p, 255);
}

TEST(pixel_at_x_y_is_the_right_one) {
    // 3 wide, 2 tall. Only pixel (x=2, y=1) is 10.
    std::vector<unsigned char> img(6, 0);
    img[1 * 3 + 2] = 10;
    auto out = invertOnGpu(img, 3, 2);
    EXPECT_EQ(out[5], 245);
    EXPECT_EQ(out[0], 255);
}

TEST(odd_size_not_multiple_of_16) {
    int w = 37, h = 23;   // edges: some threads fall outside and must do nothing
    std::vector<unsigned char> img(w * h);
    for (int i = 0; i < w * h; i++) img[i] = (unsigned char)i;
    auto out = invertOnGpu(img, w, h);
    for (int i = 0; i < w * h; i++) EXPECT_EQ(out[i], (unsigned char)(255 - img[i]));
}
```

The 37x23 test matters: neither dimension divides by 16, so threads fall off
both the right edge and the bottom edge, and both guards are exercised.

## Run it

From the repository root:

```
ctest --test-dir build -C Release -R 06 --output-on-failure
./build/06-2d-image        # writes before.pgm and after.pgm
```

The demo prints:

```
grid of 40x30 blocks, each 16x16 threads
wrote before.pgm and after.pgm
PASS
```

The two images are written **into whatever directory you ran the program from**
(so the repository root if you ran the command above; `build/` when CTest runs
it). PGM is the simplest image format there is: a short text header, then one
byte per pixel. Open the files in GIMP, IrfanView, or VS Code with a PBM/PGM
extension.

## Try it yourself

1. Replace the invert with a brightness change, a threshold, or a flip
   (`out[y * w + (w - 1 - x)] = in[y * w + x]` — note you need two buffers).
2. Write a 3x3 blur. Each thread reads 9 pixels; the block's threads read each
   pixel 9 times over. Chapter 07's shared memory is the fix.
3. Swap `threadIdx.x` and `threadIdx.y` in the kernel's first two lines (the
   block is square, so every pixel is still covered and the answer is the same).
   Time both versions with chapter 05's events, on an image of at least
   8192x8192, to see coalescing in numbers.

Next: [chapter 07 — threads working together](../07-reduction/README.md)
