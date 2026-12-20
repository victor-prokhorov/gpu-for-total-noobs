# Chapter 09 — PTX: the GPU's "assembly"

**Goal:** write a kernel in NVIDIA's assembly language, by hand, and run it.

## Two levels of "assembly"

```
   your .cu  ──nvcc──▶  PTX  ──driver/ptxas──▶  SASS  ──▶ the actual GPU
               ▲         │          ▲             │
               │    virtual ISA,    │       real machine code,
               │    stable, text,   │       per-architecture, binary,
               │    forward-        │       NOT documented, NOT writable
               │    compatible      │
         what this chapter writes   └─ what `cuobjdump -sass` shows you
```

("ISA" = instruction set architecture: the list of instructions a processor
understands.)

- **PTX** (Parallel Thread eXecution) is a *virtual* instruction set. It is
  documented, textual, stable across GPU generations, and the thing you can
  actually write. Infinite virtual registers, no instruction scheduling.
- **SASS** is the real machine code for one specific chip. You can read it
  (`cuobjdump -sass`, `nvdisasm`) but NVIDIA does not document or support
  writing it. Even hand-tuned libraries go through PTX or a patched assembler.

A program built by `nvcc` carries a *fatbinary*: SASS for each architecture
it was built for, plus (by default) the PTX. When you run on a newer GPU with no
matching SASS, the driver compiles the embedded PTX right then, as the program
loads — *just in time*. That is why the PTX gets shipped alongside the SASS.

## The hand-written kernel

The same `c[i] = a[i] + b[i]`, in PTX:

<!-- snippet: add.ptx#all -->
```asm
.version 7.0            // PTX language version
.target sm_52           // minimum GPU generation (Maxwell); runs on anything newer
.address_size 64

.visible .entry add(    // .entry = a kernel (__global__ in CUDA C)
    .param .u64 a,      // float* a   (pointers are just 64-bit numbers)
    .param .u64 b,      // float* b
    .param .u64 c,      // float* c
    .param .u32 n       // int n
)
{
    .reg .pred  %p;          // a 1-bit predicate register (true/false)
    .reg .b32   %r<5>;       // %r0 .. %r4   : 32-bit integer registers
    .reg .f32   %f<4>;       // %f0 .. %f3   : 32-bit float registers
    .reg .b64   %rd<8>;      // %rd0 .. %rd7 : 64-bit registers for addresses

    // i = blockIdx.x * blockDim.x + threadIdx.x
    mov.u32         %r1, %ctaid.x;          // blockIdx.x  ("cooperative thread array" id)
    mov.u32         %r2, %ntid.x;           // blockDim.x  ("number of threads")
    mov.u32         %r3, %tid.x;            // threadIdx.x
    mad.lo.s32      %r4, %r1, %r2, %r3;     // r4 = r1 * r2 + r3   -> i

    // if (i >= n) return;
    ld.param.u32    %r0, [n];
    setp.ge.s32     %p, %r4, %r0;           // p = (i >= n)
    @%p bra         DONE;                   // branch only if p is true

    // turn the pointer params into global-memory addresses
    ld.param.u64    %rd1, [a];
    ld.param.u64    %rd2, [b];
    ld.param.u64    %rd3, [c];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;
    cvta.to.global.u64 %rd3, %rd3;

    // byte offset = i * sizeof(float)
    mul.wide.s32    %rd4, %r4, 4;
    add.s64         %rd5, %rd1, %rd4;       // &a[i]
    add.s64         %rd6, %rd2, %rd4;       // &b[i]
    add.s64         %rd7, %rd3, %rd4;       // &c[i]

    ld.global.f32   %f1, [%rd5];            // f1 = a[i]
    ld.global.f32   %f2, [%rd6];            // f2 = b[i]
    add.f32         %f3, %f1, %f2;          // f3 = f1 + f2
    st.global.f32   [%rd7], %f3;            // c[i] = f3

DONE:
    ret;
}
```

Read the whole annotated file: [`add.ptx`](add.ptx).

### The dialect in 2 minutes

| PTX | meaning |
|---|---|
| `.visible .entry add(...)` | `extern "C" __global__ void add(...)` |
| `.reg .f32 %f<4>;` | declare virtual registers `%f0..%f3` (as many as you like) |
| `%tid.x`, `%ntid.x`, `%ctaid.x` | `threadIdx.x`, `blockDim.x`, `blockIdx.x` |
| `mad.lo.s32 %r4, %r1, %r2, %r3` | `r4 = r1 * r2 + r3`, keeping the low 32 bits |
| `setp.ge.s32 %p, %r4, %r0` | `p = (r4 >= r0)`, into a 1-bit predicate register |
| `@%p bra DONE;` | branch **if** `%p` |
| `cvta.to.global.u64` | convert a generic address to a global-space address |
| `ld.global.f32` / `st.global.f32` | load / store 4 bytes from global memory |

"CTA" = cooperative thread array = a block. `%ctaid` is the block index.

## Loading PTX at runtime

`kernel<<<...>>>` only works for kernels compiled into the program. To load a
`.ptx` file while the program runs, you use the **driver API** (`cu*`
functions) instead of the runtime API (`cuda*`). Same hardware, lower level.
Two build-system details that the code depends on:

- it needs `#include <cuda.h>` and must link the driver library — in CMake
  `target_link_libraries(... CUDA::cuda_driver)`, by hand `-lcuda`. This is the
  only chapter in the course that needs it (`CMakeLists.txt` passes it for 09
  alone);
- the path to `add.ptx` comes from `-DCHAPTER_DIR=...`, which the CMake file
  injects, so the program can find the file wherever the build happens to run.

<!-- snippet: kernels.cuh#load -->
```cpp
// Load PTX text, let the driver JIT-compile it for this GPU, find the kernel.
CUfunction loadPtxKernel(const std::string& ptx, const char* name) {
    CHECK(cudaFree(0));                        // make sure a GPU context exists
    CUmodule module;
    CU_CHECK(cuModuleLoadData(&module, ptx.c_str()));   // PTX -> SASS happens here
    CUfunction fn;
    CU_CHECK(cuModuleGetFunction(&fn, module, name));
    return fn;
}
```

And the launch, which is `<<<blocks, threads>>>` written out longhand:

<!-- snippet: kernels.cuh#launch -->
```cpp
std::vector<float> addWithPtx(CUfunction add, const std::vector<float>& a,
                              const std::vector<float>& b) {
    int n = (int)a.size();
    size_t bytes = n * sizeof(float);
    float *d_a, *d_b, *d_c;
    CHECK(cudaMalloc(&d_a, bytes)); CHECK(cudaMalloc(&d_b, bytes)); CHECK(cudaMalloc(&d_c, bytes));
    CHECK(cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice));

    // add<<<blocks, 256>>>(d_a, d_b, d_c, n) written out by hand:
    void* args[] = {&d_a, &d_b, &d_c, &n};     // pointers to each parameter
    int blocks = (n + 255) / 256;
    CU_CHECK(cuLaunchKernel(add,
                            blocks, 1, 1,      // grid  (x, y, z)
                            256, 1, 1,         // block (x, y, z)
                            0, nullptr,        // shared memory bytes, stream
                            args, nullptr));
    CHECK(cudaDeviceSynchronize());

    std::vector<float> c(n);
    CHECK(cudaMemcpy(c.data(), d_c, bytes, cudaMemcpyDeviceToHost));
    CHECK(cudaFree(d_a)); CHECK(cudaFree(d_b)); CHECK(cudaFree(d_c));
    return c;
}
```

Note how `<<<b, t>>>` was always just sugar for a grid/block triple plus an
array of argument pointers.

## The tests

<!-- snippet: test.cu#tests -->
```cpp
TEST(ptx_file_is_found) {
    EXPECT_TRUE(addPtxSource().find(".entry add") != std::string::npos);
}

TEST(hand_written_ptx_adds) {
    CUfunction add = loadPtxKernel(addPtxSource(), "add");
    auto c = addWithPtx(add, {1, 2, 3}, {10, 20, 30});
    EXPECT_EQ(c[0], 11.0f); EXPECT_EQ(c[1], 22.0f); EXPECT_EQ(c[2], 33.0f);
}

TEST(bounds_check_in_ptx_works) {
    // 1000 elements -> 4 blocks of 256 = 1024 threads; 24 must branch to DONE
    CUfunction add = loadPtxKernel(addPtxSource(), "add");
    std::vector<float> a(1000, 1), b(1000, 2);
    auto c = addWithPtx(add, a, b);
    for (float x : c) EXPECT_EQ(x, 3.0f);
}
```

## Looking at what the compiler does

You will read PTX far more often than you write it. Both of these work on any
machine with the CUDA toolkit, **no GPU required**:

```
nvcc -ptx   -arch=sm_86 your_kernel.cu -o your_kernel.ptx   # see the PTX
nvcc -cubin -arch=sm_86 your_kernel.cu -o your_kernel.cubin
cuobjdump -sass your_kernel.cubin                           # see the real SASS
ptxas -arch=sm_86 -v your_kernel.ptx -o /dev/null           # registers + spills
```

(On Windows, write `-o NUL` instead of `-o /dev/null`.)

`ptxas -v` is the one that pays off: it prints registers per thread and whether
anything **spilled** to local memory. Spills are a common, invisible cause of a
kernel being mysteriously slow. [Compiler Explorer](https://godbolt.org) does
all of this in a browser.

## Inline PTX: the practical middle ground

You almost never write a whole kernel in PTX. You write CUDA C and drop into PTX
for the one instruction the compiler won't emit:

```cpp
__device__ float fast_rcp(float x) {
    float r;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    //   └─ the PTX           │       │        └─ inputs, after the 2nd colon
    //   %0 = first operand   │       └─ outputs, after the 1st colon
    //   %1 = second operand  │          "=f" : written by the instruction,
    //   (numbered in the     │                 in a 32-bit float register
    //    order declared)     └─ "f"  : read, 32-bit float register
    return r;
}
```

(The constraint letters are the same idea as GCC's inline assembly: `f` = 32-bit
float register, `r` = 32-bit integer, `l` = 64-bit, `=` = written not read.)

Real uses: `cp.async` for overlapping loads with compute, `mma.sync` /
`wgmma` for Tensor Cores, `prefetch`, cache-control hints like
`ld.global.nc`. Most high-performance CUDA libraries are CUDA C with a handful
of inline-PTX intrinsics at the core.

## Run it

From the repository root:

```
ctest --test-dir build -C Release -R 09 --output-on-failure
./build/09-ptx-assembly
```

```
Loaded 2193 bytes of PTX from .../chapters/09-ptx-assembly/add.ptx
c[777] = 777.5 (expected 777.5)
PASS
```

On Windows the link step prints `LNK4098: defaultlib 'LIBCMT' conflicts with use
of other libs`. That comes from mixing the driver import library with the
toolkit's runtime; it is harmless here.

## Reference

[PTX ISA documentation](https://docs.nvidia.com/cuda/parallel-thread-execution/)
— long, but it is a reference, not a book. Look up an instruction when you need
one.

Next: [chapter 10 — Rust on the GPU](../10-rust-cudarc/README.md)
