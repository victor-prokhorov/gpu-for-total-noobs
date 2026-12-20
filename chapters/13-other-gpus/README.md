# Chapter 13 — The other GPUs: AMD, and how China writes GPU code

**Goal:** see that chapters 01-08 transfer, and learn each vendor's dialect.

> **Status of this chapter.** The HIP file here is a mechanical port of chapter
> 03 and is written to compile with `hipcc`, but **it has not been run** — none
> of this hardware is available to this repository's CI or to its author. The
> non-NVIDIA sections are a sourced reading guide, with a link to each vendor's
> own documentation, not tested code. Everything in chapters 01-12 *is* tested.

## The pattern every vendor repeats

```
   ┌─────────────────────────────────────────────────────────────┐
   │ 1. mark a function as "runs on the accelerator"             │
   │ 2. launch it as a grid of blocks of threads                 │
   │ 3. each thread works out its own index                      │
   │ 4. allocate device memory, copy in, run, copy out, free     │
   │ 5. a fast on-chip scratchpad you manage by hand             │
   └─────────────────────────────────────────────────────────────┘
      CUDA, HIP, MUSA and SYCL spell this almost identically.
      Ascend C and BANG C change steps 1-3 substantially.
```

---

## AMD: HIP — the same program, renamed

HIP is AMD's CUDA. Deliberately so: the API is a near one-to-one rename, and
AMD ships `hipify-perl` / `hipify-clang` to do the renaming automatically.
`hipcc` compiles for AMD GPUs *and* for NVIDIA ones (calling `nvcc` underneath),
so one source file covers both.

| CUDA | HIP |
|---|---|
| `cudaMalloc` | `hipMalloc` |
| `cudaMemcpyHostToDevice` | `hipMemcpyHostToDevice` |
| `cudaDeviceSynchronize` | `hipDeviceSynchronize` |
| `__global__`, `__shared__`, `__syncthreads()` | identical |
| `kernel<<<b, t>>>(...)` | identical (or `hipLaunchKernelGGL(kernel, b, t, 0, 0, ...)`) |
| warp = 32 threads | **wavefront = 64** on CDNA; 32 on RDNA |
| `nvcc -arch=sm_86` | `hipcc --offload-arch=gfx90a` |

That last row is the one that bites: a reduction tuned for 32-wide warps is
wrong-shaped for a 64-wide wavefront.

The port of chapter 03 is in [`vector_add.hip.cpp`](vector_add.hip.cpp) — open it
next to `chapters/03-vector-add/kernels.cuh` and diff them in your head. On a
ROCm machine:

```
hipcc vector_add.hip.cpp -o vector_add && ./vector_add
```

Docs: [HIP programming model](https://rocm.docs.amd.com/projects/HIP/en/latest/programming_guide.html),
[porting guide](https://rocmdocs.amd.com/projects/HIP/en/latest/how-to/hip_porting_guide.html).

---

## Chinese accelerators

Export controls have made domestic accelerators a major effort in China, and
they have split into two camps: **copy CUDA's surface** so existing code ports,
or **expose a different architecture** and accept a new programming model.

### Camp 1 — CUDA-shaped

**Moore Threads — MUSA.** The closest thing to a CUDA clone. Source files are
`.mu`, the compiler driver is `mcc` (a Clang/LLVM 14 driver), the runtime is
`libmusart`, and the API is `musaMalloc`/`musaMemcpy`/`__global__`/`<<<>>>` with
`cuda` → `musa`. The SDK includes **Musify**, a porting tool for existing CUDA
code. A compile looks like:

```
mcc axpy.mu -lmusart -L/usr/local/musa/lib -O2 -o axpy
```

Sources: [mcc user manual](https://docs.mthreads.com/musa-sdk/version-3.1.0/api/mcc_um)
(`.mu` = "a MUSA source file, containing host code and device functions"; `mcc`
accepts `.cu` with `-mtgpu`),
[runtime API guide](https://docs.mthreads.com/musa-sdk/musa-sdk-doc-online/programming_guide/api_guides/runtime_api_guide),
and [Tom's Hardware, 14 Apr 2025](https://www.tomshardware.com/pc-components/gpus/chinas-moore-threads-polishes-homegrown-cuda-alternative-musa-supports-porting-cuda-code-using-musify-toolkit)
on Musify.

**Hygon — DCU + DTK.** Hygon's "deep computing units" are programmed through
**DTK (DCU ToolKit)**, which is a ROCm/HIP derivative: `hipcc`, `hipMalloc`,
HIP kernels. If you know HIP you know DTK. PaddlePaddle and PyTorch have DCU
builds. See PaddlePaddle's
[DCU installation page](https://paddlepaddle.github.io/PaddleX/3.3/other_devices_support/paddlepaddle_install_DCU.html).

**MetaX — MXMACA.** Also CUDA-shaped; the company publishes
[`maca-samples`](https://gitee.com/metax-maca/maca-samples) on Gitee, which is
the best place to read real code.

The honest summary for this camp: if your program is chapters 01-08, a rename
and a recompile gets you a long way. What does *not* port is anything tuned to
NVIDIA's specific warp size, shared-memory bank count, or Tensor Core
instructions, and anything that leans on cuBLAS/cuDNN behaviour.

### Camp 2 — a different model

**Huawei — Ascend C (CANN).** Ascend NPUs are not **SIMT** machines — SIMT
("single instruction, multiple threads") being NVIDIA's model from chapters
01-08: one program, thousands of threads, each working out its own index. Here
there is no grid of scalar threads indexing an array; there are a few dozen
**AI Cores**, each with vector and matrix units and explicit on-chip buffers,
and you write a *pipeline*.
A kernel is `extern "C" __global__ __aicore__ void ...`, and the canonical
structure of the official Add sample is a class with `Init` / `Process` and three
stages — `CopyIn`, `Compute`, `CopyOut` — that move data global → local queue →
compute → back, with double buffering across tiles (while one tile is being
computed, the next is already being fetched). Launch is
`kernel<<<blockDim, nullptr, stream>>>(...)`, where `blockDim` means *AI cores*,
not threads.

Mental translation from chapter 03: instead of "one thread per element with a
bounds check", it is "split the array into tiles, and for each tile: DMA it in,
run a vector `Add` on the whole tile, DMA it out", which is much closer to how
you would write for a DSP.

Sources: [Customizing the Add Operator](https://www.hiascend.com/document/detail/en/canncommercial/latest/opdevg/Ascendcopdevg/atlas_ascendc_map_10_0006.html),
[Kernel Function](https://www.hiascend.com/document/detail/en/canncommercial/850/opdevg/Ascendcopdevg/atlas_ascendc_10_0014.html),
and the Apache-2.0 sample
[`add_custom.cpp`](https://gitee.com/ascend/samples/blob/8.0.RC3/operator/AddCustomSample/KernelLaunch/AddKernelInvocationNeo/add_custom.cpp)
(8 cores, 8 tiles per core, 2 buffers per queue).

**Cambricon — BANG C.** MLU accelerators, compiler `cncc`, sources `.mlu`,
runtime `cnrt` (`cnrtMalloc`, `cnrtInvokeKernel`). Kernels are marked
`__mlu_entry__`; on-chip buffers are declared `__nram__`; you move data yourself
with `__memcpy(..., GDRAM2NRAM)` and `NRAM2GDRAM` — explicit **DMA**, a copy
engine shifting a block of memory while the cores do something else; the work split uses
`taskId`/`taskDim` (`for (int i = taskId; i < m; i += taskDim)`); and the
arithmetic is whole-buffer intrinsics such as
`__bang_add(out, a, b, SEG)` rather than per-element statements.

Again: explicit block copies plus whole-buffer vector operations, not a grid of
indexing threads. Source:
[Cambricon BANG C material on the vendor forum](https://forum.cambricon.com/uploadfile/user/file/20220225/1645760884854539.pdf).

### What this means for you

- **If you only have an NVIDIA GPU** (chapters 01-12): nothing here changes your
  day. Read it so that "CUDA" and "GPU programming" don't fuse in your head.
- The ideas that transfer everywhere are the ones in chapters 02, 05 and 07:
  index arithmetic, arithmetic intensity, and an explicit memory hierarchy you
  manage by hand. Those outlive any vendor's API.
- The vendor-neutral escape hatches are **wgpu / Vulkan compute** (chapter 12),
  **SYCL** (a Khronos standard; Intel's oneAPI DPC++ and the independent
  AdaptiveCpp both target NVIDIA and AMD GPUs too), and
  **OpenCL**, which is old and awkward but runs on almost everything.
- For AI specifically, most of this is handled a level up: PyTorch has backends
  for ROCm, MUSA (`torch_musa`), Ascend (`torch_npu`) and DCU, so model code
  often moves with a device-string change and no kernel work at all.

Back to: [the course index](../../README.md)
