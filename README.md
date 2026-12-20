# GPU for total noobs

A step-by-step course in GPU programming, built around worked examples you can
run on your own NVIDIA GPU. Every chapter is one small idea, one program, unit
tests, and an integration test. Nothing is assumed except that you can read C.

**Start here:** [chapter 01 — Hello from the GPU](chapters/01-hello-gpu/README.md)

Every number printed in these chapters was measured on an **RTX 3070 Laptop GPU
(8 GB, compute capability 8.6, 40 SMs)** with **CUDA 13.3** on Windows. Yours
will differ; the shape of the result should not.

## The chapters

| # | Chapter | The one new idea | Language |
|---|---------|------------------|----------|
| 01 | [Hello from the GPU](chapters/01-hello-gpu/README.md) | `__global__`, launch, synchronize | CUDA C++ |
| 02 | [Threads and blocks](chapters/02-threads-and-blocks/README.md) | `blockIdx * blockDim + threadIdx` | CUDA C++ |
| 03 | [Your first real computation](chapters/03-vector-add/README.md) | the 5 steps: malloc, copy, run, copy, free | CUDA C++ |
| 04 | [Error checking](chapters/04-error-checking/README.md) | CUDA fails silently; the `CHECK` macro | CUDA C++ |
| 05 | [Is the GPU actually faster?](chapters/05-timing/README.md) | events, and arithmetic intensity | CUDA C++ |
| 06 | [2D grids: images](chapters/06-2d-image/README.md) | `dim3`, and coalesced access | CUDA C++ |
| 07 | [Threads working together](chapters/07-reduction/README.md) | `__shared__`, `__syncthreads`, atomics, races | CUDA C++ |
| 08 | [Matrix multiply](chapters/08-matmul/README.md) | tiling — the optimisation that matters | CUDA C++ |
| 09 | [PTX, the GPU's assembly](chapters/09-ptx-assembly/README.md) | PTX vs SASS, driver API, inline asm | PTX |
| 10 | [Rust: driving the GPU](chapters/10-rust-cudarc/README.md) | cudarc + NVRTC, memory freed automatically | Rust |
| 11 | [Rust: the kernel itself](chapters/11-rust-kernel/README.md) | `nvptx64-nvidia-cuda`, `extern "ptx-kernel"` | Rust |
| 12 | [Any vendor's GPU](chapters/12-wgpu-any-gpu/README.md) | wgpu + WGSL, Vulkan/DX12/Metal | Rust |
| 13 | [The other GPUs: AMD, and China](chapters/13-other-gpus/README.md) | HIP, MUSA, Ascend C, BANG C, DTK | HIP + reading |

Read 01 → 08 in order; they build on each other. Then read 09, because
chapters 10 and 11 talk about PTX from their first paragraph. Chapter 13 is
independent of everything.

**All commands in this course are run from the repository root**, not from
inside a chapter directory.

## How a chapter is laid out

Chapters **01-09** are C++/CUDA, built by CMake and run by CTest:

```
chapters/07-reduction/
├── README.md       the lesson: diagrams, the code quoted, why it is like that
├── kernels.cuh     the actual kernels + a host wrapper, heavily commented
├── test.cu         unit tests: small cases, edge cases, vs a CPU reference
└── main.cu         the demo program; prints timings and PASS / FAIL
```

Each of those contributes two CTest entries: `NN.unit` (the unit tests must exit
0) and `NN.integration` (the demo must print `PASS`). Chapters **10-12** are
Cargo crates instead, tested with `cargo test` (unit tests inside `src/lib.rs`,
an integration test in `tests/`). Chapter **13** is reading plus one HIP file
that needs an AMD machine, so it has no test.

The code quoted in every README is extracted from the real source files by
`tools/sync_readme.py`, so it cannot drift out of date.

## Setup

### 1. Check your GPU

```
nvidia-smi
```

If that prints a table with your GPU's name and a driver version, the driver is
fine. If the command is not found, install the NVIDIA driver first.

### 2. Install the CUDA toolkit and CMake

> **Pick a toolkit no newer than your driver supports.** `nvidia-smi` prints a
> "CUDA Version" in its top-right corner — that is the highest the *driver* can
> run, not what you have installed. A driver reporting 13.3 will refuse a 13.5
> toolkit's binaries.

The driver runs GPU code; the **toolkit** compiles it. You need both.

- **Windows:** [CUDA Toolkit downloads](https://developer.nvidia.com/cuda-downloads),
  or `winget install Nvidia.CUDA`. You also need the **Visual Studio 2022 Build
  Tools with the "Desktop development with C++" workload** — `nvcc` uses MSVC as
  its host compiler and will not work without it, and current CUDA versions do
  not support VS 2019. Install the build tools *first*:
  `winget install Microsoft.VisualStudio.2022.BuildTools --override "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"`.
  Open a new terminal afterwards so it picks up `CUDA_PATH` and the new `PATH`.
- **Linux:** your distribution's `nvidia-cuda-toolkit` package, or NVIDIA's
  repository for a current version.

You also need **CMake 3.24 or newer** — older than that and the first build
command fails with "CMake 3.24 or higher is required". Debian/Ubuntu before
24.04 ship 3.22; `pip install cmake` or
[Kitware's apt repository](https://apt.kitware.com/) gets you a current one.

Check both:

```
nvcc --version
cmake --version
```

### 3. Build and test chapters 01-09

```
cmake -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

By default CMake builds for the GPU in the machine (`CMAKE_CUDA_ARCHITECTURES=native`).
Override it if you are cross-compiling: `cmake -B build -DCMAKE_CUDA_ARCHITECTURES=86`
(86 = RTX 30xx; 89 = RTX 40xx; 75 = RTX 20xx; 120 = RTX 50xx).

One test at a time:

```
ctest --test-dir build -C Release -R 07 --output-on-failure
```

### 4. Build and test the Rust chapters (10 and 12)

```
rustup toolchain install stable
cargo test
```

Chapter 10 needs the CUDA toolkit on `PATH` (cudarc runs `nvcc --version` at
build time to pick its API version). If your toolkit is newer than cudarc knows
about, set the version explicitly, e.g. `CUDARC_CUDA_VERSION=13040`.

Chapter 12 needs a Vulkan (or DX12, on Windows) driver, which the NVIDIA driver
provides.

### 5. Chapter 11 (optional, nightly Rust)

```
rustup toolchain install nightly
rustup +nightly target add nvptx64-nvidia-cuda
rustup +nightly component add llvm-bitcode-linker llvm-tools
cd chapters/11-rust-kernel && cargo test
```

It is its own workspace so that the main `cargo test` does not require nightly.

## Tooling you will want by chapter 04

| tool | what it is for | installed? |
|---|---|---|
| `nvidia-smi` | is the GPU there, what driver, how much memory free | with the driver |
| `compute-sanitizer ./prog` | the GPU's valgrind: out-of-bounds, leaks, races | with the toolkit |
| `cuda-gdb` | breakpoints inside a kernel | with the toolkit |
| `nvcc -ptx` / `cuobjdump -sass` | what the compiler actually emitted (chapter 09) | with the toolkit |
| `ncu ./prog` | Nsight Compute: why *this kernel* is slow | **separate download** |
| `nsys profile ./prog` | Nsight Systems: the CPU/GPU timeline, copies vs compute | **separate download** |
| [godbolt.org](https://godbolt.org) | all of the above in a browser, no install | — |

Nsight Compute and Nsight Systems are
[separate downloads](https://developer.nvidia.com/nsight-compute), and on Linux
`ncu` needs either root or a one-time driver setting to read hardware counters.
Everything else above comes with the driver or the toolkit.

## Keeping the READMEs honest

```
python3 -I tools/test_sync_readme.py        # unit tests for the tool
python3 tools/sync_readme.py --check        # fail if a README quotes stale code
python3 tools/sync_readme.py                # re-extract the snippets
```

## Glossary

The words that are assumed everywhere once you have read a few GPU pages:

| term | meaning |
|---|---|
| **host** / **device** | the CPU (and its RAM) / the GPU (and its memory) |
| **kernel** | a function that runs on the GPU, marked `__global__` |
| **VRAM** | the GPU's own memory, physically on the graphics card |
| **PCIe** | the slot and cable the GPU is attached to; every CPU↔GPU copy crosses it, at roughly a tenth of the GPU's own memory speed |
| **SM** | streaming multiprocessor: one of the 20-150 near-independent cores a GPU is built of. One block runs on one SM |
| **warp** | 32 threads of a block that execute in lockstep. AMD calls its 64-wide equivalent a *wavefront* |
| **SIMT** | single instruction, multiple threads: NVIDIA's name for "one program, many threads, each with its own index". The model of chapters 01-08 |
| **coalescing** | neighbouring threads reading neighbouring addresses, so the hardware merges them into one wide memory transaction (chapter 06) |
| **occupancy** | how many of an SM's possible threads are actually resident. Limited by registers and shared memory per block |
| **JIT** | just-in-time: compiled when the program loads rather than when you build it. How PTX reaches a GPU that did not exist when you shipped (chapter 09) |
| **ISA** | instruction set architecture: the list of instructions a processor understands |
| **PTX** / **SASS** | NVIDIA's portable virtual assembly / the real machine code of one specific chip (chapter 09) |
| **NVRTC** | NVIDIA's runtime compiler, a library that turns a CUDA C string into PTX while your program runs (chapter 10) |
| **intrinsic** | a function that compiles to one specific machine instruction rather than to a call |
| **DMA** | direct memory access: a copy engine moving data without the processor executing load/store instructions |

## Reference

- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/) — the authority
- [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/) — read after chapter 05
- [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/) — chapter 09
- [cudarc docs](https://docs.rs/cudarc) and [wgpu docs](https://docs.rs/wgpu) — chapters 10-12
