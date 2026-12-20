# GPU for total noobs

A step-by-step course in GPU programming, built around worked examples you can
run on your own NVIDIA GPU. Every chapter is one small idea, one program, unit
tests, and an integration test. Nothing is assumed except that you can read C.

**Start here:** [chapter 01 — Hello from the GPU](chapters/01-hello-gpu/README.md)

## The chapters

| # | Chapter | The one new idea | Language |
|---|---------|------------------|----------|
| 01 | [Hello from the GPU](chapters/01-hello-gpu/README.md) | `__global__`, launch, synchronize | CUDA C++ |
| 02 | [Threads and blocks](chapters/02-threads-and-blocks/README.md) | `blockIdx * blockDim + threadIdx` | CUDA C++ |
| 03 | [Vector add](chapters/03-vector-add/README.md) | the 5 steps: malloc, copy, run, copy, free | CUDA C++ |
| 04 | [Error checking](chapters/04-error-checking/README.md) | CUDA fails silently; the `CHECK` macro | CUDA C++ |
| 05 | [Is the GPU faster?](chapters/05-timing/README.md) | events, and arithmetic intensity | CUDA C++ |
| 06 | [2D grids: images](chapters/06-2d-image/README.md) | `dim3`, and coalesced access | CUDA C++ |
| 07 | [Reduction](chapters/07-reduction/README.md) | `__shared__`, `__syncthreads`, atomics, races | CUDA C++ |
| 08 | [Matrix multiply](chapters/08-matmul/README.md) | tiling — the optimisation that matters | CUDA C++ |
| 09 | [PTX, the GPU's assembly](chapters/09-ptx-assembly/README.md) | PTX vs SASS, driver API, inline asm | PTX |
| 10 | [Rust: driving the GPU](chapters/10-rust-cudarc/README.md) | cudarc + NVRTC, RAII instead of `cudaFree` | Rust |
| 11 | [Rust: the kernel itself](chapters/11-rust-kernel/README.md) | `nvptx64-nvidia-cuda`, `extern "ptx-kernel"` | Rust |
| 12 | [Any vendor's GPU](chapters/12-wgpu-any-gpu/README.md) | wgpu + WGSL, Vulkan/DX12/Metal | Rust |
| 13 | [The other GPUs](chapters/13-other-gpus/README.md) | HIP, MUSA, Ascend C, BANG C, DTK | HIP + reading |

Read 01 → 08 in order; they build on each other. After that, 09, 10-12 and 13
are independent.

## How a chapter is laid out

```
chapters/07-reduction/
├── README.md       the lesson: diagrams, the code quoted, why it is like that
├── kernels.cuh     the actual kernels + a host wrapper, heavily commented
├── test.cu         unit tests: small cases, edge cases, vs a CPU reference
└── main.cu         the demo program; prints timings and PASS / FAIL
```

Each chapter contributes two CTest entries: `NN.unit` (the unit tests must exit 0)
and `NN.integration` (the demo must print `PASS`). The code quoted in every
README is extracted from the real source files by `tools/sync_readme.py`, so it
cannot drift out of date.

## Setup

### 1. Check your GPU

```
nvidia-smi
```

If that prints a table with your GPU's name and a driver version, the driver is
fine. If the command is not found, install the NVIDIA driver first.

### 2. Install the CUDA toolkit

The driver runs GPU code; the **toolkit** compiles it. You need both.

- **Windows:** [CUDA Toolkit downloads](https://developer.nvidia.com/cuda-downloads).
  You also need the **Visual Studio Build Tools with the "Desktop development
  with C++" workload** — `nvcc` uses MSVC as its host compiler and will not work
  without it.
- **Linux:** your distribution's `nvidia-cuda-toolkit` package, or NVIDIA's
  repository for a current version.

Check:

```
nvcc --version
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
rustup default stable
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

| tool | what it is for |
|---|---|
| `nvidia-smi` | is the GPU there, what driver, how much memory free |
| `compute-sanitizer ./prog` | the GPU's valgrind: out-of-bounds, leaks, races |
| `ncu ./prog` | Nsight Compute: why *this kernel* is slow |
| `nsys profile ./prog` | Nsight Systems: the CPU/GPU timeline, copies vs compute |
| `cuda-gdb` | breakpoints inside a kernel |
| `nvcc -ptx` / `cuobjdump -sass` | what the compiler actually emitted (chapter 09) |
| [godbolt.org](https://godbolt.org) | all of the above in a browser, no install |

## Keeping the READMEs honest

```
python3 -I tools/test_sync_readme.py        # unit tests for the tool
python3 tools/sync_readme.py --check        # fail if a README quotes stale code
python3 tools/sync_readme.py                # re-extract the snippets
```

## Reference

- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/) — the authority
- [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/) — read after chapter 05
- [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/) — chapter 09
- [cudarc docs](https://docs.rs/cudarc) and [wgpu docs](https://docs.rs/wgpu) — chapters 10-12
