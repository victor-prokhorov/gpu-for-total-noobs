# Chapter 10 — Driving the GPU from Rust

**Goal:** the same vector add, with the host code in Rust.

## The three ways to use a GPU from Rust

```
   ┌─ chapter 10 ─────────────────────────────────────────────────┐
   │ cudarc     host in Rust, kernel in CUDA C (a string),        │
   │            compiled at runtime by NVRTC.  NVIDIA only.       │
   │            ✓ mature, ✓ stable Rust, ✓ full CUDA feature set  │
   ├─ chapter 11 ─────────────────────────────────────────────────┤
   │ rustc      kernel ITSELF in Rust -> PTX, via the             │
   │ nvptx      nvptx64-nvidia-cuda target.  NVIDIA only.         │
   │            ✓ one language, ✗ nightly, ✗ no shared memory yet │
   ├─ chapter 12 ─────────────────────────────────────────────────┤
   │ wgpu       kernel in WGSL, runs on ANY vendor's GPU          │
   │            via Vulkan / DX12 / Metal.                        │
   │            ✓ portable, ✗ no CUDA libraries, ✗ more setup     │
   └──────────────────────────────────────────────────────────────┘
```

## The kernel is still CUDA C

<!-- snippet: src/lib.rs#kernel_src -->
```rust
/// The exact kernel from chapter 03. `extern "C"` stops C++ name mangling,
/// so we can find it by the plain name "add".
pub const KERNEL_SRC: &str = r#"
extern "C" __global__ void add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
"#;
```

`extern "C"` matters: without it C++ mangles the name to something like
`_Z3addPKfS0_Pfi` and `load_function("add")` fails.

**NVRTC** is NVIDIA's compiler as a shared library: it turns that string into
PTX (chapter 09's virtual assembly) while your program runs, so you do not need `nvcc` at build time and you can generate
kernels from your program (Python's CuPy, for example, compiles its
user-written `RawKernel`s with NVRTC).

## Setup

<!-- snippet: src/lib.rs#setup -->
```rust
    /// Pick GPU 0, compile the kernel source to PTX, load it.
    pub fn new() -> Result<Self, Box<dyn std::error::Error>> {
        let ctx = CudaContext::new(0)?;            // like cudaSetDevice(0)
        let stream = ctx.default_stream();          // a queue of GPU work
        let ptx = compile_ptx(KERNEL_SRC)?;         // CUDA C -> PTX, at runtime
        let module = ctx.load_module(ptx)?;         // PTX -> machine code (driver JIT)
        let add = module.load_function("add")?;
        Ok(Self { stream, add })
    }
```

A **stream** is an ordered queue of GPU work. Everything in one stream runs in
order; separate streams can overlap. The CUDA C chapters used the implicit
default stream without saying so.

## The 5 steps, in Rust

<!-- snippet: src/lib.rs#add -->
```rust
    /// The same 5 steps as chapter 03, but memory is freed automatically
    /// when the CudaSlice values go out of scope (Rust's Drop).
    pub fn add(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>, DriverError> {
        assert_eq!(a.len(), b.len());
        let n = a.len() as i32;
        let d_a = self.stream.clone_htod(a)?;                  // malloc + copy in
        let d_b = self.stream.clone_htod(b)?;
        let mut d_c = self.stream.alloc_zeros::<f32>(a.len())?; // malloc

        let cfg = LaunchConfig::for_num_elems(n as u32);        // blocks of 1024 threads
        let mut launch = self.stream.launch_builder(&self.add);
        launch.arg(&d_a).arg(&d_b).arg(&mut d_c).arg(&n);
        unsafe { launch.launch(cfg) }?;    // unsafe: Rust can't check the kernel's code

        self.stream.clone_dtoh(&d_c)                            // copy out
    }                                                           // cudaFree x3 happens here
```

`LaunchConfig::for_num_elems` is cudarc's convenience helper and picks blocks of
1024 threads, rather than the 256 that chapters 02-03 used. For a kernel limited
by memory bandwidth it makes no measurable difference; for anything using shared
memory, set the config's fields yourself.

What Rust buys you here:

- **No `cudaFree`.** `CudaSlice` frees its GPU allocation when it goes out of
  scope (Rust's `Drop`, the same mechanism as a C++ destructor). Leaking
  device memory, a classic bug in long-running CUDA programs, now takes effort.
- **No silent error codes.** Every call returns `Result`; `?` propagates it.
  There is no equivalent of forgetting to wrap a call in `CHECK`.
- **Types on the buffers.** `CudaSlice<f32>` will not silently be treated as
  `f32*` of the wrong length.

What it does not buy you: `launch` is `unsafe`, and honestly so. Rust cannot see
inside the kernel, so it cannot know that the kernel respects your buffer
lengths. An out-of-bounds write in the CUDA C string is just as undefined as it
was in chapter 03.

## The tests

<!-- snippet: src/lib.rs#tests -->
```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_source_compiles_to_ptx() {
        // Needs NVRTC (from the CUDA toolkit), but no GPU.
        let ptx = compile_ptx(KERNEL_SRC).expect("NVRTC compile");
        assert!(ptx.to_src().contains(".entry add"));
    }

    #[test]
    fn adds_small_arrays() {
        let gpu = Gpu::new().unwrap();
        assert_eq!(gpu.add(&[1.0, 2.0, 3.0], &[10.0, 20.0, 30.0]).unwrap(), vec![11.0, 22.0, 33.0]);
    }

    #[test]
    fn size_not_multiple_of_block_size() {
        let gpu = Gpu::new().unwrap();
        let c = gpu.add(&vec![1.0; 1000], &vec![2.0; 1000]).unwrap();
        assert!(c.iter().all(|&x| x == 3.0));
    }
}
```

The first test runs **without a GPU** — it only needs NVRTC. That is worth
arranging deliberately: it catches a typo in the kernel on any machine, in CI.

## Integration test

`cargo test` runs `tests/integration.rs` too, which builds the real binary and
checks its output:

<!-- snippet: tests/integration.rs#integration -->
```rust
// Integration test: build the real binary, run it, check what it prints.
use std::process::Command;

#[test]
fn binary_prints_pass() {
    let out = Command::new(env!("CARGO_BIN_EXE_rust-cudarc")).output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    println!("{stdout}");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    assert!(stdout.contains("PASS"));
}
```

## Run it

From the repository root:

```
cargo test -p rust-cudarc
cargo run  -p rust-cudarc --release
```

```
GPU: NVIDIA GeForce RTX 3070 Laptop GPU
c[12345] = 37035 (expected 37035)
PASS
```

Needs the CUDA toolkit installed (cudarc asks `nvcc --version` at build time to
pick its API version; see the top-level README if that fails).

Next: [chapter 11 — the kernel itself in Rust](../11-rust-kernel/README.md)
