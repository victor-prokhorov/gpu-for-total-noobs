# Chapter 11 — Writing the kernel itself in Rust

**Goal:** no CUDA C anywhere. `rustc` compiles Rust straight to PTX.

Rust has a built-in target, `nvptx64-nvidia-cuda`, that emits PTX instead of
x86. It is nightly-only and bare-bones, but it is in the compiler — no plugins.

```
   kernel/src/lib.rs ──rustc --target nvptx64-nvidia-cuda──▶ kernel.ptx
          #![no_std]                                              │
          extern "ptx-kernel"                       host/build.rs copies it in
                                                                  │
   host/src/lib.rs  ──────── include_str!(…/kernel.ptx) ──────────┘
                                 ↓ cudarc loads it at runtime
```

Two crates, because they are compiled for two different machines. The GPU crate
is `#![no_std]`: no OS, no heap, no `std::vec`, no panicking with a message.

## The GPU crate

Three things have to be at the top of the file, and all three are mandatory:

<!-- snippet: kernel/src/lib.rs#preamble -->
```rust
#![no_std]                                    // no OS, no heap on the GPU
#![feature(abi_ptx, stdarch_nvptx)]           // nightly-only: GPU kernel ABI + intrinsics

use core::arch::nvptx::{_block_dim_x, _block_idx_x, _thread_idx_x};

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}   // a GPU thread has nowhere to report a panic to
}
```

`#![no_std]` because there is no operating system on the GPU: no heap, no
`std::vec`, no `println!`. `abi_ptx` is the kernel calling convention and
`stdarch_nvptx` the thread-index intrinsics (an *intrinsic* being a function
that compiles to one specific machine instruction rather than to a call); both
are nightly-only, which is why this chapter needs nightly Rust. And because
`#![no_std]` removes the standard library's panic handler, you must supply one —
there is nothing sensible for a GPU thread to do with a panic, so it spins.

`Cargo.toml` needs two unusual settings:

<!-- snippet: kernel/Cargo.toml#all -->
```toml
[package]
name = "kernel"
version = "0.1.0"
edition = "2021"

# Built for the GPU (target nvptx64-nvidia-cuda), never for your CPU.
[lib]
crate-type = ["cdylib"]

[profile.release]
opt-level = 3
panic = "abort"

[profile.dev]
panic = "abort"
```

`cdylib` because the output is a loadable module, not a Rust library to link
against, and `panic = "abort"` because stack unwinding does not exist on the GPU.

<!-- snippet: kernel/src/lib.rs#index -->
```rust
/// blockIdx.x * blockDim.x + threadIdx.x, same as in CUDA C.
#[inline(always)]
fn global_index() -> usize {
    unsafe { (_block_idx_x() * _block_dim_x() + _thread_idx_x()) as usize }
}
```

<!-- snippet: kernel/src/lib.rs#add -->
```rust
/// c[i] = a[i] + b[i]
///
/// `extern "ptx-kernel"` is Rust's `__global__`. `#[no_mangle]` keeps the
/// name "add" so the host can find it.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn add(a: *const f32, b: *const f32, c: *mut f32, n: u32) {
    let i = global_index();
    if i < n as usize {
        *c.add(i) = *a.add(i) + *b.add(i);
    }
}
```

<!-- snippet: kernel/src/lib.rs#saxpy -->
```rust
/// y[i] = alpha * x[i] + y[i]   ("SAXPY", the hello world of BLAS)
#[no_mangle]
pub unsafe extern "ptx-kernel" fn saxpy(alpha: f32, x: *const f32, y: *mut f32, n: u32) {
    let i = global_index();
    if i < n as usize {
        *y.add(i) = alpha * *x.add(i) + *y.add(i);
    }
}
```

Line by line against CUDA C:

| CUDA C | Rust |
|---|---|
| `__global__ void f(...)` | `pub unsafe extern "ptx-kernel" fn f(...)` |
| `extern "C"` (keep the name) | `#[no_mangle]` |
| `threadIdx.x` | `core::arch::nvptx::_thread_idx_x()` |
| `const float* a` | `a: *const f32` |
| `a[i]` | `*a.add(i)` |

Everything in the kernel is `unsafe`: raw pointers from the host, no bounds
information, no allocator. Rust's safety guarantees stop at the launch boundary
— what you get instead is one language, `cargo fmt`, `clippy`, modules, generics
and iterators inside the kernel body.

## The build configuration

`kernel/.cargo/config.toml`:

<!-- snippet: kernel/.cargo/config.toml#all -->
```toml
[build]
target = "nvptx64-nvidia-cuda"

[target.nvptx64-nvidia-cuda]
# Default target CPU is sm_70 (Volta, 2017) and newer; the driver JIT-compiles
# the PTX up to whatever GPU you actually have.
# llbc = the LLVM bitcode linker, which produces the final .ptx file.
rustflags = ["-Z", "unstable-options", "-C", "linker-flavor=llbc"]
```

## Gluing the two crates together

`host/build.rs` runs before the host crate compiles:

<!-- snippet: host/build.rs#build_rs -->
```rust
// Runs BEFORE the host crate compiles: build ../kernel for the GPU with
// nightly Rust, then hand the resulting .ptx file to the host code.
use std::{env, path::PathBuf, process::Command};

fn main() {
    let kernel_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("../kernel");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let target_dir = out_dir.join("kernel-target");

    // Declare the dependencies FIRST, so a failed kernel build is still retried.
    for dep in ["src", "Cargo.toml", ".cargo/config.toml", "rust-toolchain.toml"] {
        println!("cargo:rerun-if-changed=../kernel/{dep}");
    }

    let status = Command::new("rustup")
        .args(["run", "nightly", "cargo", "build", "--release"])
        .arg("--target-dir").arg(&target_dir)
        .current_dir(&kernel_dir)
        // don't leak the stable toolchain's settings into the nightly build
        .env_remove("RUSTUP_TOOLCHAIN").env_remove("RUSTC").env_remove("CARGO")
        .env_remove("RUSTFLAGS").env_remove("CARGO_ENCODED_RUSTFLAGS")
        .status()
        .expect("could not run `rustup` - is Rust installed via rustup?");
    assert!(status.success(), "building the GPU kernel crate failed (see README: nightly setup)");

    let ptx = target_dir.join("nvptx64-nvidia-cuda/release/kernel.ptx");
    std::fs::copy(&ptx, out_dir.join("kernel.ptx")).expect("kernel.ptx not produced");
}
```

<!-- snippet: host/src/lib.rs#ptx -->
```rust
/// The PTX that build.rs produced from ../kernel/src/lib.rs, baked into the binary.
pub const KERNEL_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/kernel.ptx"));
```

Then the launch is ordinary cudarc, exactly as in chapter 10:

<!-- snippet: host/src/lib.rs#host_add -->
```rust
    pub fn add(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>, DriverError> {
        let n = a.len() as u32;
        let f = self.module.load_function("add")?;    // the Rust fn `add` from ../kernel
        let d_a = self.stream.clone_htod(a)?;
        let d_b = self.stream.clone_htod(b)?;
        let mut d_c = self.stream.alloc_zeros::<f32>(a.len())?;
        let mut launch = self.stream.launch_builder(&f);
        launch.arg(&d_a).arg(&d_b).arg(&mut d_c).arg(&n);
        unsafe { launch.launch(LaunchConfig::for_num_elems(n)) }?;
        self.stream.clone_dtoh(&d_c)
    }
```

## The tests

<!-- snippet: host/src/lib.rs#tests -->
```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rust_kernels_are_in_the_ptx() {
        // No GPU needed: just check the compiler produced both kernels.
        assert!(KERNEL_PTX.contains(".entry add"));
        assert!(KERNEL_PTX.contains(".entry saxpy"));
    }

    #[test]
    fn add_written_in_rust_runs_on_gpu() {
        let gpu = Gpu::new().unwrap();
        assert_eq!(gpu.add(&[1.0, 2.0, 3.0], &[10.0, 20.0, 30.0]).unwrap(), vec![11.0, 22.0, 33.0]);
    }

    #[test]
    fn saxpy_matches_cpu() {
        let gpu = Gpu::new().unwrap();
        let x: Vec<f32> = (0..5000).map(|i| i as f32).collect();
        let y = vec![1.0f32; 5000];
        let got = gpu.saxpy(2.0, &x, &y).unwrap();
        for i in 0..5000 {
            assert_eq!(got[i], 2.0 * x[i] + y[i]);
        }
    }
}
```

The first test needs no GPU: it asserts that the Rust-to-PTX compilation
actually produced both kernels. That is the part most likely to break when you
upgrade nightly.

## Setup

This chapter needs everything the earlier ones needed (NVIDIA driver, CUDA
toolkit, and a GPU for the two tests that launch kernels) **plus** nightly Rust
with two extra components and the PTX target:

```
rustup toolchain install nightly
rustup +nightly target add nvptx64-nvidia-cuda
rustup +nightly component add llvm-bitcode-linker llvm-tools
```

Then:

```
cd chapters/11-rust-kernel
cargo test
cargo run -p rust-kernel-host --release
```

This is the one chapter whose commands run from its own directory: it is
**excluded from the top-level workspace** on purpose, so that `cargo test` at
the repository root does not demand nightly from everybody.

```
add  : c[777] = 777.5
saxpy: y[777] = 2331.5
PASS
```

If the build fails with "building the GPU kernel crate failed", the nightly
setup above is incomplete — run the three `rustup` commands and try again. A
newer nightly occasionally breaks the PTX target; the
`rust_kernels_are_in_the_ptx` test is the one that tells you.

## Honest limitations

The in-tree nvptx target (verified on 1.101-nightly and 1.103-nightly) gives you
thread/block indices, arithmetic, raw pointer access, and a barrier,
[`core::arch::nvptx::_syncthreads()`](https://doc.rust-lang.org/nightly/core/arch/nvptx/fn._syncthreads.html)
(which its own documentation calls "best-effort" and warns "may produce
incorrect code in some cases"). It does **not** give you a way to declare
`__shared__` memory, warp shuffles, or textures, so most of chapter 07 and 08's
toolbox needs hand-written inline PTX (`core::arch::asm!`). So:

- Elementwise and simple reduction-free kernels: fine, pleasant.
- Anything needing shared memory or warp intrinsics: write it in CUDA C
  (chapter 10) or use inline PTX.
- Want the full toolbox in Rust anyway? The **Rust CUDA project**
  (<https://github.com/Rust-GPU/Rust-CUDA>) provides `cuda_std` with
  `shared_array!`, `thread::sync_threads()` and more, via its own `rustc_codegen_nvvm`
  backend. It is a heavier dependency pinned to specific nightlies; this chapter
  deliberately uses only what ships with the compiler.

Next: [chapter 12 — any vendor's GPU, with wgpu](../12-wgpu-any-gpu/README.md)
