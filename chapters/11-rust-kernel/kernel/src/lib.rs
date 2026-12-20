//! GPU kernels written in Rust. Compiled to PTX, loaded by the host crate.
// [snippet:preamble]
#![no_std]                                    // no OS, no heap on the GPU
#![feature(abi_ptx, stdarch_nvptx)]           // nightly-only: GPU kernel ABI + intrinsics

use core::arch::nvptx::{_block_dim_x, _block_idx_x, _thread_idx_x};

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}   // a GPU thread has nowhere to report a panic to
}
// [/snippet]

// [snippet:index]
/// blockIdx.x * blockDim.x + threadIdx.x, same as in CUDA C.
#[inline(always)]
fn global_index() -> usize {
    unsafe { (_block_idx_x() * _block_dim_x() + _thread_idx_x()) as usize }
}
// [/snippet]

// [snippet:add]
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
// [/snippet]

// [snippet:saxpy]
/// y[i] = alpha * x[i] + y[i]   ("SAXPY", the hello world of BLAS)
#[no_mangle]
pub unsafe extern "ptx-kernel" fn saxpy(alpha: f32, x: *const f32, y: *mut f32, n: u32) {
    let i = global_index();
    if i < n as usize {
        *y.add(i) = alpha * *x.add(i) + *y.add(i);
    }
}
// [/snippet]
