//! Chapter 10: drive the GPU from Rust.
//!
//! The kernel is still CUDA C (a string), compiled at runtime by NVRTC,
//! NVIDIA's "compiler as a library". Everything around it is Rust.

use cudarc::driver::{CudaContext, CudaFunction, CudaStream, DriverError, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::compile_ptx;
use std::sync::Arc;

// [snippet:kernel_src]
/// The exact kernel from chapter 03. `extern "C"` stops C++ name mangling,
/// so we can find it by the plain name "add".
pub const KERNEL_SRC: &str = r#"
extern "C" __global__ void add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
"#;
// [/snippet]

pub struct Gpu {
    stream: Arc<CudaStream>,
    add: CudaFunction,
}

impl Gpu {
    // [snippet:setup]
    /// Pick GPU 0, compile the kernel source to PTX, load it.
    pub fn new() -> Result<Self, Box<dyn std::error::Error>> {
        let ctx = CudaContext::new(0)?;            // like cudaSetDevice(0)
        let stream = ctx.default_stream();          // a queue of GPU work
        let ptx = compile_ptx(KERNEL_SRC)?;         // CUDA C -> PTX, at runtime
        let module = ctx.load_module(ptx)?;         // PTX -> machine code (driver JIT)
        let add = module.load_function("add")?;
        Ok(Self { stream, add })
    }
    // [/snippet]

    // [snippet:add]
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
    // [/snippet]

    pub fn device_name(&self) -> String {
        self.stream.context().name().unwrap_or_else(|_| "unknown".into())
    }
}

// [snippet:tests]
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
// [/snippet]
