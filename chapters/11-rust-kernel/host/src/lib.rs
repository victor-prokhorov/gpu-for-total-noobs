//! Chapter 11: the GPU kernel itself is written in Rust (see ../kernel).

use cudarc::driver::{CudaContext, CudaModule, CudaStream, DriverError, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use std::sync::Arc;

// [snippet:ptx]
/// The PTX that build.rs produced from ../kernel/src/lib.rs, baked into the binary.
pub const KERNEL_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/kernel.ptx"));
// [/snippet]

pub struct Gpu {
    stream: Arc<CudaStream>,
    module: Arc<CudaModule>,
}

impl Gpu {
    pub fn new() -> Result<Self, DriverError> {
        let ctx = CudaContext::new(0)?;
        let module = ctx.load_module(Ptx::from_src(KERNEL_PTX))?;
        Ok(Self { stream: ctx.default_stream(), module })
    }

    // [snippet:host_add]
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
    // [/snippet]

    pub fn saxpy(&self, alpha: f32, x: &[f32], y: &[f32]) -> Result<Vec<f32>, DriverError> {
        let n = x.len() as u32;
        let f = self.module.load_function("saxpy")?;
        let d_x = self.stream.clone_htod(x)?;
        let mut d_y = self.stream.clone_htod(y)?;
        let mut launch = self.stream.launch_builder(&f);
        launch.arg(&alpha).arg(&d_x).arg(&mut d_y).arg(&n);
        unsafe { launch.launch(LaunchConfig::for_num_elems(n)) }?;
        self.stream.clone_dtoh(&d_y)
    }
}

// [snippet:tests]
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
// [/snippet]
