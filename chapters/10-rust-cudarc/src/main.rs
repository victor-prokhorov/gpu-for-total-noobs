use rust_cudarc::Gpu;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = Gpu::new()?;
    println!("GPU: {}", gpu.device_name());

    let n = 1 << 20;
    let a: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let b: Vec<f32> = (0..n).map(|i| 2.0 * i as f32).collect();
    let c = gpu.add(&a, &b)?;

    let errors = (0..n).filter(|&i| c[i] != a[i] + b[i]).count();
    println!("c[12345] = {} (expected {})", c[12345], a[12345] + b[12345]);
    println!("{}", if errors == 0 { "PASS" } else { "FAIL" });
    Ok(())
}
