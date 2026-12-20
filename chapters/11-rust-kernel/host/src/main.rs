use rust_kernel_host::Gpu;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = Gpu::new()?;
    let n = 1 << 20;
    let a: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let b = vec![0.5f32; n];
    let c = gpu.add(&a, &b)?;
    let y = gpu.saxpy(3.0, &a, &b)?;

    let ok = (0..n).all(|i| c[i] == a[i] + b[i] && y[i] == 3.0 * a[i] + b[i]);
    println!("add  : c[777] = {}", c[777]);
    println!("saxpy: y[777] = {}", y[777]);
    println!("{}", if ok { "PASS" } else { "FAIL" });
    Ok(())
}
