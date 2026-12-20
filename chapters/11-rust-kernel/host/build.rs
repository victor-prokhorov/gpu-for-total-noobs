// [snippet:build_rs]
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
// [/snippet]
