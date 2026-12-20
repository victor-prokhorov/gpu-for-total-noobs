// [snippet:integration]
// Integration test: build the real binary, run it, check what it prints.
use std::process::Command;

#[test]
fn binary_prints_pass() {
    let out = Command::new(env!("CARGO_BIN_EXE_rust-kernel-host")).output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    println!("{stdout}");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    assert!(stdout.contains("PASS"));
}
// [/snippet]
