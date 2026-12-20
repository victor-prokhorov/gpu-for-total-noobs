// WGSL: the WebGPU Shading Language. Same idea as a CUDA kernel, different
// spelling. wgpu translates it to SPIR-V (Vulkan), HLSL (DirectX 12) or MSL
// (Metal), so it runs on NVIDIA, AMD, Intel, Apple, and other vendors' GPUs.

// [snippet:wgsl]
@group(0) @binding(0) var<storage, read>       a: array<f32>;
@group(0) @binding(1) var<storage, read>       b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;

@compute @workgroup_size(256)                 // "block" of 256 threads
fn add(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;                             // = blockIdx.x * blockDim.x + threadIdx.x
    if (i < arrayLength(&c)) {
        c[i] = a[i] + b[i];
    }
}
// [/snippet]
