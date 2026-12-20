# Chapter 12 — Any vendor's GPU, with wgpu

**Goal:** the same vector add, running on NVIDIA, AMD, Intel, Apple or Qualcomm.

CUDA runs on NVIDIA and nothing else. **wgpu** is a Rust implementation of the
WebGPU standard that sits on top of whatever the machine has:

```
                      your Rust code + WGSL shader
                                  │
                              ┌── wgpu ──┐
             ┌────────────┬───┴───┬──────┴────┬───────────┐
          Vulkan        DX12    Metal      OpenGL      WebGPU
         (NVIDIA,     (Windows) (Apple)   (fallback)  (browser)
          AMD, Intel,
          Android)
```

The shader is written once, in **WGSL**, and wgpu translates it to SPIR-V, HLSL
or MSL for the backend in use. Yes — the same code also runs in a browser.

## The shader

<!-- snippet: src/add.wgsl#wgsl -->
```wgsl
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
```

### WGSL ↔ CUDA dictionary

WebGPU renamed almost everything. "Workgroup" is its word for a block of
threads, and "invocation" for a thread.

| CUDA | WGSL |
|---|---|
| `__global__ void add(...)` | `@compute @workgroup_size(256) fn add(...)` |
| block (of threads) | **workgroup** |
| thread | **invocation** |
| `blockDim.x` | the number in `@workgroup_size(256)` — fixed at compile time |
| `blockIdx.x * blockDim.x + threadIdx.x` | `@builtin(global_invocation_id).x` |
| `threadIdx.x` | `@builtin(local_invocation_id).x` |
| `blockIdx.x` | `@builtin(workgroup_id).x` |
| `float* c` (a kernel parameter) | a `var<storage, read_write>` **binding** |
| `__shared__ float s[256]` | `var<workgroup> s: array<f32, 256>` |
| `__syncthreads()` | `workgroupBarrier()` |
| `n` passed as an argument | `arrayLength(&c)`, or a uniform buffer |
| up to 2³¹-1 blocks in `x` | at most **65,535** workgroups per dimension by default |

Mind the last row: at 256 invocations per workgroup, a 1D dispatch tops out at
about 16.7 million elements. Past that you dispatch in 2D, or loop inside the
shader.

The big difference: **you cannot pass pointers**. Buffers are bound to numbered
slots that the shader declares up front. That is the source of most of the extra
setup code below.

## Setup

<!-- snippet: src/lib.rs#setup -->
```rust
    pub fn new() -> Result<Self, Box<dyn std::error::Error>> {
        // Instance -> Adapter (a physical GPU) -> Device (our connection to it)
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance, // prefer the big GPU
            ..Default::default()
        }))?;
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))?;

        // Compile the WGSL shader and wrap it in a compute pipeline.
        let module = device.create_shader_module(wgpu::include_wgsl!("add.wgsl"));
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("add"),
            layout: None,                 // let wgpu infer bindings from the shader
            module: &module,
            entry_point: Some("add"),
            compilation_options: Default::default(),
            cache: None,
        });
        Ok(Self { adapter_info: adapter.get_info(), device, queue, pipeline })
    }
```

`Instance` → `Adapter` (one physical GPU) → `Device` + `Queue` (your connection
to it). On a laptop with both integrated and discrete graphics,
`PowerPreference::HighPerformance` is what picks the real GPU.

## The 5 steps, WebGPU style

<!-- snippet: src/lib.rs#add -->
```rust
    pub fn add(&self, a: &[f32], b: &[f32]) -> Vec<f32> {
        assert_eq!(a.len(), b.len());
        let bytes = std::mem::size_of_val(a) as u64;
        let usage = wgpu::BufferUsages::STORAGE;

        // 1+2. allocate GPU buffers, already filled with our data (= malloc + copy in)
        let d_a = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("a"), contents: bytemuck::cast_slice(a), usage });
        let d_b = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("b"), contents: bytemuck::cast_slice(b), usage });
        let d_c = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("c"), size: bytes,
            usage: usage | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        // the CPU can only read "mappable" buffers, so we need a staging buffer
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"), size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false });

        // Tell the shader which buffer is binding 0, 1, 2
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: d_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: d_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: d_c.as_entire_binding() },
            ],
        });

        // 3. record the commands: "dispatch" = kernel launch
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let workgroups = (a.len() as u32).div_ceil(256);   // = number of blocks
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&d_c, 0, &staging, 0, bytes);
        self.queue.submit([encoder.finish()]);                 // send to the GPU

        // 4. wait, then read the result back (= copy out)
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |r| r.expect("map failed"));
        self.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        let view = slice.get_mapped_range().expect("mapped range");
        bytemuck::cast_slice(&view).to_vec()
    }   // 5. buffers are freed when they go out of scope
```

Three things that are new compared to CUDA:

1. **Staging buffer.** A buffer that a compute shader writes cannot also be
   CPU-mappable, so you compute into `d_c`, then copy to a `MAP_READ` buffer.
   This is explicit in Vulkan/DX12 too; CUDA hides it.
2. **Bind group.** The lookup table from binding number to buffer. CUDA's kernel
   arguments, spelled out in full.
3. **Command encoder + submit.** Work is *recorded*, then handed to the queue in
   one go, rather than each call going to the driver. `dispatch_workgroups(n)` is
   the launch.

## The tests

<!-- snippet: src/lib.rs#tests -->
```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shader_is_valid_wgsl() {
        // Parse + validate the shader on the CPU with naga (wgpu's shader compiler).
        // No GPU needed: this catches typos before you ever launch anything.
        let src = include_str!("add.wgsl");
        let module = naga::front::wgsl::parse_str(src).expect("parse");
        naga::valid::Validator::new(Default::default(), naga::valid::Capabilities::all())
            .validate(&module)
            .expect("validate");
    }

    #[test]
    fn adds_small_arrays() {
        let gpu = Gpu::new().unwrap();
        assert_eq!(gpu.add(&[1.0, 2.0, 3.0], &[10.0, 20.0, 30.0]), vec![11.0, 22.0, 33.0]);
    }

    #[test]
    fn size_not_multiple_of_workgroup() {
        let gpu = Gpu::new().unwrap();
        let c = gpu.add(&vec![1.0; 1000], &vec![2.0; 1000]);
        assert_eq!(c.len(), 1000);
        assert!(c.iter().all(|&x| x == 3.0));
    }
}
```

`shader_is_valid_wgsl` runs on any machine with **no GPU at all**: naga (wgpu's
shader compiler) parses and type-checks the WGSL on the CPU. For a language with
no header files and no compiler in your build, that test is worth a lot.

## Run it

From the repository root:

```
cargo test -p wgpu-any-gpu
cargo run  -p wgpu-any-gpu --release
```

```
GPU: NVIDIA GeForce RTX 3070 Laptop GPU (vendor id 0x10de, via Dx12)
c[12345] = 37035 (expected 37035)
PASS
```

The first line is the adapter wgpu found and the backend it went through, so
you can confirm it is using the GPU you think it is. Note the backend: the
*same source* went through DirectX 12 on Windows and would go through Vulkan on
Linux or Metal on a Mac. That is the entire point of the chapter.

> On a headless Linux box with no Vulkan driver installed, `Gpu::new()` fails
> and only the WGSL validation test passes. That is expected; install
> `mesa-vulkan-drivers` / the NVIDIA driver, or run it on your desktop.

## When to choose which

| | CUDA / HIP | wgpu |
|---|---|---|
| vendors | NVIDIA (HIP: + AMD) | everyone, plus the browser |
| libraries | cuBLAS, cuDNN, CUB, Thrust, … | none; you write the kernels |
| FP64, Tensor Cores | yes | WebGPU has no f64 (native wgpu: opt-in `SHADER_F64`); no Tensor Cores |
| debugging/profiling | Nsight, compute-sanitizer | RenderDoc, backend tools |
| use it for | HPC, AI, anything numeric | shipping software to end users |

AI frameworks are on CUDA for the libraries, not the language. Apps that must
run on a stranger's machine use wgpu, Vulkan compute, or DirectML.

Next: [chapter 13 — the other GPUs](../13-other-gpus/README.md)
