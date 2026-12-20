//! Chapter 12: vendor-neutral GPU compute with wgpu.
//!
//! CUDA only runs on NVIDIA. wgpu talks to Vulkan / DirectX 12 / Metal, so the
//! same program runs on any modern GPU. The price: more setup code.

use wgpu::util::DeviceExt;

pub struct Gpu {
    pub adapter_info: wgpu::AdapterInfo,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
}

impl Gpu {
    // [snippet:setup]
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
    // [/snippet]

    // [snippet:add]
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
    // [/snippet]
}

// [snippet:tests]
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
// [/snippet]
