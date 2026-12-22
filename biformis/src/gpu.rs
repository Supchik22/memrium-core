//! Running a translated kernel on a graphics card through wgpu.
//!
//! Only what every card has is asked for (WebGPU's default limits, plus the card's own buffer size), so a kernel that
//! runs on one card runs on all of them. A call is split into runs of at most 4 million indices, so a long kernel
//! never holds the card long enough for the driver to reset it, and every run is laid out in two dimensions (the
//! 65535 groups a dimension allows are 4 million indices). Input buffers are kept between calls while their bytes stay
//! the same, so a scene sent once is not sent again for the next frame.

use crate::{Kernel, Params};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const GROUP: u32 = 64;
const RUN: u32 = 1 << 22;

pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: wgpu::AdapterInfo,
    /// the kernels made ready, by a hash of their WGSL (not its address: a constant's text may lie twice in a program) (shared with a thread that makes one ready in the background)
    pipelines: Arc<Mutex<HashMap<usize, (wgpu::ComputePipeline, wgpu::BindGroupLayout)>>>,
    /// the kernels being made ready in the background
    warming: Arc<Mutex<HashSet<usize>>>,
    /// input buffers by (address, length): the buffer and a hash of the bytes it holds
    kept: Mutex<HashMap<(usize, usize), (wgpu::Buffer, u64)>>,
    /// how long the last call took: sending the inputs, running, reading the result back
    pub last: Mutex<Times>,
    /// how much of the last call shared with the processor the card did (0 to 1)
    pub share: Mutex<f32>,
    /// for each kernel shared with the processor: how much of a call the card should take to finish with it (learnt)
    pub(crate) split: Mutex<HashMap<u64, f32>>,
    /// the result, read-back and parameter buffers of the last call, kept for the next one of the same sizes
    spare: Mutex<Option<Spare>>,
}

struct Spare {
    out: u64,
    uniform: u64,
    out_buf: wgpu::Buffer,
    read: wgpu::Buffer,
    uniform_buf: wgpu::Buffer,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Times {
    pub send: Duration,
    pub run: Duration,
    pub read: Duration,
}

/// The workgroups `count` indices take, across and down.
fn groups(count: u32) -> (u32, u32) {
    let groups = count.div_ceil(GROUP);
    let gx = groups.min(65535);
    (gx, groups.div_ceil(gx))
}

pub(crate) fn hash(bytes: &[u8]) -> u64 {
    // FNV-1a over 8 bytes at a time (a 10 MB scene is hashed in about a millisecond)
    let mut h = 0xcbf29ce484222325u64;
    let (words, rest) = bytes.split_at(bytes.len() / 8 * 8);
    for w in words.chunks_exact(8) {
        h = (h ^ u64::from_le_bytes(w.try_into().unwrap())).wrapping_mul(0x100000001b3);
    }
    for &b in rest {
        h = (h ^ b as u64).wrapping_mul(0x100000001b3);
    }
    h
}

impl Gpu {
    /// Every card wgpu reaches (Vulkan, then OpenGL for cards Vulkan does not reach), dedicated first, software last.
    pub fn all() -> Vec<Gpu> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN | wgpu::Backends::GL, ..Default::default() });
        let mut adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN);
        if adapters.is_empty() {
            adapters = instance.enumerate_adapters(wgpu::Backends::GL);
        }
        let rank = |t: wgpu::DeviceType| match t {
            wgpu::DeviceType::DiscreteGpu => 0,
            wgpu::DeviceType::IntegratedGpu => 1,
            wgpu::DeviceType::VirtualGpu | wgpu::DeviceType::Other => 2,
            wgpu::DeviceType::Cpu => 3,
        };
        adapters.sort_by_key(|a| rank(a.get_info().device_type));
        adapters
            .into_iter()
            .filter_map(|a| {
                let name = a.get_info().name;
                Gpu::open(a).map_err(|e| eprintln!("biformis: {name} can not be used: {e}")).ok()
            })
            .collect()
    }

    /// The dedicated card, if there is one, reached through Vulkan alone (the other cards are not opened, and no GL driver is
    /// loaded): what a program wants that uses a card only where it beats the processor.
    pub fn dedicated() -> Option<Gpu> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..Default::default() });
        let adapter = instance.enumerate_adapters(wgpu::Backends::VULKAN).into_iter().find(|a| a.get_info().device_type == wgpu::DeviceType::DiscreteGpu)?;
        let name = adapter.get_info().name;
        Gpu::open(adapter).map_err(|e| eprintln!("biformis: {name} can not be used: {e}")).ok()
    }

    fn open(adapter: wgpu::Adapter) -> Result<Gpu, String> {
        let info = adapter.get_info();
        let have = adapter.limits();
        let limits = wgpu::Limits {
            max_storage_buffer_binding_size: have.max_storage_buffer_binding_size,
            max_buffer_size: have.max_buffer_size,
            ..wgpu::Limits::default()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("biformis"), required_limits: limits, ..Default::default() }))
            .map_err(|e| e.to_string())?;
        Ok(Gpu { device, queue, info, pipelines: Arc::default(), warming: Arc::default(), kept: Mutex::default(), last: Mutex::default(), share: Mutex::default(), split: Mutex::default(), spare: Mutex::default() })
    }

    /// A card another part of the program has opened already: kernels run there can take and give buffers of that part (see
    /// [`Gpu::dispatch`]). `device` must allow 8 storage buffers in a stage, as wgpu's default limits do.
    pub fn on(device: wgpu::Device, queue: wgpu::Queue, info: wgpu::AdapterInfo) -> Gpu {
        Gpu { device, queue, info, pipelines: Arc::default(), warming: Arc::default(), kept: Mutex::default(), last: Mutex::default(), share: Mutex::default(), split: Mutex::default(), spare: Mutex::default() }
    }

    /// `bytes` in a buffer of their own, for [`Gpu::dispatch`].
    pub fn upload(&self, bytes: &[u8]) -> wgpu::Buffer {
        let size = (bytes.len().max(4) as u64).next_multiple_of(4);
        let b = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("biformis upload"), size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::UNIFORM, mapped_at_creation: true });
        b.slice(..).get_mapped_range_mut()[..bytes.len()].copy_from_slice(bytes);
        b.unmap();
        b
    }

    /// The kernel for every index below `n` (at most 4 million) as a step of the caller's own `pass`: its inputs are buffers
    /// on the card and its results stay there, in `out`, for the steps after it. Nothing is waited for.
    pub fn dispatch(&self, pass: &mut wgpu::ComputePass<'_>, k: &Kernel, n: u32, inputs: &[&wgpu::Buffer], out: &wgpu::Buffer, params: &Params) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        if n > RUN {
            return Err(format!("{n} indices in one run"));
        }
        let (pipeline, layout) = self.pipeline(k)?;
        let (gx, gy) = groups(n);
        let mut p = Vec::with_capacity(32);
        for v in [n, gx * GROUP, 0, 0] {
            p.extend_from_slice(&v.to_le_bytes());
        }
        p.extend_from_slice(&params.0);
        p.resize(p.len().next_multiple_of(16), 0);
        let uniform = self.upload(&p);
        let mut entries = vec![
            wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: out.as_entire_binding() },
        ];
        entries.extend(inputs.iter().enumerate().map(|(j, b)| wgpu::BindGroupEntry { binding: 2 + j as u32, resource: b.as_entire_binding() }));
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(k.name), layout: &layout, entries: &entries });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(gx, gy, 1);
        Ok(())
    }

    pub fn software(&self) -> bool {
        self.info.device_type == wgpu::DeviceType::Cpu
    }

    pub fn describe(&self) -> String {
        let kind = match self.info.device_type {
            wgpu::DeviceType::DiscreteGpu => "dedicated",
            wgpu::DeviceType::IntegratedGpu => "integrated",
            wgpu::DeviceType::Cpu => "software",
            _ => "other",
        };
        format!("{} ({kind}, {:?})", self.info.name, self.info.backend)
    }

    fn pipeline(&self, k: &Kernel) -> Result<(wgpu::ComputePipeline, wgpu::BindGroupLayout), String> {
        let key = hash(k.wgsl.as_bytes()) as usize;
        if let Some(p) = self.pipelines.lock().unwrap().get(&key) {
            return Ok(p.clone());
        }
        // (being compiled on the side already: wait for that rather than compile it twice)
        while self.warming.lock().unwrap().contains(&key) {
            std::thread::sleep(Duration::from_millis(2));
        }
        if let Some(p) = self.pipelines.lock().unwrap().get(&key) {
            return Ok(p.clone());
        }
        let p = build(&self.device, k)?;
        self.pipelines.lock().unwrap().insert(key, p.clone());
        Ok(p)
    }

    /// Whether the kernel is ready to run on the card (the driver has compiled it).
    pub fn ready(&self, k: &Kernel) -> bool {
        self.pipelines.lock().unwrap().contains_key(&(hash(k.wgsl.as_bytes()) as usize))
    }

    /// Has the driver compile the kernel on a thread of its own (a big kernel takes it seconds the first time, before
    /// its own disk cache keeps it), if it is not ready or on its way already.
    pub fn warm(&self, k: &Kernel) {
        let key = hash(k.wgsl.as_bytes()) as usize;
        if self.ready(k) || !self.warming.lock().unwrap().insert(key) {
            return;
        }
        let (device, pipelines, warming, k) = (self.device.clone(), self.pipelines.clone(), self.warming.clone(), *k);
        std::thread::spawn(move || {
            match build(&device, &k) {
                Ok(p) => {
                    pipelines.lock().unwrap().insert(key, p);
                }
                Err(e) => eprintln!("biformis: `{}` does not build on the card: {e}", k.name),
            }
            warming.lock().unwrap().remove(&key);
        });
    }

    fn input(&self, bytes: &[u8]) -> wgpu::Buffer {
        let key = (bytes.as_ptr() as usize, bytes.len());
        let h = hash(bytes);
        let mut kept = self.kept.lock().unwrap();
        if let Some((b, kh)) = kept.get(&key) {
            if *kh == h {
                return b.clone();
            }
        }
        // (a buffer can not be empty: 4 bytes stand for an empty slice)
        let size = (bytes.len().max(4) as u64).next_multiple_of(4);
        let b = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("biformis input"), size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        if !bytes.is_empty() {
            let mut padded;
            let data = if bytes.len() % 4 == 0 {
                bytes
            } else {
                padded = bytes.to_vec();
                padded.resize(size as usize, 0);
                &padded
            };
            self.queue.write_buffer(&b, 0, data);
        }
        if kept.len() > 32 {
            kept.clear();
        }
        kept.insert(key, (b.clone(), h));
        b
    }

    /// The kernel for every index below `n`, its results in order.
    pub fn map<R: bytemuck::Pod>(&self, k: &Kernel, n: u32, inputs: &[&[u8]], params: &Params) -> Result<Vec<R>, String> {
        let mut out = vec![R::zeroed(); n as usize];
        if n == 0 {
            return Ok(out);
        }
        let started = Instant::now();
        let ready = self.prepare(k, inputs)?;
        let send = started.elapsed();
        self.range(&ready, 0, &mut out, params)?;
        self.last.lock().unwrap().send = send;
        Ok(out)
    }

    /// The kernel made ready and its inputs on the card, for one or more [`Gpu::range`]s.
    pub fn prepare(&self, k: &Kernel, inputs: &[&[u8]]) -> Result<Ready, String> {
        let (pipeline, layout) = self.pipeline(k)?;
        let inputs = inputs.iter().map(|b| self.input(b)).collect();
        Ok(Ready { name: k.name, key: hash(k.wgsl.as_bytes()), pipeline, layout, inputs })
    }

    /// The kernel for the indices from `from` on, as many as `out` holds, into `out`.
    pub fn range<R: bytemuck::Pod>(&self, r: &Ready, from: u32, out: &mut [R], params: &Params) -> Result<(), String> {
        let n = out.len() as u32;
        if n == 0 {
            return Ok(());
        }
        let size = std::mem::size_of::<R>() as u64;
        let run = RUN.min(n);
        let (out_size, uniform_size) = (run as u64 * size, (16 + params.0.len() as u64).next_multiple_of(16));
        // (the buffers of the last call do for this one if they are as large: one call split in parts asks for less each time)
        let spare = self.spare.lock().unwrap().take().filter(|sp| sp.out >= out_size && sp.out <= out_size * 4 && sp.uniform == uniform_size);
        let sp = match spare {
            Some(sp) => sp,
            None => Spare {
                out: out_size,
                uniform: uniform_size,
                out_buf: self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("biformis out"), size: out_size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false }),
                read: self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("biformis read"), size: out_size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }),
                uniform_buf: self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("biformis params"), size: uniform_size, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }),
            },
        };
        let (out_buf, read, uniform) = (&sp.out_buf, &sp.read, &sp.uniform_buf);
        let mut entries = vec![
            wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: out_buf.as_entire_binding() },
        ];
        entries.extend(r.inputs.iter().enumerate().map(|(j, b)| wgpu::BindGroupEntry { binding: 2 + j as u32, resource: b.as_entire_binding() }));
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(r.name), layout: &r.layout, entries: &entries });
        let mut times = Times::default();
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut base = 0u32;
        while base < n {
            let count = run.min(n - base);
            let (gx, gy) = groups(count);
            let mut p = Vec::with_capacity(uniform.size() as usize);
            for v in [count, gx * GROUP, from + base, 0] {
                p.extend_from_slice(&v.to_le_bytes());
            }
            p.extend_from_slice(&params.0);
            p.resize(uniform.size() as usize, 0);
            self.queue.write_buffer(uniform, 0, &p);
            let t = Instant::now();
            let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(r.name) });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(r.name), timestamp_writes: None });
                pass.set_pipeline(&r.pipeline);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(gx, gy, 1);
            }
            let bytes = count as u64 * size;
            enc.copy_buffer_to_buffer(out_buf, 0, read, 0, bytes);
            let done = self.queue.submit([enc.finish()]);
            let slice = read.slice(..bytes);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            self.device.poll(wgpu::PollType::WaitForSubmissionIndex(done)).map_err(|e| e.to_string())?;
            rx.recv().map_err(|e| e.to_string())?.map_err(|e| e.to_string())?;
            times.run += t.elapsed();
            let t = Instant::now();
            out[base as usize..(base + count) as usize].copy_from_slice(bytemuck::cast_slice(&slice.get_mapped_range()));
            read.unmap();
            times.read += t.elapsed();
            base += count;
        }
        if let Some(e) = pollster::block_on(self.device.pop_error_scope()) {
            return Err(e.to_string());
        }
        *self.last.lock().unwrap() = times;
        *self.spare.lock().unwrap() = Some(sp);
        Ok(())
    }
}

/// A kernel ready on a card with its inputs there, from [`Gpu::prepare`].
pub struct Ready {
    name: &'static str,
    pub(crate) key: u64,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    inputs: Vec<wgpu::Buffer>,
}

impl Ready {
    pub fn name(&self) -> &'static str {
        self.name
    }
}
/// The card's form of a kernel: its pipeline and the layout of its buffers.
fn build(device: &wgpu::Device, k: &Kernel) -> Result<(wgpu::ComputePipeline, wgpu::BindGroupLayout), String> {
    device.push_error_scope(wgpu::ErrorFilter::Validation);
    // The indexes stay checked (free on the cards measured), but not the count wgpu adds to every loop to break an endless
    // one: it made a tree walk on an RTX 3050 1.7x as slow.
    // SAFETY: of the checks only the loops' is off, and a kernel is this program's own Rust, which must end on the
    // processor just as well (BIFORMIS.md says so).
    let checks = wgpu::ShaderRuntimeChecks { force_loop_bounding: false, ..wgpu::ShaderRuntimeChecks::checked() };
    let module = unsafe { device.create_shader_module_trusted(wgpu::ShaderModuleDescriptor { label: Some(k.name), source: wgpu::ShaderSource::Wgsl(k.wgsl.into()) }, checks) };
    let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    };
    let mut entries = vec![
        wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        },
        storage(1, false),
    ];
    entries.extend((0..k.inputs as u32).map(|j| storage(2 + j, true)));
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(k.name), entries: &entries });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(k.name), bind_group_layouts: &[&layout], push_constant_ranges: &[] });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(k.name),
        layout: Some(&pl),
        module: &module,
        entry_point: Some("biformis_main"),
        compilation_options: Default::default(),
        cache: None,
    });
    if let Some(e) = pollster::block_on(device.pop_error_scope()) {
        return Err(e.to_string());
    }
    Ok((pipeline, layout))
}

