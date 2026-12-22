//! An icon drawn live inside another program: `live file.sommerso [side]`. The light on the glass follows the pointer, a right click
//! takes the next look, and dragging moves the icon over the picture behind it.
//!
//! `live --bench file... ` opens no window and says how long a frame takes, with the card waited for after each.
use sommerso_engine::icondoc::{self, Appearance};
use sommerso_engine::live::{Behind, Live};
use sommerso_engine::{Engine, Settings};
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Window, WindowId};

type Failure = Box<dyn std::error::Error>;

/// The program's own card, opened as it likes but with the limits the engine asks for.
fn open(instance: &wgpu::Instance, surface: Option<&wgpu::Surface<'_>>) -> Result<(wgpu::Adapter, wgpu::Device, wgpu::Queue), Failure> {
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, compatible_surface: surface, ..Default::default() }))?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { required_limits: Engine::limits(&adapter), ..Default::default() }))?;
    Ok((adapter, device, queue))
}

/// What the program has behind the icon: here a picture made once.
fn scene(device: &wgpu::Device, queue: &wgpu::Queue, w: u32, h: u32) -> wgpu::Texture {
    let size = wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 };
    let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC;
    let texture = device.create_texture(&wgpu::TextureDescriptor { label: Some("scene"), size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage, view_formats: &[] });
    let mut px = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let (u, v) = (x as f32 / 90.0, y as f32 / 90.0);
            let wave = |k: f32| (0.5 + 0.5 * (u * 0.31 * k + (v * 0.7 + k).sin() * 1.3).sin()) * 200.0 + 30.0;
            let line = if (u + v).fract() < 0.06 { 1.25 } else { 1.0 };
            px.extend([wave(1.0), wave(1.7), wave(2.6)].map(|c| (c * line).min(255.0) as u8));
            px.push(255);
        }
    }
    queue.write_texture(texture.as_image_copy(), &px, wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: None }, size);
    texture
}

struct Show {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    scene: wgpu::Texture,
    icon: Live,
    at: [i32; 2],
    pointer: [f64; 2],
    held: bool,
    look: usize,
    moved: bool,
}

const SHADER: &str = "
struct Out { @builtin(position) at: vec4<f32>, @location(0) uv: vec2<f32> }
@group(0) @binding(0) var picture: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
@vertex fn vs(@builtin(vertex_index) i: u32) -> Out {
    let uv = vec2<f32>(f32(i & 1u), f32(i >> 1u));
    return Out(vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0), uv);
}
@fragment fn fs(o: Out) -> @location(0) vec4<f32> { return textureSampleLevel(picture, smp, o.uv, 0.0); }
";

impl Show {
    fn new(window: Arc<Window>, file: &str, side: u32) -> Result<Show, Failure> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..Default::default() });
        let surface = instance.create_surface(window.clone())?;
        let (adapter, device, queue) = open(&instance, Some(&surface))?;
        let size = window.inner_size();
        let mut config = surface.get_default_config(&adapter, size.width.max(1), size.height.max(1)).ok_or("the window cannot be drawn on")?;
        // (the engine's values are sRGB already: written as they are)
        config.format = config.format.remove_srgb_suffix();
        surface.configure(&device, &config);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: wgpu::VertexState { module: &module, entry_point: None, compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: None, compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: config.format, blend: Some(wgpu::BlendState::ALPHA_BLENDING), write_mask: wgpu::ColorWrites::ALL })] }),
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleStrip, ..Default::default() },
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let engine = Engine::on_device(Settings::default(), device.clone(), queue.clone(), adapter.get_info())?;
        let icon = Live::new(&engine, icondoc::load(file.as_ref())?, side)?;
        let scene = scene(&device, &queue, config.width, config.height);
        let at = [(config.width as i32 - side as i32) / 2, (config.height as i32 - side as i32) / 2];
        let sampler = device.create_sampler(&Default::default());
        Ok(Show { window, surface, config, device, queue, pipeline, sampler, scene, icon, at, pointer: [0.0; 2], held: false, look: 0, moved: true })
    }

    fn resize(&mut self, w: u32, h: u32) {
        (self.config.width, self.config.height) = (w.max(1), h.max(1));
        self.surface.configure(&self.device, &self.config);
        self.scene = scene(&self.device, &self.queue, self.config.width, self.config.height);
        let side = self.icon.texture().width() as i32;
        self.at = [(self.config.width as i32 - side) / 2, (self.config.height as i32 - side) / 2];
        self.moved = true;
    }

    fn draw(&mut self) -> Result<(), Failure> {
        let side = self.icon.texture().width();
        // (the glass is drawn over what is behind: again when the icon moved there, or something about it changed)
        if self.moved || self.icon.is_stale() {
            self.icon.draw(Some(Behind { texture: &self.scene, at: self.at }))?;
            self.moved = false;
        }
        let frame = match self.surface.get_current_texture() {
            Ok(f) => f,
            Err(_) => {
                self.surface.configure(&self.device, &self.config);
                self.surface.get_current_texture()?
            }
        };
        let target = frame.texture.create_view(&Default::default());
        let mut enc = self.device.create_command_encoder(&Default::default());
        let bind = |view: &wgpu::TextureView| {
            let entries = [wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) }];
            self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.pipeline.get_bind_group_layout(0), entries: &entries })
        };
        let (back, icon) = (bind(&self.scene.create_view(&Default::default())), bind(self.icon.view()));
        {
            let ops = wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store };
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &target, resolve_target: None, ops })], ..Default::default() });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &back, &[]);
            pass.draw(0..4, 0..1);
            pass.set_viewport(self.at[0] as f32, self.at[1] as f32, side as f32, side as f32, 0.0, 1.0);
            pass.set_bind_group(0, &icon, &[]);
            pass.draw(0..4, 0..1);
        }
        self.queue.submit([enc.finish()]);
        self.window.pre_present_notify();
        frame.present();
        Ok(())
    }

    fn pointer(&mut self, x: f64, y: f64) {
        if self.held {
            // (kept inside the window)
            let side = self.icon.texture().width() as i32;
            let keep = |v: i32, whole: u32| v.clamp(0, (whole as i32 - side).max(0));
            self.at = [keep(self.at[0] + (x - self.pointer[0]).round() as i32, self.config.width), keep(self.at[1] + (y - self.pointer[1]).round() as i32, self.config.height)];
            self.moved = true;
        }
        self.pointer = [x, y];
        let half = self.icon.texture().width() as f64 / 2.0;
        let (dx, dy) = (x - self.at[0] as f64 - half, y - self.at[1] as f64 - half);
        // (0 is to the right and 90 below: the top left is 225)
        self.icon.set_light(dy.atan2(dx).to_degrees().rem_euclid(360.0) as f32);
    }
}

struct App {
    file: String,
    side: u32,
    show: Option<Show>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, l: &ActiveEventLoop) {
        let shown = l.create_window(Window::default_attributes().with_title("Sommerso, live")).map_err(Failure::from).and_then(|w| Show::new(Arc::new(w), &self.file, self.side));
        match shown {
            Ok(s) => {
                s.window.request_redraw();
                self.show = Some(s);
            }
            Err(e) => {
                eprintln!("{e}");
                l.exit();
            }
        }
    }

    fn window_event(&mut self, l: &ActiveEventLoop, _: WindowId, e: WindowEvent) {
        let Some(s) = &mut self.show else { return };
        match e {
            WindowEvent::CloseRequested => return l.exit(),
            WindowEvent::Resized(z) => s.resize(z.width, z.height),
            WindowEvent::CursorMoved { position: p, .. } => s.pointer(p.x, p.y),
            WindowEvent::MouseInput { state, button: MouseButton::Left, .. } => s.held = state == ElementState::Pressed,
            WindowEvent::MouseInput { state: ElementState::Pressed, .. } => {
                s.look = (s.look + 1) % Appearance::ALL.len();
                s.icon.set_look(Appearance::ALL[s.look]);
            }
            WindowEvent::RedrawRequested => {
                if let Err(e) = s.draw() {
                    eprintln!("{e}");
                    l.exit();
                }
                return;
            }
            _ => return,
        }
        s.window.request_redraw();
    }
}

fn bench(files: &[String]) -> Result<(), Failure> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..Default::default() });
    let (adapter, device, queue) = open(&instance, None)?;
    println!("on {}", adapter.get_info().name);
    let engine = Engine::on_device(Settings::default(), device.clone(), queue.clone(), adapter.get_info())?;
    engine.wait_for_card(std::time::Duration::from_secs(20));
    let back = scene(&device, &queue, 1600, 1000);
    for f in files {
        let doc = icondoc::load(f.as_ref())?;
        for side in [128u32, 256, 512, 1024] {
            let mut icon = Live::new(&engine, doc.clone(), side)?;
            let mut run = |what: &str, step: &mut dyn FnMut(&mut Live, i32) -> Result<(), sommerso_engine::Error>| -> Result<(), Failure> {
                let (mut own, mut whole) = (Vec::new(), Vec::new());
                for k in 0..90 {
                    let t = Instant::now();
                    step(&mut icon, k)?;
                    let sent = t.elapsed().as_secs_f32() * 1e3;
                    device.poll(wgpu::PollType::Wait)?;
                    // (the first ones make what the rest keep)
                    if k >= 10 {
                        own.push(sent);
                        whole.push(t.elapsed().as_secs_f32() * 1e3);
                    }
                }
                let mid = |v: &mut Vec<f32>, q: f32| {
                    v.sort_by(f32::total_cmp);
                    v[(v.len() as f32 * q) as usize]
                };
                println!("{:24} {side:5} px  {what:14} {:6.2} ms a frame (95%: {:6.2}), of it the processor {:5.2}", doc.name, mid(&mut whole, 0.5), mid(&mut whole, 0.95), mid(&mut own, 0.5));
                Ok(())
            };
            run("light", &mut |i, k| {
                i.set_light(k as f32 * 7.0);
                i.draw(None).map(|_| ())
            })?;
            run("light + behind", &mut |i, k| {
                i.set_light(k as f32 * 7.0);
                i.draw(Some(Behind { texture: &back, at: [k, k / 2] })).map(|_| ())
            })?;
        }
    }
    Ok(())
}

fn main() -> Result<(), Failure> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("--bench") => bench(&args[1..]),
        Some(file) => {
            let side = args.get(1).and_then(|a| a.parse().ok()).unwrap_or(384);
            EventLoop::new()?.run_app(&mut App { file: file.into(), side, show: None })?;
            Ok(())
        }
        None => Err("live file.sommerso [side], or live --bench files".into()),
    }
}
