//! The icon renderer on the graphics card. `render` does what `Renderer::render` does on the processor, step for step (the
//! passes are in glass.wgsl): the layers are still rasterised from their SVG here, but placing them, the glass and putting
//! them together are compute passes, all of one icon in one submission, and only the finished picture comes back. Several pictures (an icon in every
//! look and size, for a theme) go in one submission too (`Renderer::render_many`).
//!
//! Only a dedicated card is used, and only when the GPU preset (gpu.toml) would start a program on it now: an integrated one
//! is slower at this than the processor's cores (Intel UHD of a 12450HX: 42 s for the whole theme, the processor 27 s, an
//! RTX 3050 6 s). The decision is made once, when a program first draws an icon. `MEMRIUM_ICONS_CPU=1` keeps the drawing on
//! the processor; `MEMRIUM_ICONS_ANY_GPU=1` takes any card (to compare the two).

use super::*;
use std::sync::OnceLock;

/// The parameters of one pass, as glass.wgsl's `Params`.
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    n: u32,
    m: u32,
    dst: u32,
    src: u32,
    src2: u32,
    src3: u32,
    src4: u32,
    data_off: u32,
    mask_off: u32,
    has_mask: u32,
    pk: u32,
    blend: u32,
    r: u32,
    flag: u32,
    dy: u32,
    at_x: i32,
    at_y: i32,
    /// where the picture's planes start (set by `run`)
    base: u32,
    abase: u32,
    _pad: u32,
    opacity: f32,
    see_through: f32,
    glow: f32,
    shadow_amount: f32,
    bevel: f32,
    inner_shadow: f32,
    specular: f32,
    bend_out: f32,
    bend_in: f32,
    dispersion: f32,
    lx: f32,
    ly: f32,
    sharp01: f32,
    edge_line: f32,
    soft_light: f32,
    rim: f32,
    sheen: f32,
    scale: f32,
    off_x: f32,
    off_y: f32,
    top: [f32; 3],
    plate_top: f32,
    bottom: [f32; 3],
    plate_span: f32,
    fade: f32,
    edge_sharp: f32,
    // the rows the layer being drawn covers: its first row and how many (for the gradient of the translucency)
    tr_top: f32,
    tr_span: f32,
    hue_mix: f32,
    edge_dark: f32,
    inner_dark: f32,
    exterior: f32,
    fringe: f32,
    // (256 bytes: a step a uniform block can start at on every card)
    _pad_end: [f32; 7],
}

const STEP: u64 = std::mem::size_of::<Params>() as u64;
const _: () = assert!(STEP == 256);
/// How many pictures one dispatch can do a pass for (`ps` of glass.wgsl).
const AT_ONCE: usize = 64;
/// How much the planes of the pictures worked on side by side may take, in vec4s (256 MB); one picture may take more.
const SIDE_BY_SIDE: u64 = 16 << 20;

#[derive(Clone, Copy, PartialEq)]
enum Pass {
    Zero,
    Copy,
    Place,
    Plate,
    Transform,
    MaskMul,
    Blur,
    BlurRow,
    Hill,
    BevelSlope,
    Glow,
    Shadow,
    Frost,
    Refract,
    InnerBend,
    PutLayer,
    Bevel,
    Specular,
    Pack,
    Fringe,
    BlurRowA,
    BlurA,
    TakeAlpha,
    CopyAlpha,
    Rows,
    Ground,
    HueRows,
    Hue,
    /// a 3D object traced and put on a plane; its shadow (`Params::flag`: which of the job's objects)
    Object,
    Cast,
    Darken,
    SolidEdge,
}

const ENTRIES: [&str; 32] = ["zero", "copy", "place", "plate", "transform", "mask_mul", "blur", "blur_row", "hill", "bevel_slope", "glow", "shadow", "frost", "bend_behind", "inner_bend", "put_layer", "bevel", "specular", "pack", "fringe", "blur_row_a", "blur_a", "take_alpha", "copy_alpha", "rows", "ground", "hue_rows", "hue", "object", "cast_shadow", "darken", "solid_edge"];

// the planes of a render: the layer being put on, two for the blur, the slope of the glass, the slope of the bevel, one for
// what is blurred or copied, then the pictures being drawn on (the icon, and one for each group drawn on its own inside another)
const LAYER: u32 = 0;
const T0: u32 = 1;
const T1: u32 = 2;
const NRM: u32 = 3;
const BEV: u32 = 4;
const B1: u32 = 5;
const ACC: u32 = 6;

// the planes of alpha alone, by the same names: the layer's, the two for the blur, and what is blurred
const ALPHAS: u64 = 5;
const AB1: u32 = 3;
const AB2: u32 = 4;

struct Gpu {
    name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    pipelines: Vec<wgpu::ComputePipeline>,
    max_buffer: u64,
    /// the same card for the 3D tracer's kernels
    tracer: biformis::Device,
}

/// The card the icons are drawn on, for the 3D tracer.
pub(super) fn tracer() -> Option<&'static biformis::Device> {
    gpu().map(|g| &g.tracer)
}

/// Asked once, before the card is first used (see `card_only_when`).
static ALLOWED: OnceLock<fn() -> bool> = OnceLock::new();

/// The dedicated card is used only if `ask` says so (on battery it may better sleep). To be said before the first picture is
/// drawn; without it the card is used when there is one.
pub fn card_only_when(ask: fn() -> bool) {
    let _ = ALLOWED.set(ask);
}

fn gpu() -> Option<&'static Gpu> {
    static GPU: OnceLock<Option<Gpu>> = OnceLock::new();
    GPU.get_or_init(|| {
        if std::env::var_os("MEMRIUM_ICONS_CPU").is_some() {
            return None;
        }
        let made = Gpu::new();
        match &made {
            Ok(g) => eprintln!("[icons] drawing on {}", g.name),
            Err(e) => eprintln!("[icons] drawing on the processor: {e}"),
        }
        made.ok()
    })
    .as_ref()
}

impl Gpu {
    fn new() -> Result<Gpu, String> {
        // (Vulkan only: the dedicated card is reached through it, and asking for every backend loads the GL drivers too,
        // which takes longer than drawing a whole icon)
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..Default::default() });
        // (`MEMRIUM_ICONS_ANY_GPU=1`: any card, the integrated one too, to check the passes against the processor's)
        let any = std::env::var_os("MEMRIUM_ICONS_ANY_GPU").is_some();
        if !any && ALLOWED.get().is_some_and(|ask| !ask()) {
            return Err("the program keeps the dedicated card off now".into());
        }
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })).map_err(|e| e.to_string())?;
        let info = adapter.get_info();
        if !any && info.device_type != wgpu::DeviceType::DiscreteGpu {
            return Err(format!("no dedicated graphics card ({} is slower at this than the processor)", info.name));
        }
        let limits = adapter.limits();
        let required = wgpu::Limits { max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size, max_buffer_size: limits.max_buffer_size, ..wgpu::Limits::default() };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("icons"), required_limits: required.clone(), ..Default::default() })).map_err(|e| e.to_string())?;
        // (without the count wgpu adds to every loop to break an endless one)
        // SAFETY: the loops of glass.wgsl all count up to a bound; the indexes stay checked
        let checks = wgpu::ShaderRuntimeChecks { force_loop_bounding: false, ..wgpu::ShaderRuntimeChecks::checked() };
        let module = unsafe { device.create_shader_module_trusted(wgpu::ShaderModuleDescriptor { label: Some("icon glass"), source: wgpu::ShaderSource::Wgsl(include_str!("glass.wgsl").into()) }, checks) };
        let storage = |binding, read_only| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None }, count: None };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("icon glass"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(STEP * AT_ONCE as u64) }, count: None },
                storage(1, false),
                storage(2, false),
                storage(3, true),
                storage(4, false),
                storage(5, false),
                storage(6, true),
                storage(7, true),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("icon glass"), bind_group_layouts: &[&layout], push_constant_ranges: &[] });
        // (the blurs write the rows they keep in the group's memory before they read them: no need to clear it first)
        let pipelines = ENTRIES.iter().map(|e| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(e), layout: Some(&pl), module: &module, entry_point: Some(e), compilation_options: wgpu::PipelineCompilationOptions { zero_initialize_workgroup_memory: false, ..Default::default() }, cache: None })).collect();
        let tracer = biformis::Device::Gpu(biformis::Gpu::on(device.clone(), queue.clone(), info.clone()));
        Ok(Gpu { tracer, name: info.name, max_buffer: (required.max_storage_buffer_binding_size as u64).min(required.max_buffer_size), device, queue, layout, pipelines })
    }
}

/// How large the buffers of a job are: planes in vec4s, alphas in numbers, data and params in bytes, peaks in numbers, the result in pixels, what the tracer leaves in points.
#[derive(Clone, Copy)]
struct Need {
    planes: u64,
    alphas: u64,
    data: u64,
    params: u64,
    peaks: u64,
    out: u64,
    shot: u64,
    shade: u64,
}

/// Rasters, masks and triangles kept alive, so that no other thing gets their address.
type Held = Arc<Vec<Arc<dyn std::any::Any + Send + Sync>>>;

/// What was drawn before one of the passes of a picture, to go on from when the next picture begins the same: while an object
/// is turned or a layer moved, all that lies under it stays as it is.
struct Snap {
    /// the passes before it (see `signatures`), and the size of a plane
    before: Vec<u64>,
    plane: u64,
    /// what the marks name by its address
    #[allow(dead_code)]
    held: Held,
    /// planes NRM and BEV (the ground an object is traced over), the first of T1 (the ground's hue), and ACC and up
    planes: wgpu::Buffer,
}

/// The buffers a job is drawn in.
struct Ctx {
    snap: Option<Snap>,
    /// the passes of the last big picture drawn alone, and what their signatures name by its address
    last: Vec<u64>,
    held: Held,
    size: Need,
    peaks: wgpu::Buffer,
    data: wgpu::Buffer,
    params: wgpu::Buffer,
    out: wgpu::Buffer,
    read: wgpu::Buffer,
    planes: wgpu::Buffer,
    shot: wgpu::Buffer,
    shade: wgpu::Buffer,
    bind: wgpu::BindGroup,
}

impl Ctx {
    /// Buffers for `need`, and for what the ones before (`old`) held, unless those were for something far larger.
    fn new(g: &Gpu, need: &Need, old: Option<Need>) -> Ctx {
        let d = &g.device;
        let size = |of: fn(&Need) -> u64, unit: u64| {
            let (now, before) = (of(need).max(16), old.as_ref().map_or(0, of));
            now.next_power_of_two().max(if before <= now * 16 { before } else { 0 }).min((g.max_buffer / unit).max(now))
        };
        // (the planes are what takes the room: just as many as asked for)
        let planes = need.planes.max(old.map_or(0, |o| if o.planes <= need.planes * 16 { o.planes } else { 0 }));
        let alphas = need.alphas.max(old.map_or(0, |o| if o.alphas <= need.alphas * 16 { o.alphas } else { 0 }));
        let size = Need { planes, alphas, data: size(|n| n.data, 1), params: size(|n| n.params, 1), peaks: size(|n| n.peaks, 4), out: size(|n| n.out, 4), shot: size(|n| n.shot, 16), shade: size(|n| n.shade, 12) };
        let buf = |label, size: u64, usage| d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.next_multiple_of(4), usage, mapped_at_creation: false });
        let planes = buf("icon planes", size.planes * 16, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST);
        let alphas = buf("icon alphas", size.alphas * 4, wgpu::BufferUsages::STORAGE);
        let peaks = buf("icon peaks", size.peaks * 4, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let data = buf("icon data", size.data, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let params = buf("icon params", size.params, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let out = buf("icon out", size.out * 4, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let shot = buf("icon object", size.shot * 16, wgpu::BufferUsages::STORAGE);
        let shade = buf("icon object's shadow", size.shade * 12, wgpu::BufferUsages::STORAGE);
        let read = buf("icon read", size.out * 4, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("icon glass"),
            layout: &g.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &params, offset: 0, size: wgpu::BufferSize::new(STEP * AT_ONCE as u64) }) },
                wgpu::BindGroupEntry { binding: 1, resource: planes.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: peaks.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: data.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: out.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: alphas.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: shot.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: shade.as_entire_binding() },
            ],
        });
        Ctx { snap: None, last: Vec::new(), held: Held::default(), size, peaks, data, params, out, read, planes, shot, shade, bind }
    }

    fn fits(&self, n: &Need) -> bool {
        let s = &self.size;
        s.planes >= n.planes && s.alphas >= n.alphas && s.data >= n.data && s.params >= n.params && s.peaks >= n.peaks && s.out >= n.out && s.shot >= n.shot && s.shade >= n.shade
    }
}

/// The passes of one render or of several, one after another, written down before anything is sent to the card.
#[derive(Default)]
pub(super) struct Job {
    /// the side of the picture being written down
    n: u32,
    /// the passes of each picture
    ops: Vec<Vec<(Pass, Params)>>,
    /// rasters (RGBA, 8 bits a channel) and masks (f32), in u32 words
    data: Vec<u8>,
    /// what lies in `data` already, by its address, and where (kept, so that the address stays its own): the looks of an
    /// icon share most of their rasters
    sent: HashMap<usize, (u32, Arc<dyn std::any::Any + Send + Sync>)>,
    peaks: u32,
    mask_off: Option<u32>,
    /// the first and the one past the last row the layer being drawn covers (None: only the card can say, as of a group)
    layer_rows: Option<[f32; 2]>,
    /// the pictures: where each starts in the card's result (in pixels) and its side
    outs: Vec<(u32, u32)>,
    out_len: u32,
    /// how many vec4s the planes of each picture take
    rooms: Vec<u64>,
    /// the 3D objects in them
    solids: Vec<crate::solid::Plan>,
}

impl Job {
    fn base(&self) -> Params {
        Params { n: self.n, has_mask: 0, mask_off: self.mask_off.unwrap_or(0), ..Params::default() }
    }

    fn op(&mut self, pass: Pass, p: Params) {
        if let Some(ops) = self.ops.last_mut() {
            ops.push((pass, p));
        }
    }

    fn zero(&mut self, dst: u32) {
        let p = Params { dst, ..self.base() };
        self.op(Pass::Zero, p);
    }

    fn copy(&mut self, src: u32, dst: u32) {
        let p = Params { src, dst, ..self.base() };
        self.op(Pass::Copy, p);
    }

    /// Where `bytes`, which `owner` holds, are in `data`: put there unless they are already.
    fn put(&mut self, bytes: &[u8], owner: Arc<dyn std::any::Any + Send + Sync>) -> u32 {
        let off = self.words();
        let (at, _) = self.sent.entry(bytes.as_ptr() as usize).or_insert((off, owner));
        if *at == off {
            self.data.extend_from_slice(bytes);
        }
        *at
    }

    fn words(&self) -> u32 {
        (self.data.len() / 4) as u32
    }

    /// `img` (straight alpha) on plane `dst`, its top left corner at `at`; `cut`: by the plate's mask.
    fn place(&mut self, img: &Arc<RgbaImage>, at: [i32; 2], dst: u32, cut: bool) {
        let off = self.put(img.as_raw(), img.clone());
        let p = Params { dst, m: img.width(), data_off: off, at_x: at[0], at_y: at[1], has_mask: cut as u32, ..self.base() };
        self.op(Pass::Place, p);
    }

    /// `blur` of iconrender.rs: three box passes across and down, from plane `src` into `dst` (neither T0 nor T1).
    fn blur(&mut self, src: u32, dst: u32, sigma: f32) {
        self.blur_by(src, dst, sigma, [Pass::Copy, Pass::BlurRow, Pass::Blur]);
    }

    /// `blur` on the planes of alpha.
    fn blur_alpha(&mut self, src: u32, dst: u32, sigma: f32) {
        self.blur_by(src, dst, sigma, [Pass::CopyAlpha, Pass::BlurRowA, Pass::BlurA]);
    }

    fn blur_by(&mut self, src: u32, dst: u32, sigma: f32, [copy, row, one]: [Pass; 3]) {
        if sigma < 0.3 {
            let p = Params { src, dst, ..self.base() };
            self.op(copy, p);
            return;
        }
        let bw = ((12.0 * sigma * sigma / 3.0 + 1.0).sqrt().round() as u32).max(1) | 1;
        let r = bw / 2;
        // (each pass turns the picture over: across, then down)
        if self.n <= if row == Pass::BlurRowA { 2048 } else { 512 } {
            for (s, d) in [(src, T0), (T0, dst)] {
                let p = Params { src: s, dst: d, r, ..self.base() };
                self.op(row, p);
            }
            return;
        }
        // (bigger: one box at a time, three times)
        for (s, d) in [(src, T0), (T0, T1), (T1, T0), (T0, T1), (T1, T0), (T0, dst)] {
            let p = Params { src: s, dst: d, r, ..self.base() };
            self.op(one, p);
        }
    }

    /// A 3D object traced over what is on plane `acc`, onto plane LAYER, and `acc` darkened by its shadow, as strong as
    /// `strength` (none when the plan has none). What a layer's glass uses later is free before it: the ground lies in NRM
    /// (blurred in BEV), the shadow in B1.
    fn solid(&mut self, acc: u32, plan: crate::solid::Plan, strength: f32, masked: bool) {
        let k = self.solids.len() as u32;
        let base = Params { flag: k, ..self.base() };
        let on = |p: crate::solid::Points, to: Params| Params { at_x: p.x as i32, at_y: p.y as i32, m: p.cols, dy: p.rows, r: p.step, ..to };
        self.op(Pass::Ground, Params { src: acc, dst: NRM, ..base });
        if plan.clear {
            let r = crate::solid::soft_radius(self.n as usize) as u32;
            for (src, dst) in [(NRM, T0), (T0, T1), (T1, T0), (T0, T1), (T1, T0), (T0, BEV)] {
                self.op(Pass::Blur, Params { src, dst, r, flag: 1, ..base });
            }
            self.op(Pass::HueRows, Params { src: NRM, dst: T0, ..base });
            self.op(Pass::Hue, Params { src: T0, dst: T1, ..base });
        }
        self.op(Pass::Object, on(plan.object, Params { dst: LAYER, ..base }));
        if plan.fringe > 0.0 {
            let n = self.n as f32;
            self.op(Pass::TakeAlpha, Params { src: LAYER, dst: AB1, ..base });
            let r = (n / 70.0).max(1.0) as u32;
            self.op(Pass::BlurA, Params { src: AB1, dst: T0, r, ..base });
            self.op(Pass::BlurA, Params { src: T0, dst: AB2, r, ..base });
            self.op(Pass::SolidEdge, Params { src: AB1, src2: AB2, dst: LAYER, fringe: plan.fringe, r: (n / 128.0).max(1.0).round() as u32, ..base });
        }
        if let Some((points, _, r, part)) = plan.shadow {
            self.op(Pass::Cast, on(points, Params { dst: B1, ..base }));
            for (src, dst) in [(B1, T0), (T0, T1), (T1, T0), (T0, B1)] {
                self.op(Pass::Blur, Params { src, dst, r, flag: 2, ..base });
            }
            self.op(Pass::Darken, Params { src: B1, dst: acc, r: part, shadow_amount: strength, has_mask: (masked && self.mask_off.is_some()) as u32, ..base });
        }
        self.solids.push(plan);
    }

    /// `composite` of iconrender.rs: the layer in plane LAYER put on plane `acc`, with its glass. `cut`: the layer is cut
    /// by the mask already.
    fn composite(&mut self, acc: u32, p: &Props, masked: bool, cut: bool, tune: &GlassTune) {
        let n = self.n as usize;
        let nf = n as f32;
        let pk = self.peaks;
        self.peaks += 4;
        let g = p.glass;
        let glass = g.enabled;
        let has_mask = (masked && self.mask_off.is_some()) as u32;
        let (lx, ly) = tune.light_dir();
        let sharp = tune.sharp.clamp(0.25, 2.5);
        let sharp01 = ((sharp - 0.25) / 2.25).clamp(0.0, 1.0);
        let unit = nf / 128.0;
        let base = Params {
            dst: acc,
            src: LAYER,
            has_mask,
            pk,
            blend: p.blend.code() as u32,
            opacity: p.opacity,
            see_through: if glass { TRANSLUCENT_FADE * g.translucency } else { 0.0 },
            tr_top: self.layer_rows.map_or(0.0, |r| r[0]),
            tr_span: self.layer_rows.map_or(0.0, |r| (r[1] - r[0]).max(1.0)),
            hue_mix: tune.hue_mix,
            edge_dark: tune.edge_dark,
            inner_dark: tune.inner_dark,
            glow: g.glow,
            shadow_amount: g.shadow_amount,
            bevel: g.bevel,
            inner_shadow: g.inner_shadow,
            specular: g.specular,
            bend_out: nf * 0.11 * g.refraction,
            bend_in: nf * 0.05 * g.refraction * tune.inner_bend,
            // (a fringe asked for splits what is behind much more)
            dispersion: tune.dispersion * (1.0 + 6.0 * g.fringe),
            exterior: g.exterior,
            fringe: g.fringe,
            lx,
            ly,
            sharp01,
            edge_line: tune.edge_line,
            soft_light: tune.soft_light,
            edge_sharp: tune.edge_sharp,
            rim: g.specular * tune.rim * 1.3 * p.opacity,
            sheen: g.specular * 0.05 * tune.sheen * p.opacity,
            fade: nf * 0.035,
            ..self.base()
        };
        if self.layer_rows.is_none() && base.see_through > 0.0 {
            self.op(Pass::Rows, base);
        }
        if has_mask != 0 && !cut {
            self.op(Pass::MaskMul, Params { dst: LAYER, ..base });
        }
        // (where the layer is: its bent copy is drawn into another plane)
        let mut layer = LAYER;
        if glass {
            self.op(Pass::TakeAlpha, Params { dst: LAYER, ..base });
        }
        let slope = glass && (g.specular > 0.0 || g.refraction > 0.0 || g.inner_shadow > 0.0);
        if slope {
            let bezel = (0.09 * nf * tune.lens_width.clamp(0.2, 3.0)).max(2.0);
            self.blur_alpha(LAYER, AB1, bezel * 0.45);
            self.op(Pass::Hill, Params { src: AB1, dst: NRM, fade: bezel, ..base });
        }
        if glass && g.bevel > 0.0 {
            self.blur_alpha(LAYER, AB1, nf * (0.008 + 0.06 * g.bevel_width.clamp(0.0, 1.0)) / sharp);
            self.op(Pass::BevelSlope, Params { src: AB1, dst: BEV, ..base });
        }
        if glass && g.glow > 0.0 {
            self.blur(LAYER, B1, nf * 0.05);
            self.op(Pass::Glow, Params { src: B1, ..base });
        }
        if glass && g.shadow != ShadowKind::None && g.shadow_amount > 0.0 {
            let sigma = nf * 0.03 * tune.shadow_soft;
            // (a shadow in the layer's own colours needs those too)
            let own = g.shadow == ShadowKind::Chromatic;
            if own {
                self.blur(LAYER, B1, sigma);
            } else {
                self.blur_alpha(LAYER, AB1, sigma);
            }
            let dy = (nf * 0.025 * tune.shadow_dist).round() as u32;
            self.op(Pass::Shadow, Params { src: if own { B1 } else { AB1 }, dy, flag: own as u32, ..base });
        }
        if glass && g.blur > 0.0 {
            self.blur(acc, B1, nf * 0.045 * g.blur);
            self.op(Pass::Frost, Params { src: B1, src2: LAYER, ..base });
        }
        if glass && g.refraction > 0.0 && slope {
            self.copy(acc, B1);
            self.op(Pass::Refract, Params { src: B1, src2: LAYER, src3: NRM, ..base });
            self.op(Pass::InnerBend, Params { src: LAYER, src3: NRM, dst: B1, ..base });
            layer = B1;
        }
        self.op(Pass::PutLayer, Params { src: layer, ..base });
        if glass && (g.bevel > 0.0 || g.inner_shadow > 0.0) {
            if g.inner_shadow > 0.0 {
                self.blur_alpha(LAYER, AB1, 0.04 * nf * tune.lens_width.clamp(0.2, 3.0));
            }
            let flag = (g.bevel > 0.0) as u32 | (((g.inner_shadow > 0.0) as u32) << 1);
            self.op(Pass::Bevel, Params { src2: BEV, src3: AB1, flag, ..base });
        }
        if glass && g.specular > 0.0 && slope {
            self.blur_alpha(LAYER, AB1, 10.0 * unit.max(0.25));
            self.blur_alpha(LAYER, AB2, ((1.6 + (0.55 - 1.6) * sharp01) * unit * tune.edge_width).max(0.6));
            self.op(Pass::Specular, Params { src2: NRM, src3: AB1, src4: AB2, ..base });
        }
        if glass && g.fringe > 0.0 {
            self.blur_alpha(LAYER, AB1, (1.1 * unit).max(0.6));
            self.op(Pass::Fringe, Params { src: AB1, src2: NRM, flag: slope as u32, ..base });
        }
    }
}

/// How many pictures a document can need drawn on at once: the icon, and one more for each level of groups.
fn depth(nodes: &[Node]) -> u32 {
    nodes.iter().map(|n| if let Kind::Group(g) = &n.kind { 1 + depth(&g.children) } else { 0 }).max().unwrap_or(0)
}

/// `draw_node` of iconrender.rs, written into `job`; `level` is the plane drawn on (above ACC).
fn draw_node(r: &mut Renderer, job: &mut Job, node: &Node, doc: &IconDoc, app: Appearance, level: u32, place: Place, masked: bool) {
    let mut p = effective_props(node, app);
    if !p.visible {
        return;
    }
    if let Kind::Layer(_) = node.kind {
        p.glass = r.dressed(p.glass, app);
    }
    p.glass = if r.flat { primitive_glass(p.glass) } else { r.tune.apply(p.glass) };
    let nf = job.n as f32;
    match &node.kind {
        Kind::Layer(layer) if crate::solid::Solid::is(&layer.svg) => {
            let Some((s, view)) = r.solid_of(layer, &p, app, job.n as usize, place) else { return };
            let Some(plan) = crate::solid::plan(&s, &view, job.n as usize) else { return };
            job.solid(ACC + level, plan, r.solid_shadow(&p), masked);
            job.layer_rows = None;
            let tune = r.tune;
            // (without the glass it is just put on)
            let p = if p.glass.enabled { p } else { Props { blend: Blend::Normal, ..p } };
            job.composite(ACC + level, &p, masked, false, &tune);
        }
        Kind::Layer(layer) => {
            let k = p.scale * place.scale;
            let m = (nf * k).round().clamp(8.0, 2.0 * nf.max(512.0)) as u32;
            let img = r.raster(layer, &p, doc, app, m);
            let off = [p.offset[0] * nf * place.scale + place.off[0], p.offset[1] * nf * place.scale + place.off[1]];
            let at = [(nf / 2.0 + off[0] - m as f32 / 2.0).round() as i32, (nf / 2.0 + off[1] - m as f32 / 2.0).round() as i32];
            let cut = masked && job.mask_off.is_some();
            job.place(&img, at, LAYER, cut);
            // the rows the picture covers, for the gradient of the translucency
            let w = img.width() as usize;
            let raw = img.as_raw();
            let filled = |y: usize| raw[y * w * 4..(y + 1) * w * 4].chunks_exact(4).any(|c| c[3] != 0);
            if let Some(y0) = (0..img.height() as usize).find(|&y| filled(y)) {
                let y1 = (y0..img.height() as usize).rev().find(|&y| filled(y)).unwrap_or(y0) + 1;
                job.layer_rows = Some([(y0 as i32 + at[1]) as f32, (y1 as i32 + at[1]) as f32]);
            }
            let tune = r.tune;
            job.composite(ACC + level, &p, masked, cut, &tune);
        }
        Kind::Group(g) => {
            let plain = (p.opacity - 1.0).abs() < 1e-4 && p.blend == Blend::Normal && (p.scale - 1.0).abs() < 1e-4 && p.offset == [0.0, 0.0];
            let combined = p.glass_mode == GlassMode::Combined && p.glass.enabled;
            if plain && !combined {
                for c in &g.children {
                    draw_node(r, job, c, doc, app, level, place, masked);
                }
                return;
            }
            let inner = ACC + level + 1;
            job.zero(inner);
            for c in &g.children {
                draw_node(r, job, c, doc, app, level + 1, Place { scale: 1.0, off: [0.0, 0.0] }, false);
            }
            let s = p.scale * place.scale;
            let off = [p.offset[0] * nf * place.scale + place.off[0], p.offset[1] * nf * place.scale + place.off[1]];
            if (s - 1.0).abs() < 1e-4 && off[0].abs() < 1e-3 && off[1].abs() < 1e-3 {
                job.copy(inner, LAYER);
            } else {
                let tp = Params { src: inner, dst: LAYER, scale: s, off_x: off[0], off_y: off[1], ..job.base() };
                job.op(Pass::Transform, tp);
            }
            job.layer_rows = None;
            let own = if combined { p } else { Props { glass: Glass { enabled: false, ..p.glass }, ..p } };
            let tune = r.tune;
            job.composite(ACC + level, &own, masked, false, &tune);
        }
    }
}

/// Whether pictures are drawn on the graphics card (there is one, and it is to be used).
pub(super) fn there() -> bool {
    gpu().is_some()
}

/// `Renderer::render` for the graphics card, written into `job` after the pictures that are there already (`run` draws
/// them all); false when there is no card or the picture is too big for it, and the processor draws it.
pub(super) fn write(r: &mut Renderer, job: &mut Job, doc: &IconDoc, app: Appearance, n: u32) -> bool {
    let Some(g) = gpu() else { return false };
    // (the tracer's kernels take the driver seconds the first time: compiled on the side, the processor draws until then)
    let solid = doc.layers().iter().any(|l| matches!(&l.kind, Kind::Layer(l) if crate::solid::Solid::is(&l.svg)));
    if solid && !crate::solid::ready_on(&g.tracer) {
        return false;
    }
    let room = n as u64 * n as u64 * (ACC + 1 + depth(&doc.nodes)) as u64;
    if room * 16 > g.max_buffer {
        return false;
    }
    job.n = n;
    job.mask_off = None;
    job.layer_rows = Some([0.0, 1.0]);
    job.rooms.push(room);
    job.ops.push(Vec::new());
    let fit = plate_fit();
    let bg = r.plate_for(doc, app);
    if bg.shape != Shape::None {
        let mask = r.mask(bg.shape, n);
        job.mask_off = Some(job.put(bytemuck::cast_slice(&mask[..]), mask.clone()));
    }
    match r.backdrop.clone() {
        Some(bd) if !r.bare => {
            let img = if bd.width() == n { bd.clone() } else { r.backdrop_at(bd.clone(), n) };
            job.place(&img, [0, 0], ACC, false);
        }
        _ => job.zero(ACC),
    }
    // the plate (an empty one changes nothing, so it is not put on)
    let (ptop, pbottom) = match bg.fill {
        FillKind::Solid => (bg.top, bg.top),
        FillKind::System if app.is_dark() => (DARK_BASE_TOP, DARK_BASE_BOTTOM),
        FillKind::System => ([1.0, 1.0, 1.0], [0.90, 0.91, 0.94]),
        FillKind::Auto => (bg.top.map(|v| v + (1.0 - v) * 0.22), bg.top.map(|v| v * 0.92)),
        _ => (bg.top, bg.bottom),
    };
    if bg.fill != FillKind::None && !r.bare {
        let pp = Params { dst: LAYER, has_mask: job.mask_off.is_some() as u32, top: ptop, bottom: pbottom, plate_top: n as f32 * (1.0 - fit) / 2.0, plate_span: n as f32 * fit, ..job.base() };
        job.op(Pass::Plate, pp);
        // (the plate covers the rows its mask does)
        job.layer_rows = Some([0.0, n as f32]);
        if bg.shape != Shape::None {
            let mask = r.mask(bg.shape, n);
            let filled = |y: usize| mask[y * n as usize..(y + 1) * n as usize].iter().any(|&a| a > 0.0);
            if let Some(y0) = (0..n as usize).find(|&y| filled(y)) {
                let y1 = (y0..n as usize).rev().find(|&y| filled(y)).unwrap_or(y0) + 1;
                job.layer_rows = Some([y0 as f32, y1 as f32]);
            }
        }
        let plate_glass = if r.flat { primitive_glass(bg.glass) } else { r.tune.apply(bg.glass) };
        let tune = r.tune.for_plate();
        job.composite(ACC, &Props { glass: plate_glass, ..Props::default() }, false, false, &tune);
    }
    for node in &doc.nodes {
        draw_node(r, job, node, doc, app, 0, Place { scale: fit, off: [0.0, 0.0] }, true);
    }
    let mut pp = Params { src: ACC, data_off: job.out_len, ..job.base() };
    if let Some((shape, amount, (lx, ly))) = r.edge(doc, app).filter(|_| n >= 8) {
        let blurs = r.mask_blurs(shape, n);
        let mut put = |v: &[f32]| job.put(bytemuck::cast_slice(v), blurs.clone());
        (pp.flag, pp.rim, pp.lx, pp.ly) = (1, amount, lx, ly);
        (pp.src2, pp.src3) = (put(&blurs.0), put(&blurs.1));
    }
    job.op(Pass::Pack, pp);
    job.outs.push((job.out_len, n));
    job.out_len += n * n;
    true
}

/// How many jobs are on the card at a time, and the threads that have one there or wait for their turn.
const TURN_COUNT: usize = 2;
static WAITING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Whether a thread of a theme build that came with a job now would be sent away (see `run`).
pub(super) fn busy() -> bool {
    WAITING.load(std::sync::atomic::Ordering::SeqCst) > TURN_COUNT
}

/// The pictures written down in `job`, drawn by the card in one go (a trip to it and back takes as long as a small picture's
/// passes, so many pictures at once are much quicker than one by one). None when the card can not, or when `share` and it
/// has enough to do: the processor draws them.
pub(super) fn run(job: Job, share: bool) -> Option<Vec<RgbaImage>> {
    use std::sync::atomic::Ordering::SeqCst;
    // (nothing to draw: the card is not even opened, for a renderer that is kept on the processor)
    if job.outs.is_empty() {
        return Some(Vec::new());
    }
    let g = gpu()?;
    let mut data = job.data;
    data.resize(data.len().next_multiple_of(4), 0);
    // the pictures side by side, as many as the room for their planes allows, then the next ones in the same room. The same
    // pass of all that have come to it is one dispatch (the sizes and the looks of an icon go through nearly the same passes):
    // a small picture's pass is over long before the card has turned to the next
    let mut steps: Vec<(Pass, u32, u32, u32)> = Vec::new();
    let mut params: Vec<Params> = Vec::new();
    let (mut from, mut planes, mut alphas) = (0, 0u64, 0u64);
    while from < job.ops.len() {
        let (mut to, mut room, mut aroom) = (from, 0u64, 0u64);
        let mut bases = Vec::new();
        while to < job.ops.len() && (to == from || room + job.rooms[to] <= SIDE_BY_SIDE) {
            bases.push((room as u32, aroom as u32));
            room += job.rooms[to];
            aroom += job.outs[to].1 as u64 * job.outs[to].1 as u64 * ALPHAS;
            to += 1;
        }
        (planes, alphas) = (planes.max(room), alphas.max(aroom));
        let mut next = vec![0usize; to - from];
        loop {
            // the pass the most pictures wait for; of several such, the one of the picture furthest behind
            let mut waiting = [(0usize, usize::MAX); ENTRIES.len()];
            for (k, &at) in next.iter().enumerate() {
                if let Some((pass, _)) = job.ops[from + k].get(at) {
                    let w = &mut waiting[*pass as usize];
                    *w = (w.0 + 1, w.1.min(at));
                }
            }
            let Some(which) = (0..ENTRIES.len()).filter(|&k| waiting[k].0 > 0).max_by_key(|&k| (waiting[k].0, std::cmp::Reverse(waiting[k].1))) else { break };
            let (first, mut side, mut pass) = (params.len(), 0, Pass::Zero);
            for (k, at) in next.iter_mut().enumerate() {
                let Some((p, set)) = job.ops[from + k].get(*at).filter(|o| o.0 as usize == which) else { continue };
                // (the tracer leaves one object at a time)
                if params.len() - first == if matches!(p, Pass::Object | Pass::Cast) { 1 } else { AT_ONCE } {
                    break;
                }
                params.push(Params { base: bases[k].0, abase: bases[k].1, ..*set });
                (side, pass) = (side.max(set.n), *p);
                *at += 1;
            }
            steps.push((pass, first as u32, (params.len() - first) as u32, side));
        }
        from = to;
    }
    // (every dispatch sees `AT_ONCE` of them)
    params.resize(params.len() + AT_ONCE, Params::default());
    let params: &[u8] = bytemuck::cast_slice(&params);
    let most = |of: fn(&crate::solid::Plan) -> Option<crate::solid::Points>| job.solids.iter().filter_map(of).map(|p| p.cols as u64 * p.rows as u64).max().unwrap_or(0);
    let need = Need { planes, alphas, data: data.len() as u64, params: params.len() as u64, peaks: job.peaks.max(4) as u64, out: job.out_len as u64, shot: most(|p| Some(p.object)), shade: most(|p| p.shadow.map(|s| s.0)) };
    if need.planes * 16 > g.max_buffer || need.data > g.max_buffer || need.out * 4 > g.max_buffer {
        return None;
    }
    // two jobs on the card at a time, one being drawn and the next one already sent, so that it does not stand idle while a
    // result is read back; more waiting on it at once spin in the driver and slow everything down. Of the threads of a theme
    // build one more waits for its turn, and the others go on on the processor
    static TURNS: [std::sync::Mutex<Option<Ctx>>; TURN_COUNT] = [const { std::sync::Mutex::new(None) }; TURN_COUNT];
    let ahead = WAITING.fetch_add(1, SeqCst);
    if share && ahead > TURN_COUNT {
        WAITING.fetch_sub(1, SeqCst);
        return None;
    }
    let free = TURNS.iter().find_map(|t| match t.try_lock() {
        Ok(turn) => Some(turn),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => None,
    });
    let mut kept = free.unwrap_or_else(|| TURNS[ahead % TURN_COUNT].lock().unwrap_or_else(|e| e.into_inner()));
    // (a big picture alone, as the editor draws them: what is the same as in the last one is not drawn again)
    let marks = if job.ops.len() == 1 && job.outs[0].1 >= 256 { signatures(&job.ops[0], &job.sent, &job.solids) } else { Vec::new() };
    let held = if marks.is_empty() { Held::default() } else { Arc::new(job.sent.into_values().map(|s| s.1).chain(job.solids.iter().map(|s| s.flat.clone() as Arc<dyn std::any::Any + Send + Sync>)).collect()) };
    let drawn = draw(g, &mut kept, &need, &steps, params, &data, &job.outs, &job.solids, marks, held);
    drop(kept);
    WAITING.fetch_sub(1, SeqCst);
    drawn
}

/// A mark for each pass of a picture, the same only when the pass does the same: its parameters, and the addresses of the
/// rasters, masks and triangles it reads (which must be held as long as the marks are).
fn signatures(ops: &[(Pass, Params)], sent: &HashMap<usize, (u32, Arc<dyn std::any::Any + Send + Sync>)>, solids: &[crate::solid::Plan]) -> Vec<u64> {
    let address: HashMap<u32, usize> = sent.iter().map(|(at, (off, _))| (*off, *at)).collect();
    ops.iter()
        .map(|(pass, p)| {
            hash_of(&[&|h| {
                (*pass as u32).hash(h);
                bytemuck::bytes_of(p).hash(h);
                if p.has_mask != 0 {
                    address.get(&p.mask_off).hash(h);
                }
                if *pass == Pass::Place {
                    address.get(&p.data_off).hash(h);
                }
                if matches!(pass, Pass::Object | Pass::Cast) {
                    let s = &solids[p.flag as usize];
                    (Arc::as_ptr(&s.flat) as usize, s.shadow.map(|s| s.1)).hash(h);
                    biformis::bytes(&[s.setup]).hash(h);
                    biformis::bytes(&s.objects).hash(h);
                    biformis::bytes(&s.lamps).hash(h);
                }
            }])
        })
        .collect()
}

/// Whether the `Place` whose parameters are at `at` puts a layer on its plane (not the wallpaper under the icon).
fn layer_of(params: &[u8], at: u32) -> bool {
    bytemuck::pod_read_unaligned::<Params>(&params[at as usize * STEP as usize..][..STEP as usize]).dst == LAYER
}

/// The trees and triangles of the objects drawn last, on the card.
fn on_card(g: &biformis::Gpu, flat: &Arc<crate::solid::Flat>) -> Arc<[wgpu::Buffer; 3]> {
    type Kept = (Arc<crate::solid::Flat>, Arc<[wgpu::Buffer; 3]>);
    static KEPT: std::sync::Mutex<Vec<Kept>> = std::sync::Mutex::new(Vec::new());
    let mut kept = KEPT.lock().unwrap();
    if let Some((_, b)) = kept.iter().find(|k| Arc::ptr_eq(&k.0, flat)) {
        return b.clone();
    }
    let b = Arc::new([g.upload(biformis::bytes(&flat.nodes)), g.upload(biformis::bytes(&flat.tris)), g.upload(biformis::bytes(&flat.shades))]);
    if kept.len() >= 12 {
        kept.remove(0);
    }
    kept.push((flat.clone(), b.clone()));
    b
}

/// The tracer's kernel for object `s` (or its shadow) as a step of `pass`; `p`: the parameters of the pass that puts what it
/// leaves on a plane.
fn trace(g: &Gpu, ctx: &Ctx, pass: &mut wgpu::ComputePass<'_>, s: &crate::solid::Plan, p: &Params, shadow: bool) -> Result<(), String> {
    use crate::solid::kernels::{light, pixel};
    let biformis::Device::Gpu(t) = &g.tracer else { return Err("no card".into()) };
    let flat = on_card(t, &s.flat);
    let [nodes, tris, shades] = &*flat;
    let at = |plane: u32| p.base + plane * p.n * p.n;
    let mut setup = s.setup;
    (setup.x0, setup.y0, setup.cols, setup.step) = (p.at_x as u32, p.at_y as u32, p.m, p.r);
    (setup.sharp_at, setup.soft_at, setup.hue_at) = (at(NRM), at(if s.clear { BEV } else { NRM }), if s.clear { at(T1) } else { u32::MAX });
    setup.rays = s.shadow.map_or(0, |s| s.1);
    let objects = t.upload(biformis::bytes(&s.objects));
    let setup = t.upload(biformis::bytes(&[setup]));
    let count = p.m * p.dy;
    if shadow {
        return t.dispatch(pass, &light::KERNEL, count, &[nodes, tris, &objects, &setup], &ctx.shade, &Default::default());
    }
    let lamps = t.upload(biformis::bytes(&s.lamps));
    t.dispatch(pass, &pixel::KERNEL, count, &[nodes, tris, shades, &objects, &ctx.planes, &lamps, &setup], &ctx.shot, &Default::default())
}

fn draw(g: &Gpu, kept: &mut Option<Ctx>, need: &Need, steps: &[(Pass, u32, u32, u32)], params: &[u8], data: &[u8], outs: &[(u32, u32)], solids: &[crate::solid::Plan], marks: Vec<u64>, held: Held) -> Option<Vec<RgbaImage>> {
    if !kept.as_ref().is_some_and(|c| c.fits(need)) {
        let since = std::time::Instant::now();
        let old = kept.take().map(|c| c.size);
        *kept = Some(Ctx::new(g, need, old));
        prof(1, since);
    }
    let ctx = kept.as_mut()?;
    let since = std::time::Instant::now();
    g.queue.write_buffer(&ctx.params, 0, params);
    if !data.is_empty() {
        g.queue.write_buffer(&ctx.data, 0, data);
    }
    let mut enc = g.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("icon") });
    enc.clear_buffer(&ctx.peaks, 0, None);
    // where the picture parts from the last one, and the last layer that begins before that: what is there then is kept, for
    // the next picture (a layer begins by being put on its plane: until then all there is lies on ACC and up, and an
    // object's ground)
    let side = outs.first().map_or(0, |o| o.1 as u64);
    let plane = side * side * 16;
    let same = |old: &[u64]| old.iter().zip(&marks).take_while(|(a, b)| a == b).count();
    // (from, to, how much) in the planes and in what is kept of them
    let top = need.planes * 16;
    let parts = [(NRM as u64 * plane, 0, plane * 2), (T1 as u64 * plane, plane * 2, 16), (ACC as u64 * plane, plane * 2 + 16, top.saturating_sub(ACC as u64 * plane))];
    let size: u64 = parts.iter().map(|p| p.2).sum();
    let from = ctx.snap.as_ref().filter(|s| !marks.is_empty() && s.plane == plane && s.planes.size() == size && same(&s.before) == s.before.len()).map_or(0, |s| s.before.len());
    let parted = same(&ctx.last);
    let keep_at = (from + 1..parted.min(steps.len().saturating_sub(1)) + 1).rev().find(|&k| matches!(steps[k].0, Pass::Object) || (steps[k].0 == Pass::Place && layer_of(params, steps[k].1)));
    if let Some(s) = ctx.snap.as_ref().filter(|_| from > 0) {
        parts.iter().for_each(|&(at, kept, len)| enc.copy_buffer_to_buffer(&s.planes, kept, &ctx.planes, at, len));
    }
    let made = keep_at.map(|k| {
        let old = ctx.snap.take().map(|s| s.planes).filter(|b| b.size() == size);
        // (it is read above and written below, one after the other)
        let planes = old.unwrap_or_else(|| g.device.create_buffer(&wgpu::BufferDescriptor { label: Some("icon kept"), size, usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }));
        (k, Snap { before: marks[..k].to_vec(), plane, held: held.clone(), planes })
    });
    let cut = made.as_ref().map_or(from, |m| m.0);
    for part in [&steps[from..cut], &steps[cut..]] {
        if let Some((k, snap)) = &made {
            if std::ptr::eq(part.as_ptr(), steps[*k..].as_ptr()) {
                parts.iter().for_each(|&(at, kept, len)| enc.copy_buffer_to_buffer(&ctx.planes, at, &snap.planes, kept, len));
            }
        }
        if part.is_empty() {
            continue;
        }
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("icon"), timestamp_writes: None });
        for &(which, first, count, n) in part {
            if matches!(which, Pass::Object | Pass::Cast) {
                let p: Params = bytemuck::pod_read_unaligned(&params[first as usize * STEP as usize..][..STEP as usize]);
                if let Err(e) = trace(g, ctx, &mut pass, &solids[p.flag as usize], &p, which == Pass::Cast) {
                    eprintln!("[icons] a 3D object could not be traced on the card: {e}");
                    return None;
                }
            }
            pass.set_pipeline(&g.pipelines[which as usize]);
            pass.set_bind_group(0, &ctx.bind, &[first * STEP as u32]);
            match which {
                Pass::Blur | Pass::BlurA => pass.dispatch_workgroups(n.div_ceil(64), n, count),
                Pass::BlurRow | Pass::BlurRowA => pass.dispatch_workgroups(n, 1, count),
                Pass::HueRows => pass.dispatch_workgroups(n.div_ceil(64), 1, count),
                Pass::Hue => pass.dispatch_workgroups(1, 1, count),
                _ => pass.dispatch_workgroups(n.div_ceil(8), n.div_ceil(8), count),
            }
        }
    }
    if let Some((_, snap)) = made {
        ctx.snap = Some(snap);
    }
    if !marks.is_empty() {
        ctx.held = held;
        ctx.last = marks;
    }
    let bytes = need.out * 4;
    enc.copy_buffer_to_buffer(&ctx.out, 0, &ctx.read, 0, bytes);
    let done = g.queue.submit([enc.finish()]);
    let slice = ctx.read.slice(..bytes);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = g.device.poll(wgpu::PollType::WaitForSubmissionIndex(done));
    rx.recv().ok()?.ok()?;
    let all = slice.get_mapped_range();
    let imgs = outs.iter().map(|&(at, n)| RgbaImage::from_raw(n, n, all[at as usize * 4..(at + n * n) as usize * 4].to_vec())).collect();
    drop(all);
    ctx.read.unmap();
    prof(2, since);
    imgs
}
