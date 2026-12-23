//! The icon renderer on the graphics card. `render` does what `Renderer::render` does on the processor, step for step (the
//! passes are in glass.wgsl): the layers are still rasterised from their SVG here, but placing them, the glass and putting
//! them together are compute passes, all of one icon in one submission, and only the finished picture comes back. Several pictures (an icon in every
//! look and size, for a theme) go in one submission too (`Renderer::render_many`).
//!
//! Which card is used, if any, is the engine's to say (`engine::Card`). An integrated one is slower at this than the
//! processor's cores (Intel UHD of a 12450HX: 42 s for a theme of 500 icons, the processor 27 s, an RTX 3050 6 s).

use super::*;
use crate::engine::Shelf;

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
    BlurStripA,
}

const ENTRIES: [&str; 33] = ["zero", "copy", "place", "plate", "transform", "mask_mul", "blur", "blur_row", "hill", "bevel_slope", "glow", "shadow", "frost", "bend_behind", "inner_bend", "put_layer", "bevel", "specular", "pack", "fringe", "blur_row_a", "blur_a", "take_alpha", "copy_alpha", "rows", "ground", "hue_rows", "hue", "object", "cast_shadow", "darken", "solid_edge", "blur_strip_a"];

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

/// Alphas a job asks to be kept (`Wanted`) are planes numbered from here, until `Alphas::settle` says where they are.
const KEPT: u32 = 1 << 16;

/// The most room the kept alphas take on the card, in bytes.
const KEPT_ROOM: u64 = 256 << 20;

/// The card, with all that is ready on it.
pub(crate) struct Gpu {
    name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    pipelines: Vec<wgpu::ComputePipeline>,
    max_buffer: u64,
    /// the same card for the 3D tracer's kernels
    pub tracer: biformis::Device,
    compiled: std::sync::Once,
    /// two jobs on the card at a time, one being drawn and the next one already sent, so that it does not stand idle while a
    /// result is read back; more waiting on it at once spin in the driver and slow everything down. Of the threads of a theme
    /// build one more waits for its turn, and the others go on on the processor
    turns: [std::sync::Mutex<Option<Ctx>>; TURN_COUNT],
    /// the threads that have a job there or wait for their turn
    waiting: std::sync::atomic::AtomicUsize,
    /// the trees and triangles of the objects drawn last, on the card (by their address, held with them)
    solids: Shelf<usize, (Arc<crate::solid::Flat>, Arc<[wgpu::Buffer; 3]>)>,
}

/// What a device must be asked for with, of what `adapter` has.
pub(crate) fn limits(adapter: &wgpu::Adapter) -> wgpu::Limits {
    let has = adapter.limits();
    wgpu::Limits { max_storage_buffer_binding_size: has.max_storage_buffer_binding_size, max_buffer_size: has.max_buffer_size, ..wgpu::Limits::default() }
}

impl Gpu {
    /// The dedicated card, or `any` there is.
    pub fn new(any: bool) -> Result<Gpu, String> {
        // (Vulkan only: the dedicated card is reached through it, and asking for every backend loads the GL drivers too,
        // which takes longer than drawing a whole icon)
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..Default::default() });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })).map_err(|e| e.to_string())?;
        let info = adapter.get_info();
        if !any && info.device_type != wgpu::DeviceType::DiscreteGpu {
            return Err(format!("no dedicated graphics card ({} is slower at this than the processor)", info.name));
        }
        let required = limits(&adapter);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("icons"), required_limits: required, ..Default::default() })).map_err(|e| e.to_string())?;
        Ok(Gpu::on(device, queue, info))
    }

    /// The card of a program that has opened it already.
    pub fn on(device: wgpu::Device, queue: wgpu::Queue, info: wgpu::AdapterInfo) -> Gpu {
        let has = device.limits();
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
        Gpu { tracer, name: info.name, max_buffer: (has.max_storage_buffer_binding_size as u64).min(has.max_buffer_size), device, queue, layout, pipelines, compiled: std::sync::Once::new(), turns: Default::default(), waiting: Default::default(), solids: Shelf::new(12) }
    }

    /// An empty square texture for a live picture.
    pub fn texture(&self, side: u32) -> wgpu::Texture {
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("live picture"),
            size: wgpu::Extent3d { width: side, height: side, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[wgpu::TextureFormat::Rgba8UnormSrgb],
        })
    }

    /// Puts a picture the processor has drawn into a texture of its size.
    pub fn fill(&self, texture: &wgpu::Texture, img: &RgbaImage) {
        self.queue.write_texture(texture.as_image_copy(), img.as_raw(), wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(img.width() * 4), rows_per_image: None }, texture.size());
    }

    /// A texture's pixels, for the tests.
    #[cfg(test)]
    pub fn read(&self, texture: &wgpu::Texture) -> Vec<u8> {
        let (n, row) = (texture.width(), row_of(texture.width()) * 4);
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (row * n) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(texture.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None } }, texture.size());
        self.queue.submit([enc.finish()]);
        buf.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
        self.device.poll(wgpu::PollType::Wait).unwrap();
        let all = buf.slice(..).get_mapped_range();
        all.chunks(row as usize).flat_map(|r| r[..n as usize * 4].to_vec()).collect()
    }

    /// The card's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Whether the tracer's kernels are compiled; if not, the card does so on the side from now on.
    pub fn traces(&self) -> bool {
        use crate::solid::kernels::{light, pixel};
        let biformis::Device::Gpu(t) = &self.tracer else { return false };
        self.compiled.call_once(|| {
            t.warm(&pixel::KERNEL);
            t.warm(&light::KERNEL);
        });
        t.ready(&pixel::KERNEL) && t.ready(&light::KERNEL)
    }

    /// Whether a thread of a theme build that came with a job now would be sent away (see `run`).
    pub fn busy(&self) -> bool {
        self.waiting.load(std::sync::atomic::Ordering::SeqCst) > TURN_COUNT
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

/// The blurred alpha of a layer. It hangs on where the layer is and on nothing of the light, so it stays on the card for the
/// next picture: with the light moving, three quarters of the time went to blurring the same shapes again.
struct Wanted {
    /// the raster (by its address), its place and how much it is blurred
    key: u64,
    /// what `key` names by its address
    held: Vec<Piece>,
    /// the plane it goes to when there is no room to keep it
    spare: u32,
    /// the passes that make it
    made_by: std::ops::Range<usize>,
}

struct Kept {
    key: u64,
    #[allow(dead_code)]
    held: Vec<Piece>,
    used: u64,
}

/// The kept alphas of a context: planes of its `alphas` after the first `ALPHAS`.
#[derive(Default)]
struct Alphas {
    n: u32,
    slots: Vec<Option<Kept>>,
    clock: u64,
    /// those the job at hand makes, and with which pass
    fresh: Vec<(usize, usize)>,
}

impl Alphas {
    /// How many planes there are to keep `n` x `n` alphas in, of `wanted`.
    fn room(n: u32, wanted: usize) -> u64 {
        (KEPT_ROOM / (n as u64 * n as u64 * 4)).min(wanted as u64)
    }

    /// Gives every alpha the job wants its plane, and drops the passes that make what is there already. Returns for each
    /// pass left a mark of the alphas it names.
    fn settle(&mut self, job: &mut Job, slots: usize) -> Vec<u64> {
        if self.n != job.n || self.slots.len() != slots {
            (self.n, self.slots) = (job.n, (0..slots).map(|_| None).collect());
        }
        self.clock += 1;
        self.fresh.clear();
        let wanted = std::mem::take(&mut job.wanted);
        let at: HashMap<u64, usize> = self.slots.iter().enumerate().filter_map(|(k, s)| Some((s.as_ref()?.key, k))).collect();
        for w in &wanted {
            if let Some(s) = at.get(&w.key).and_then(|&k| self.slots[k].as_mut()) {
                s.used = self.clock;
            }
        }
        // (the ones not used the longest go first, and none that this picture uses)
        let mut free: Vec<usize> = (0..slots).filter(|&k| self.slots[k].as_ref().is_none_or(|s| s.used != self.clock)).collect();
        free.sort_by_key(|&k| std::cmp::Reverse(self.slots[k].as_ref().map_or(0, |s| s.used)));
        let mut drop = vec![false; job.ops[0].len()];
        let mut planes = Vec::with_capacity(wanted.len());
        let mut keys = Vec::with_capacity(wanted.len());
        let mut making = std::collections::HashSet::new();
        for w in wanted {
            keys.push(w.key);
            if let Some(&k) = at.get(&w.key).filter(|&&k| self.slots[k].as_ref().is_some_and(|s| s.key == w.key)) {
                drop[w.made_by].fill(true);
                planes.push(ALPHAS as u32 + k as u32);
                continue;
            }
            // (twice in one picture: made twice, as the first may be under what is not drawn again)
            let slot = if making.insert(w.key) { free.pop() } else { None };
            planes.push(slot.map_or(w.spare, |k| {
                self.fresh.push((k, w.made_by.end - 1));
                self.slots[k] = Some(Kept { key: w.key, held: w.held, used: self.clock });
                ALPHAS as u32 + k as u32
            }));
        }
        // the passes left, with the planes' own numbers
        let mut now = vec![0; drop.len()];
        let mut marks = Vec::new();
        let ops = std::mem::take(&mut job.ops[0]);
        for (k, (pass, mut p)) in ops.into_iter().enumerate() {
            now[k] = marks.len();
            if drop[k] {
                continue;
            }
            let mut mark = 0;
            for f in [&mut p.dst, &mut p.src, &mut p.src2, &mut p.src3, &mut p.src4] {
                // (`Pack` has places in `data` there)
                if *f >= KEPT && pass != Pass::Pack {
                    let k = (*f - KEPT) as usize;
                    mark = hash_of(&[&|h| (mark, keys[k]).hash(h)]);
                    *f = planes[k];
                }
            }
            job.ops[0].push((pass, p));
            marks.push(mark);
        }
        for f in &mut self.fresh {
            f.1 = now[f.1];
        }
        marks
    }

    /// The passes before `from` are not drawn: what they were to make is not there.
    fn skipped(&mut self, from: usize) {
        for (slot, pass) in std::mem::take(&mut self.fresh) {
            if pass < from {
                self.slots[slot] = None;
            }
        }
    }
}

/// Something a job reads on the card: rasters (RGBA, 8 bits a channel) and masks (f32).
#[derive(Clone)]
enum Piece {
    Picture(Arc<RgbaImage>),
    Mask(Arc<Vec<f32>>),
    /// one of the two blurs of a plate's mask
    Edge(super::Blurs, bool),
}

impl Piece {
    fn bytes(&self) -> &[u8] {
        match self {
            Piece::Picture(p) => p.as_raw(),
            Piece::Mask(m) => bytemuck::cast_slice(m),
            Piece::Edge(b, second) => bytemuck::cast_slice(if *second { &b.1 } else { &b.0 }),
        }
    }

    fn address(&self) -> usize {
        self.bytes().as_ptr() as usize
    }

    fn held(self) -> Arc<dyn std::any::Any + Send + Sync> {
        match self {
            Piece::Picture(p) => p,
            Piece::Mask(m) => m,
            Piece::Edge(b, _) => b,
        }
    }
}

/// The buffers a job is drawn in.
struct Ctx {
    alphas: Alphas,
    /// what lies in `data`, and where, when it was sent for a picture drawn alone
    there: Vec<(u32, Piece)>,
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
        Ctx { alphas: Alphas::default(), there: Vec::new(), snap: None, last: Vec::new(), held: Held::default(), size, peaks, data, params, out, read, planes, shot, shade, bind }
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
    /// what the passes read, and where in `data` it goes (in u32 words)
    pieces: Vec<(u32, Piece)>,
    /// ... and how long that is
    words: u32,
    /// the same by the pieces' addresses: the looks of an icon share most of their rasters
    sent: HashMap<usize, u32>,
    /// one picture that the next one will be much like (in the editor, or live): the card keeps what it can of it
    pub alone: bool,
    /// the layer being drawn, when its alpha is that of a raster or mask at a place: a mark of it
    shape: Option<(u64, Vec<Piece>)>,
    wanted: Vec<Wanted>,
    /// the picture lies on another one that fills its square (`Buf::ground`)
    ground: bool,
    /// the plate's mask, where `mask_off` is
    mask: Option<Arc<Vec<f32>>>,
    peaks: u32,
    mask_off: Option<u32>,
    /// the first and the one past the last row the layer being drawn covers (None: only the card can say, as of a group)
    layer_rows: Option<[f32; 2]>,
    /// the pictures: where each starts in the card's result (in pixels) and its side
    outs: Vec<(u32, u32)>,
    out_len: u32,
    /// where in `data` the picture behind goes, for one that is on the card
    behind_at: Option<u32>,
    /// how many vec4s the planes of each picture take
    rooms: Vec<u64>,
    /// the 3D objects in them
    solids: Vec<crate::solid::Plan>,
}

/// The length in pixels of a row of a picture `n` wide as a texture is copied: whole 256 bytes.
fn row_of(n: u32) -> u32 {
    n.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT / 4)
}

impl Job {
    pub fn is_empty(&self) -> bool {
        self.outs.is_empty()
    }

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

    /// Where `piece` is in `data`: put there unless it is already.
    fn put(&mut self, piece: Piece) -> u32 {
        let off = self.words;
        let at = *self.sent.entry(piece.address()).or_insert(off);
        if at == off {
            self.words += (piece.bytes().len() / 4) as u32;
            self.pieces.push((off, piece));
        }
        at
    }

    /// The layer being drawn is `pieces` at a place (`at`): its blurred alpha can be kept.
    fn shape_is(&mut self, pieces: Vec<Piece>, at: impl Hash) {
        self.shape = self.alone.then(|| (hash_of(&[&|h| {
            pieces.iter().for_each(|p| p.address().hash(h));
            at.hash(h);
        }]), pieces));
    }

    /// What a program has behind its picture, on plane ACC: the card copies it into the room made here (`draw`).
    fn place_behind(&mut self) {
        static FRAME: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);
        let (off, m) = (self.words, row_of(self.n));
        self.words += m * self.n;
        self.behind_at = Some(off);
        // (never the same pass as the last time: what is there now is not known here)
        let frame = FRAME.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let p = Params { dst: ACC, m, data_off: off, _pad: frame, ..self.base() };
        self.op(Pass::Place, p);
    }

    /// `img` (straight alpha) on plane `dst`, its top left corner at `at`; `cut`: by the plate's mask.
    fn place(&mut self, img: &Arc<RgbaImage>, at: [i32; 2], dst: u32, cut: bool) {
        let off = self.put(Piece::Picture(img.clone()));
        let p = Params { dst, m: img.width(), data_off: off, at_x: at[0], at_y: at[1], has_mask: cut as u32, ..self.base() };
        self.op(Pass::Place, p);
    }

    /// `blur` of iconrender.rs: three box passes across and down, from plane `src` into `dst` (neither T0 nor T1).
    fn blur(&mut self, src: u32, dst: u32, sigma: f32) {
        self.blur_by(src, dst, sigma, [Pass::Copy, Pass::BlurRow, Pass::Blur]);
    }

    /// The alpha of the layer blurred, and the plane it is on: `spare`, or one of its own that the card keeps.
    fn blur_alpha(&mut self, spare: u32, sigma: f32) -> u32 {
        let steps = [Pass::CopyAlpha, Pass::BlurRowA, Pass::BlurA];
        let Some((shape, held)) = self.shape.clone() else {
            self.blur_by(LAYER, spare, sigma, steps);
            return spare;
        };
        let dst = KEPT + self.wanted.len() as u32;
        let count = |j: &Job| j.ops.last().map_or(0, Vec::len);
        let from = count(self);
        self.blur_by(LAYER, dst, sigma, steps);
        self.wanted.push(Wanted { key: hash_of(&[&|h| (shape, sigma.to_bits()).hash(h)]), held, spare, made_by: from..count(self) });
        dst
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
            let row = if row == Pass::BlurRowA && self.n > 256 { Pass::BlurStripA } else { row };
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
        let even = glass && g.even;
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
            see_through: if even { g.translucency } else if glass { TRANSLUCENT_FADE * g.translucency } else { 0.0 },
            // (an even translucency: every row is far below the top, where the gradient has ended)
            tr_top: if even { -2.0 } else { self.layer_rows.map_or(0.0, |r| r[0]) },
            tr_span: if even { 1.0 } else { self.layer_rows.map_or(0.0, |r| (r[1] - r[0]).max(1.0)) },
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
        if self.layer_rows.is_none() && !even && base.see_through > 0.0 {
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
            let soft = self.blur_alpha(AB1, bezel * 0.45);
            self.op(Pass::Hill, Params { src: soft, dst: NRM, fade: bezel, ..base });
        }
        if glass && g.bevel > 0.0 {
            let soft = self.blur_alpha(AB1, nf * (0.008 + 0.06 * g.bevel_width.clamp(0.0, 1.0)) / sharp);
            self.op(Pass::BevelSlope, Params { src: soft, dst: BEV, ..base });
        }
        if glass && g.glow > 0.0 {
            self.blur(LAYER, B1, nf * 0.05);
            self.op(Pass::Glow, Params { src: B1, ..base });
        }
        if glass && g.shadow != ShadowKind::None && g.shadow_amount > 0.0 {
            let sigma = nf * 0.03 * tune.shadow_soft;
            // (a shadow in the layer's own colours needs those too)
            let own = g.shadow == ShadowKind::Chromatic;
            let src = if own {
                self.blur(LAYER, B1, sigma);
                B1
            } else {
                self.blur_alpha(AB1, sigma)
            };
            let dy = (nf * 0.025 * tune.shadow_dist).round() as u32;
            self.op(Pass::Shadow, Params { src, dy, flag: own as u32, ..base });
        }
        if glass && g.blur > 0.0 {
            self.blur(acc, B1, nf * 0.045 * g.blur);
            self.op(Pass::Frost, Params { src: B1, src2: LAYER, flag: (self.ground && acc == ACC) as u32, ..base });
        }
        if glass && g.refraction > 0.0 && slope {
            self.copy(acc, B1);
            self.op(Pass::Refract, Params { src: B1, src2: LAYER, src3: NRM, ..base });
            self.op(Pass::InnerBend, Params { src: LAYER, src3: NRM, dst: B1, ..base });
            layer = B1;
        }
        self.op(Pass::PutLayer, Params { src: layer, ..base });
        if glass && (g.bevel > 0.0 || g.inner_shadow > 0.0) {
            let src3 = if g.inner_shadow > 0.0 { self.blur_alpha(AB1, 0.04 * nf * tune.lens_width.clamp(0.2, 3.0)) } else { AB1 };
            let flag = (g.bevel > 0.0) as u32 | (((g.inner_shadow > 0.0) as u32) << 1);
            self.op(Pass::Bevel, Params { src2: BEV, src3, flag, ..base });
        }
        if glass && g.specular > 0.0 && slope {
            let src3 = self.blur_alpha(AB1, 10.0 * unit.max(0.25));
            let src4 = self.blur_alpha(AB2, ((1.6 + (0.55 - 1.6) * sharp01) * unit * tune.edge_width).max(0.6));
            self.op(Pass::Specular, Params { src2: NRM, src3, src4, ..base });
        }
        if glass && g.fringe > 0.0 {
            let src = self.blur_alpha(AB1, (1.1 * unit).max(0.6));
            self.op(Pass::Fringe, Params { src, src2: NRM, flag: slope as u32, ..base });
        }
    }
}

/// How many pictures a document can need drawn on at once: the icon, and one more for each level of groups.
fn depth(nodes: &[Node]) -> u32 {
    nodes.iter().map(|n| if let Kind::Group(g) = &n.kind { 1 + depth(&g.children) } else { 0 }).max().unwrap_or(0)
}

/// `draw_node` of iconrender.rs, written into `job`; `level` is the plane drawn on (above ACC).
fn draw_node(r: &mut Renderer, job: &mut Job, node: &Node, app: Appearance, level: u32, place: Place, masked: bool) {
    let mut p = r.palette().props(node, app);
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
            let Some(plan) = crate::solid::plan(&r.engine, &s, &view, job.n as usize) else { return };
            job.solid(ACC + level, plan, r.solid_shadow(&p), masked);
            (job.layer_rows, job.shape) = (None, None);
            let tune = r.tune;
            // (without the glass it is just put on)
            let p = if p.glass.enabled { p } else { Props { blend: Blend::Normal, ..p } };
            job.composite(ACC + level, &p, masked, false, &tune);
        }
        Kind::Layer(layer) => {
            let k = p.scale * place.scale;
            let m = (nf * k).round().clamp(8.0, 2.0 * nf.max(512.0)) as u32;
            let img = r.raster(layer, &p, app, m);
            let off = [p.offset[0] * nf * place.scale + place.off[0], p.offset[1] * nf * place.scale + place.off[1]];
            let at = [(nf / 2.0 + off[0] - m as f32 / 2.0).round() as i32, (nf / 2.0 + off[1] - m as f32 / 2.0).round() as i32];
            let cut = masked && job.mask_off.is_some();
            job.place(&img, at, LAYER, cut);
            let pieces = std::iter::once(Piece::Picture(img.clone())).chain(job.mask.clone().filter(|_| cut).map(Piece::Mask)).collect();
            job.shape_is(pieces, (at, m, job.n));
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
                    draw_node(r, job, c, app, level, place, masked);
                }
                return;
            }
            let inner = ACC + level + 1;
            job.zero(inner);
            for c in &g.children {
                draw_node(r, job, c, app, level + 1, Place { scale: 1.0, off: [0.0, 0.0] }, false);
            }
            let s = p.scale * place.scale;
            let off = [p.offset[0] * nf * place.scale + place.off[0], p.offset[1] * nf * place.scale + place.off[1]];
            if (s - 1.0).abs() < 1e-4 && off[0].abs() < 1e-3 && off[1].abs() < 1e-3 {
                job.copy(inner, LAYER);
            } else {
                let tp = Params { src: inner, dst: LAYER, scale: s, off_x: off[0], off_y: off[1], ..job.base() };
                job.op(Pass::Transform, tp);
            }
            (job.layer_rows, job.shape) = (None, None);
            let own = if combined { p } else { Props { glass: Glass { enabled: false, ..p.glass }, ..p } };
            let tune = r.tune;
            job.composite(ACC + level, &own, masked, false, &tune);
        }
    }
}

/// `Renderer::render` for the graphics card, written into `job` after the pictures that are there already (`run` draws
/// them all); false when the picture is too big for the card, and the processor draws it.
pub(super) fn write(r: &mut Renderer, g: &Gpu, job: &mut Job, doc: &IconDoc, app: Appearance, n: u32) -> bool {
    // (the tracer's kernels take the driver seconds the first time: compiled on the side, the processor draws until then)
    let solid = doc.layers().iter().any(|l| matches!(&l.kind, Kind::Layer(l) if crate::solid::Solid::is(&l.svg)));
    if solid && !r.engine.can_trace(g) {
        return false;
    }
    let room = n as u64 * n as u64 * (ACC + 1 + depth(&doc.nodes)) as u64;
    if room * 16 > g.max_buffer {
        return false;
    }
    job.n = n;
    (job.mask_off, job.mask, job.shape) = (None, None, None);
    job.layer_rows = Some([0.0, 1.0]);
    job.rooms.push(room);
    job.ops.push(Vec::new());
    let fit = fit_of(doc.context);
    let bg = r.plate_for(doc, app);
    if bg.shape != Shape::None {
        let mask = r.mask(bg.shape, n);
        job.mask_off = Some(job.put(Piece::Mask(mask.clone())));
        job.mask = Some(mask);
    }
    let behind = r.target.as_ref().and_then(|t| t.behind.as_ref()).filter(|_| !r.bare).map(|_| ());
    job.ground = !r.bare && (behind.is_some() || r.backdrop.is_some());
    match r.backdrop.clone() {
        _ if behind.is_some() => job.place_behind(),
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
            job.shape_is(vec![Piece::Mask(mask)], ("plate", n));
        }
        let plate_glass = if r.flat { primitive_glass(bg.glass) } else { r.tune.apply(bg.glass) };
        let tune = r.tune.for_plate();
        job.composite(ACC, &Props { glass: plate_glass, ..Props::default() }, false, false, &tune);
    }
    for node in &doc.nodes {
        draw_node(r, job, node, app, 0, Place { scale: fit, off: [0.0, 0.0] }, true);
    }
    let mut pp = Params { src: ACC, data_off: job.out_len, ..job.base() };
    if let Some((shape, amount, (lx, ly))) = r.edge(doc, app).filter(|_| n >= 8) {
        let blurs = r.mask_blurs(shape, n);
        (pp.flag, pp.rim, pp.lx, pp.ly) = (1, amount, lx, ly);
        (pp.src2, pp.src3) = (job.put(Piece::Edge(blurs.clone(), false)), job.put(Piece::Edge(blurs, true)));
    }
    // (a texture takes rows of a length of its own)
    let row = if r.target.is_some() { row_of(n) } else { n };
    pp.m = row;
    job.op(Pass::Pack, pp);
    job.outs.push((job.out_len, n));
    job.out_len += row * n;
    true
}

/// How many jobs are on the card at a time.
const TURN_COUNT: usize = 2;

/// The pictures written down in `job`, drawn by the card in one go (a trip to it and back takes as long as a small picture's
/// passes, so many pictures at once are much quicker than one by one). None when the card can not, or when `share` and it
/// has enough to do: the processor draws them.
pub(super) fn run(engine: &Engine, g: &Gpu, mut job: Job, share: bool, target: Option<&crate::live::Target>) -> Option<Vec<RgbaImage>> {
    use std::sync::atomic::Ordering::SeqCst;
    let mut laid = (!job.alone).then(|| lay_out(&job));
    let (planes, alphas, params) = match &laid {
        Some(l) => (l.planes, l.alphas, l.params.len() as u64),
        // (one picture, whose passes may yet become fewer)
        None => (job.rooms[0], job.n as u64 * job.n as u64 * (ALPHAS + Alphas::room(job.n, job.wanted.len())), (job.ops[0].len() + AT_ONCE) as u64 * STEP),
    };
    let most = |of: fn(&crate::solid::Plan) -> Option<crate::solid::Points>| job.solids.iter().filter_map(of).map(|p| p.cols as u64 * p.rows as u64).max().unwrap_or(0);
    let need = Need { planes, alphas, data: job.words as u64 * 4, params, peaks: job.peaks.max(4) as u64, out: job.out_len as u64, shot: most(|p| Some(p.object)), shade: most(|p| p.shadow.map(|s| s.0)) };
    if need.planes * 16 > g.max_buffer || need.alphas * 4 > g.max_buffer || need.data > g.max_buffer || need.out * 4 > g.max_buffer {
        return None;
    }
    let ahead = g.waiting.fetch_add(1, SeqCst);
    if share && ahead > TURN_COUNT {
        g.waiting.fetch_sub(1, SeqCst);
        return None;
    }
    let free = g.turns.iter().find_map(|t| match t.try_lock() {
        Ok(turn) => Some(turn),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => None,
    });
    let mut kept = free.unwrap_or_else(|| g.turns[ahead % TURN_COUNT].lock().unwrap_or_else(|e| e.into_inner()));
    if !kept.as_ref().is_some_and(|c| c.fits(&need)) {
        let since = std::time::Instant::now();
        let old = kept.take().map(|c| c.size);
        *kept = Some(Ctx::new(g, &need, old));
        prof(1, since);
    }
    // (a picture alone: what is the same as in the last one is not drawn again)
    let (mut marks, mut held) = (Vec::new(), Held::default());
    if let Some(ctx) = kept.as_mut().filter(|_| job.alone) {
        let slots = Alphas::room(job.n, (ctx.size.alphas / (job.n as u64 * job.n as u64) - ALPHAS) as usize);
        let named = ctx.alphas.settle(&mut job, slots as usize);
        marks = signatures(&job.ops[0], &named, &job.pieces, &job.solids);
        held = Arc::new(job.pieces.iter().map(|p| p.1.clone().held()).chain(job.solids.iter().map(|s| s.flat.clone() as Arc<dyn std::any::Any + Send + Sync>)).collect());
    }
    let laid = laid.take().unwrap_or_else(|| lay_out(&job));
    let drawn = kept.as_mut().and_then(|ctx| draw(engine, g, ctx, &need, &laid, &job, marks, held, target));
    if let Some(ctx) = kept.as_mut().filter(|_| drawn.is_none()) {
        // (nobody knows what is there now)
        (ctx.alphas, ctx.there, ctx.snap) = (Alphas::default(), Vec::new(), None);
    }
    drop(kept);
    g.waiting.fetch_sub(1, SeqCst);
    drawn
}

/// Passes in the order the card does them (which, the first of its parameters, how many pictures at once, the side of the
/// largest), and the room they need.
struct LaidOut {
    steps: Vec<(Pass, u32, u32, u32)>,
    params: Vec<u8>,
    planes: u64,
    alphas: u64,
}

fn lay_out(job: &Job) -> LaidOut {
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
    LaidOut { steps, params: bytemuck::cast_slice(&params).to_vec(), planes, alphas }
}

/// A mark for each pass of a picture, the same only when the pass does the same: its parameters, and the addresses of the
/// rasters, masks and triangles it reads, and the kept alphas (`named`) (which must be held as long as the marks are).
fn signatures(ops: &[(Pass, Params)], named: &[u64], pieces: &[(u32, Piece)], solids: &[crate::solid::Plan]) -> Vec<u64> {
    let address: HashMap<u32, usize> = pieces.iter().map(|(off, p)| (*off, p.address())).collect();
    ops.iter()
        .zip(named)
        .map(|((pass, p), named)| {
            hash_of(&[&|h| {
                (*pass as u32, *named).hash(h);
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

/// The tracer's kernel for object `s` (or its shadow) as a step of `pass`; `p`: the parameters of the pass that puts what it
/// leaves on a plane.
fn trace(g: &Gpu, ctx: &Ctx, pass: &mut wgpu::ComputePass<'_>, s: &crate::solid::Plan, p: &Params, shadow: bool) -> Result<(), String> {
    use crate::solid::kernels::{light, pixel};
    let biformis::Device::Gpu(t) = &g.tracer else { return Err("no card".into()) };
    let flat = &s.flat;
    let (_, held) = g.solids.get_or(Arc::as_ptr(flat) as usize, || {
        (flat.clone(), Arc::new([t.upload(biformis::bytes(&flat.nodes)), t.upload(biformis::bytes(&flat.tris)), t.upload(biformis::bytes(&flat.shades))]))
    });
    let [nodes, tris, shades] = &*held;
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

/// Sends what `job` reads to the card, but for what is there from the last picture.
fn send(g: &Gpu, ctx: &mut Ctx, job: &Job) {
    let there: std::collections::HashSet<(u32, usize)> = ctx.there.iter().map(|(off, p)| (*off, p.address())).collect();
    let new: Vec<&(u32, Piece)> = job.pieces.iter().filter(|(off, p)| !there.contains(&(*off, p.address()))).collect();
    let end = |(off, p): &(u32, Piece)| *off as u64 * 4 + p.bytes().len() as u64;
    // (those side by side in one go)
    for run in new.chunk_by(|a, b| end(a) == b.0 as u64 * 4) {
        let from = run[0].0 as u64 * 4;
        let Some(size) = wgpu::BufferSize::new(end(run[run.len() - 1]) - from) else { continue };
        if let Some(mut room) = g.queue.write_buffer_with(&ctx.data, from, size) {
            for (off, p) in run {
                let at = (*off as u64 * 4 - from) as usize;
                room[at..at + p.bytes().len()].copy_from_slice(p.bytes());
            }
        }
    }
    ctx.there = if job.alone { job.pieces.clone() } else { Vec::new() };
}

fn draw(engine: &Engine, g: &Gpu, ctx: &mut Ctx, need: &Need, laid: &LaidOut, job: &Job, marks: Vec<u64>, held: Held, target: Option<&crate::live::Target>) -> Option<Vec<RgbaImage>> {
    let LaidOut { steps, params, .. } = laid;
    let (outs, solids) = (&job.outs, &job.solids);
    let since = std::time::Instant::now();
    g.queue.write_buffer(&ctx.params, 0, params);
    send(g, ctx, job);
    let mut enc = g.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("icon") });
    if let (Some(crate::live::Target { behind: Some((scene, at)), .. }), Some(off)) = (target, job.behind_at) {
        // the part of it that is under the picture; the room is empty where there is none
        let n = outs[0].1 as i64;
        let cut = |at: i32, whole: u32| {
            let (from, to) = ((at as i64).max(0), (at as i64 + n).min(whole as i64));
            (to > from).then(|| (from as u32, (from - at as i64) as u64, (to - from) as u32))
        };
        let (row, all) = (row_of(outs[0].1), outs[0].1);
        let part = cut(at[0], scene.width()).zip(cut(at[1], scene.height()));
        if !part.is_some_and(|(x, y)| x.2 == all && y.2 == all) {
            // (what the last picture had there)
            enc.clear_buffer(&ctx.data, off as u64 * 4, Some(row as u64 * all as u64 * 4));
        }
        if let Some(((x, dx, w), (y, dy, h))) = part {
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo { texture: scene, mip_level: 0, origin: wgpu::Origin3d { x, y, z: 0 }, aspect: wgpu::TextureAspect::All },
                wgpu::TexelCopyBufferInfo { buffer: &ctx.data, layout: wgpu::TexelCopyBufferLayout { offset: (off as u64 + dy * row as u64 + dx) * 4, bytes_per_row: Some(row * 4), rows_per_image: None } },
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
        }
    }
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
    ctx.alphas.skipped(from);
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
                    engine.note(&format!("a 3D object could not be traced on the card: {e}"));
                    return None;
                }
            }
            pass.set_pipeline(&g.pipelines[which as usize]);
            pass.set_bind_group(0, &ctx.bind, &[first * STEP as u32]);
            match which {
                Pass::Blur | Pass::BlurA => pass.dispatch_workgroups(n.div_ceil(64), n, count),
                Pass::BlurStripA => pass.dispatch_workgroups(n.div_ceil((2048 / n).clamp(1, 16)), 1, count),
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
    if let Some(t) = target {
        // (it stays on the card, and nobody waits for it)
        let (at, n) = outs[0];
        enc.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo { buffer: &ctx.out, layout: wgpu::TexelCopyBufferLayout { offset: at as u64 * 4, bytes_per_row: Some(row_of(n) * 4), rows_per_image: None } },
            t.texture.as_image_copy(),
            t.texture.size(),
        );
        g.queue.submit([enc.finish()]);
        prof(2, since);
        return Some(vec![RgbaImage::new(0, 0)]);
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
