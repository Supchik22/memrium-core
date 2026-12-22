//! Biformis: one kernel, two forms.
//!
//! A kernel is a plain Rust function of an index (`fn k(i: u32, ...) -> R`) inside a module marked
//! `#[biformis::module]`. On the processor it is that function, called for every index on all cores. While the crate
//! builds, the attribute also translates it (with the structs, constants and helper functions it calls) to WGSL and has
//! naga check the result, so a kernel the graphics card cannot run is a compile error, not a surprise at run time. Each
//! kernel `k` gets a module `k` with `k::run(&device, n, args...) -> Vec<R>`, which runs it on whatever [`Device`] is
//! given: the processor, or any graphics card wgpu reaches (Vulkan, then OpenGL). If the card fails, the same call
//! finishes on the processor.
//!
//! ```ignore
//! #[biformis::module]
//! mod shader {
//!     #[kernel]
//!     pub fn double(i: u32, xs: &[f32], k: f32) -> f32 { xs[i as usize] * k }
//! }
//! let gpu = biformis::Device::auto();
//! let out = shader::double::run(&gpu, 4, &[1.0, 2.0, 3.0, 4.0], 2.0);
//! ```
//!
//! What a kernel may use is a subset of Rust; see `BIFORMIS.md`.

pub use biformis_macros::module;
pub use bytemuck;

mod gpu;
mod vec;

pub use gpu::{Gpu, Ready};
pub use vec::{v2, v3, v4, V2, V3, V4};

/// What a translated kernel is: its name, its WGSL and how many input buffers it binds.
#[derive(Clone, Copy)]
pub struct Kernel {
    pub name: &'static str,
    pub wgsl: &'static str,
    pub inputs: usize,
}

/// The scalar arguments of a kernel, in order, as the bytes the graphics card reads them from.
#[derive(Default, Clone)]
pub struct Params(pub Vec<u8>);

/// A value a kernel takes by value: 4 bytes on the graphics card.
pub trait Scalar: Copy {
    fn bytes(self) -> [u8; 4];
}
impl Scalar for u32 {
    fn bytes(self) -> [u8; 4] {
        self.to_le_bytes()
    }
}
impl Scalar for i32 {
    fn bytes(self) -> [u8; 4] {
        self.to_le_bytes()
    }
}
impl Scalar for f32 {
    fn bytes(self) -> [u8; 4] {
        self.to_le_bytes()
    }
}

impl Params {
    pub fn push<T: Scalar>(&mut self, v: T) {
        self.0.extend_from_slice(&v.bytes());
    }
}

/// A slice as the bytes it is sent to the graphics card in.
pub fn bytes<T: bytemuck::Pod>(s: &[T]) -> &[u8] {
    bytemuck::cast_slice(s)
}

/// The processor: a kernel runs on all its cores, each taking the next run of indices.
#[derive(Clone, Debug)]
pub struct Cpu {
    pub threads: usize,
}

impl Default for Cpu {
    fn default() -> Cpu {
        Cpu { threads: std::thread::available_parallelism().map_or(4, |n| n.get()) }
    }
}

impl Cpu {
    /// `f(i)` for every `i` below `n`, on all threads.
    pub fn map<R: bytemuck::Zeroable + Copy + Send, F: Fn(u32) -> R + Sync>(&self, n: u32, f: F) -> Vec<R> {
        let mut out = vec![R::zeroed(); n as usize];
        // runs of indices handed out in turn, so a slow part of the picture does not keep one thread busy alone: at least
        // 16 runs a thread (where some indices cost far more than others, as glass in a picture, the last runs even out),
        // 64 to 1024 indices each
        let threads = self.threads.max(1);
        let run_len = (n as usize / (threads * 16)).clamp(64, 1024);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let runs: Vec<std::sync::Mutex<&mut [R]>> = out.chunks_mut(run_len).map(std::sync::Mutex::new).collect();
        let threads = threads.min(runs.len().max(1));
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| loop {
                    let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(run) = runs.get(k) else { break };
                    let mut run = run.lock().unwrap();
                    let base = k * run_len;
                    for (j, slot) in run.iter_mut().enumerate() {
                        *slot = f((base + j) as u32);
                    }
                });
            }
        });
        drop(runs);
        out
    }
}

/// Where a kernel runs.
pub enum Device {
    Cpu(Cpu),
    Gpu(Gpu),
    /// The card and the processor at once, sharing every call: the card takes a large part from the front in one run
    /// (how large is learnt from the kernel's last calls), the processor's threads small ones from the back, until they
    /// meet. While the card has not compiled a kernel yet, the processor runs it alone and the card compiles it on the
    /// side.
    ///
    /// It pays where the two are near in speed. Where the card is several times quicker, as a dedicated card in a
    /// laptop, it is slower than the card alone: the two draw on one power budget, and a busy processor slows the card
    /// down by more than its share is worth (see `BIFORMIS.md`).
    Both(Cpu, Gpu),
}

impl Device {
    /// The processor, on all its cores.
    pub fn cpu() -> Device {
        Device::Cpu(Cpu::default())
    }

    /// The fastest graphics card: a dedicated one before an integrated one, a software one (llvmpipe) last.
    pub fn gpu() -> Option<Device> {
        Gpu::all().into_iter().next().map(Device::Gpu)
    }

    /// The dedicated graphics card, opening no other (an integrated one is often no faster than the processor).
    pub fn dedicated() -> Option<Device> {
        Gpu::dedicated().map(Device::Gpu)
    }

    /// The dedicated graphics card and the processor together, if there is such a card.
    pub fn both() -> Option<Device> {
        Gpu::dedicated().map(|g| Device::Both(Cpu::default(), g))
    }

    /// Waits (at most `limit`) until the card has compiled the kernel, starting it if need be: for a program that would
    /// rather wait than have the processor alone do the first calls. True when it is ready (and always on the processor).
    pub fn wait_ready(&self, kernel: &Kernel, limit: std::time::Duration) -> bool {
        let g = match self {
            Device::Cpu(_) => return true,
            Device::Gpu(g) | Device::Both(_, g) => g,
        };
        g.warm(kernel);
        let t = std::time::Instant::now();
        while !g.ready(kernel) {
            if t.elapsed() > limit {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        true
    }

    /// Every graphics card wgpu reaches, the fastest kind first.
    pub fn gpus() -> Vec<Device> {
        Gpu::all().into_iter().map(Device::Gpu).collect()
    }

    /// A real graphics card if there is one, else the processor.
    pub fn auto() -> Device {
        match Gpu::all().into_iter().find(|g| !g.software()) {
            Some(g) => Device::Gpu(g),
            None => Device::cpu(),
        }
    }

    pub fn name(&self) -> String {
        match self {
            Device::Cpu(c) => format!("processor ({} threads)", c.threads),
            Device::Gpu(g) => g.describe(),
            Device::Both(c, g) => format!("{} with the processor ({} threads)", g.describe(), c.threads),
        }
    }

    /// Runs a kernel: `f` on the processor, the WGSL on a graphics card (or `f` after all, if the card fails).
    /// The kernel modules made by `#[biformis::module]` call this; it is public for them.
    pub fn map<R, F>(&self, kernel: &Kernel, n: u32, f: F, inputs: &[&[u8]], params: &Params) -> Vec<R>
    where
        R: bytemuck::Pod + Send,
        F: Fn(u32) -> R + Sync,
    {
        match self {
            Device::Cpu(c) => c.map(n, f),
            Device::Gpu(g) => match g.map(kernel, n, inputs, params) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("biformis: `{}` failed on {} ({e}); running it on the processor", kernel.name, g.describe());
                    Cpu::default().map(n, f)
                }
            },
            Device::Both(c, g) => {
                if !g.ready(kernel) {
                    g.warm(kernel);
                    return c.map(n, f);
                }
                match g.prepare(kernel, inputs) {
                    Ok(ready) => both(c, g, &ready, n, f, params),
                    Err(e) => {
                        eprintln!("biformis: `{}` failed on {} ({e}); running it on the processor", kernel.name, g.describe());
                        c.map(n, f)
                    }
                }
            }
        }
    }
}

/// The results of a call, written by several threads into parts of it no other thread writes.
struct Parts<R>(*mut R);
unsafe impl<R: Send> Sync for Parts<R> {}

impl<R> Parts<R> {
    /// Indices `from .. from + len`.
    ///
    /// SAFETY: the part is inside the results and no other thread is given any of it.
    #[allow(clippy::mut_from_ref)]
    unsafe fn part(&self, from: u32, len: u32) -> &mut [R] {
        unsafe { std::slice::from_raw_parts_mut(self.0.add(from as usize), len as usize) }
    }
}

/// One call on the card and the processor together (see [`Device::Both`]).
///
/// A card is quick only on many indices at once: one run waits for its slowest index, and a run costs it a trip. So the
/// card takes in one run the part it should finish just as the processor does the rest (learnt from the kernel's last
/// calls), and the processor's threads take small runs from the back. Whoever is done first goes on with what is left:
/// the card in one more run, the processor run by run.
fn both<R, F>(c: &Cpu, g: &Gpu, ready: &Ready, n: u32, f: F, params: &Params) -> Vec<R>
where
    R: bytemuck::Pod + Send,
    F: Fn(u32) -> R + Sync,
{
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
    let mut out = vec![R::zeroed(); n as usize];
    let parts = Parts(out.as_mut_ptr());
    // what is left: from the first index the card has not taken to the last the processor has not
    let left = std::sync::Mutex::new((0u32, n));
    // (one core is left to the thread that feeds the card)
    let threads = c.threads.saturating_sub(1).max(1);
    let run_len = (n / (threads as u32 * 32)).clamp(32, 256);
    let share = g.split.lock().unwrap().get(&ready.key).copied().unwrap_or(0.75);
    let least = 4096.min(n);
    // the indices each did, and the time each spent on them (nanoseconds; the processor's summed over its threads)
    let (on_card, card_ns) = (AtomicU32::new(0), AtomicU64::new(0));
    let (on_cpu, cpu_ns) = (AtomicU32::new(0), AtomicU64::new(0));
    let started = std::time::Instant::now();
    std::thread::scope(|s| {
        let (parts, left, f) = (&parts, &left, &f);
        let (on_card, card_ns, on_cpu, cpu_ns) = (&on_card, &card_ns, &on_cpu, &cpu_ns);
        s.spawn(move || {
            let mut first = true;
            loop {
                let (from, len) = {
                    let mut l = left.lock().unwrap();
                    let rest = l.1 - l.0;
                    // (the first run: the card's share; later ones, after the processor's threads have been at it: all
                    // that is left, less what the threads will do while the card is at it)
                    let len = if first { (rest as f32 * share) as u32 } else { (rest as f32 * share.max(0.5)) as u32 };
                    let len = len.max(least).min(rest);
                    if len == 0 || (!first && rest < least / 4) {
                        break;
                    }
                    l.0 += len;
                    (l.0 - len, len)
                };
                first = false;
                // SAFETY: the indices were taken out of `left`, which gives each one to a single thread
                let part = unsafe { parts.part(from, len) };
                let t = std::time::Instant::now();
                match g.range(ready, from, part, params) {
                    Ok(()) => {
                        on_card.fetch_add(len, Relaxed);
                        card_ns.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
                    }
                    Err(e) => {
                        eprintln!("biformis: `{}` failed on {} ({e}); the processor does the rest", ready.name(), g.describe());
                        for (j, slot) in part.iter_mut().enumerate() {
                            *slot = f(from + j as u32);
                        }
                        break;
                    }
                }
            }
        });
        for _ in 0..threads {
            s.spawn(move || {
                let t = std::time::Instant::now();
                let mut did = 0;
                loop {
                    let (from, len) = {
                        let mut l = left.lock().unwrap();
                        let len = run_len.min(l.1 - l.0);
                        if len == 0 {
                            break;
                        }
                        l.1 -= len;
                        (l.1, len)
                    };
                    // SAFETY: as above
                    let part = unsafe { parts.part(from, len) };
                    for (j, slot) in part.iter_mut().enumerate() {
                        *slot = f(from + j as u32);
                    }
                    did += len;
                }
                on_cpu.fetch_add(did, Relaxed);
                cpu_ns.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
            });
        }
    });
    drop(parts);
    let (card, cpu) = (on_card.into_inner(), on_cpu.into_inner());
    if std::env::var_os("BIFORMIS_TRACE").is_some() {
        eprintln!("biformis: `{}` {n}: card {card} in {:.2} ms, processor {cpu}, all {:.2} ms (share was {share:.2})", ready.name(), card_ns.load(Relaxed) as f64 / 1e6, started.elapsed().as_secs_f64() * 1e3);
    }
    // the next call's share: by the speed of each here (indices a second; the processor's with all its threads)
    let (card_ns, cpu_ns) = (card_ns.into_inner().max(1) as f64, cpu_ns.into_inner().max(1) as f64 / threads as f64);
    if card > 0 && cpu > 0 {
        let (vg, vc) = (card as f64 / card_ns, cpu as f64 / cpu_ns);
        let want = (vg / (vg + vc)) as f32;
        let mut split = g.split.lock().unwrap();
        let old = split.get(&ready.key).copied().unwrap_or(want);
        split.insert(ready.key, (old * 0.5 + want * 0.5).clamp(0.05, 0.98));
    } else if card == n {
        // (the processor got nothing: give it a little next time)
        let mut split = g.split.lock().unwrap();
        let s = split.entry(ready.key).or_insert(share);
        *s = (*s - 0.05).max(0.05);
    }
    *g.share.lock().unwrap() = card as f32 / n.max(1) as f32;
    out
}
