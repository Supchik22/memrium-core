//! What the renderers of a program share: the graphics card, if one is used, and what was worked out for the pictures drawn
//! last. A program makes one [`Engine`] and gives it to its renderers; two engines know nothing of each other.

use crate::error::Error;
use crate::iconrender::gpu::Gpu;
use crate::iconrender::Blurs;
use crate::solid::{Flat, Ground, Shot, Studio, Tree};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Which graphics card an engine may draw on. It is looked for when the first picture is drawn, once.
#[derive(Clone, Copy, Debug, Default)]
pub enum Card {
    /// None: the processor draws everything.
    Never,
    /// The dedicated one. (An integrated one is slower at this than the processor's cores.)
    #[default]
    Dedicated,
    /// The dedicated one, if this says so when the first picture is drawn (on battery it may better sleep).
    DedicatedWhen(fn() -> bool),
    /// Whichever there is, the integrated one too: to compare what the two draw.
    Any,
}

/// How an [`Engine`] is to work.
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// the graphics card it may use
    pub card: Card,
    /// told in a line what it draws on, and when the card fails and the processor takes over
    pub note: fn(&str),
}

impl Default for Settings {
    fn default() -> Settings {
        Settings { card: Card::default(), note: |_| {} }
    }
}

/// The card and the memory the renderers of a program share. Cheap to clone: the clones are the same engine.
#[derive(Clone, Default)]
pub struct Engine(Arc<Inner>);

/// The address of a dry object's tree, and the drops on it.
type Wet = (usize, Vec<[f32; 7]>);

pub(crate) struct Inner {
    settings: Settings,
    card: OnceLock<Option<Gpu>>,
    cpu: biformis::Device,
    /// a call big enough for the card was traced on it (or would have been: there is none)
    tracing: OnceLock<bool>,
    on_card: AtomicBool,
    /// 3D objects as drawn, by what they are, how they are seen and what is under them
    pub shots: Shelf<u64, Arc<Shot>>,
    /// what lay under them, with its blurred copy
    pub grounds: Shelf<u64, Arc<Ground>>,
    /// the triangles of dry objects, by their shape (enough for a scene: a jar and what is in it)
    pub trees: Shelf<u64, Arc<Tree>>,
    /// ... and of wet ones, by the dry one's address (which is held with them, so that it stays its own) and the drops
    pub wet: Shelf<Wet, (Arc<Tree>, Arc<Tree>)>,
    /// scenes laid out for the kernels, by the addresses of their trees (held) and their colours
    pub flats: Shelf<u64, (Vec<Arc<Tree>>, Arc<Flat>)>,
    /// the lamps, by where the light comes from
    pub studios: Shelf<u32, Arc<Studio>>,
    /// the outline of the plate blurred, for its glass edge
    pub edges: Shelf<u64, Blurs>,
    /// the photos drawn, read
    pub photos: crate::photo::Photos,
}

impl Default for Inner {
    fn default() -> Inner {
        Inner {
            settings: Settings::default(),
            card: OnceLock::new(),
            cpu: biformis::Device::cpu(),
            tracing: OnceLock::new(),
            on_card: AtomicBool::new(false),
            shots: Shelf::new(24),
            grounds: Shelf::new(4),
            trees: Shelf::new(32),
            wet: Shelf::new(6),
            flats: Shelf::new(12),
            studios: Shelf::new(1),
            edges: Shelf::new(4),
            photos: Default::default(),
        }
    }
}

/// Fewer rays than this are quicker on the processor than the trip to the card and back.
const CARD_FROM: u64 = 150_000;
/// ... and once the card is open.
const CARD_OPEN_FROM: u64 = 30_000;

impl Engine {
    /// An engine that works as `settings` say. Nothing is opened until a picture is drawn.
    pub fn new(settings: Settings) -> Engine {
        Engine(Arc::new(Inner { settings, ..Inner::default() }))
    }

    /// An engine on the card of a program that has opened it already, whichever that is: what it draws can stay there
    /// ([`Live`](crate::live::Live)). The device must have been asked for with [`Engine::limits`].
    pub fn on_device(settings: Settings, device: wgpu::Device, queue: wgpu::Queue, info: wgpu::AdapterInfo) -> Result<Engine, Error> {
        if device.limits().max_storage_buffers_per_shader_stage < 8 || device.limits().max_compute_workgroup_storage_size < 16384 {
            return Err(Error::Unsupported("the graphics device was opened with limits too low for the engine (see Engine::limits)".into()));
        }
        let engine = Engine::new(settings);
        let _ = engine.0.card.set(Some(Gpu::on(device, queue, info)));
        Ok(engine)
    }

    /// The limits to ask for a device with that an engine is to draw on.
    pub fn limits(adapter: &wgpu::Adapter) -> wgpu::Limits {
        crate::iconrender::gpu::limits(adapter)
    }

    /// An engine that never touches a graphics card.
    pub fn on_processor() -> Engine {
        Engine::new(Settings { card: Card::Never, ..Settings::default() })
    }

    /// The name of the card pictures are drawn on (it is opened if it was not); None: the processor draws them.
    pub fn card_name(&self) -> Option<&str> {
        self.gpu().map(|g| g.name())
    }

    /// Whether 3D objects are traced on the card: false until its driver has compiled what that takes, some seconds the
    /// first time.
    pub fn traces_on_card(&self) -> bool {
        self.0.on_card.load(Relaxed)
    }

    /// Waits, `limit` at the most, until the card can draw 3D objects. False: there is no card, or not in time.
    pub fn wait_for_card(&self, limit: Duration) -> bool {
        let since = Instant::now();
        let Some(g) = self.gpu() else { return false };
        while !self.can_trace(g) {
            if since.elapsed() > limit {
                return false;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        true
    }

    pub(crate) fn kept(&self) -> &Inner {
        &self.0
    }

    pub(crate) fn note(&self, text: &str) {
        (self.0.settings.note)(text);
    }

    /// The card, opened the first time it is asked for.
    pub(crate) fn gpu(&self) -> Option<&Gpu> {
        self.0
            .card
            .get_or_init(|| {
                let allowed = match self.0.settings.card {
                    Card::Never => return None,
                    Card::Dedicated => Ok(false),
                    Card::DedicatedWhen(ask) if ask() => Ok(false),
                    Card::DedicatedWhen(_) => Err("the program keeps the dedicated card off now".to_string()),
                    Card::Any => Ok(true),
                };
                match allowed.and_then(Gpu::new) {
                    Ok(g) => {
                        self.note(&format!("drawing on {}", g.name()));
                        Some(g)
                    }
                    Err(e) => {
                        self.note(&format!("drawing on the processor: {e}"));
                        None
                    }
                }
            })
            .as_ref()
    }

    /// Whether the card has the tracer's kernels compiled; if not, it does so on the side from now on.
    pub(crate) fn can_trace(&self, g: &Gpu) -> bool {
        let ready = g.traces();
        self.0.on_card.fetch_or(ready, Relaxed);
        ready
    }

    /// Where `rays` rays in all are traced: the card when `card` allows it and the work is worth the trip, else the
    /// processor.
    pub(crate) fn tracer(&self, card: bool, rays: u64) -> &biformis::Device {
        // (once the card is open a trip to it costs a millisecond or two, and a smaller call is worth it too: the rough
        // pictures of an object being turned, which would otherwise go to the processor just as it is busiest)
        let from = if self.0.tracing.get() == Some(&true) { CARD_OPEN_FROM } else { CARD_FROM };
        if !card || rays < from {
            return &self.0.cpu;
        }
        // (the card the layers are put together on, so that a picture with an object in it never leaves it)
        let got = self.gpu();
        self.0.tracing.get_or_init(|| {
            self.note(&format!("3D objects traced on {}", got.map_or("the processor".to_string(), |g| g.tracer.name())));
            got.is_some()
        });
        let Some(g) = got else { return &self.0.cpu };
        // (the first time, the driver compiles the kernels for a few seconds: on the side, from now)
        g.traces();
        self.0.on_card.store(true, Relaxed);
        &g.tracer
    }
}

/// The last few things worked out, by what they came from. The oldest goes first.
pub(crate) struct Shelf<K, V> {
    most: usize,
    kept: Mutex<Vec<(K, V)>>,
}

impl<K: PartialEq, V: Clone> Shelf<K, V> {
    pub const fn new(most: usize) -> Shelf<K, V> {
        Shelf { most, kept: Mutex::new(Vec::new()) }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<(K, V)>> {
        // (a list is whole whatever happened to the thread that had it)
        self.kept.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn get(&self, key: &K) -> Option<V> {
        self.find(|k| k == key)
    }

    /// What is kept under the key that `is` it (for one not at hand as a `K`).
    pub fn find(&self, is: impl Fn(&K) -> bool) -> Option<V> {
        self.lock().iter().find(|k| is(&k.0)).map(|k| k.1.clone())
    }

    /// Keeps `v`; what another thread has put there for the same key meanwhile stays, and is what comes back.
    pub fn put(&self, key: K, v: V) -> V {
        let mut kept = self.lock();
        if let Some(k) = kept.iter().find(|k| k.0 == key) {
            return k.1.clone();
        }
        if kept.len() >= self.most {
            kept.remove(0);
        }
        kept.push((key, v.clone()));
        v
    }

    pub fn get_or(&self, key: K, make: impl FnOnce() -> V) -> V {
        self.get(&key).unwrap_or_else(|| self.put(key, make()))
    }
}

/// Gives up careful pictures of 3D objects that are out of date before they are done. The one who draws gets a clone of it
/// ([`Renderer::stop`](crate::iconrender::Renderer::stop)), the one who asks for pictures calls [`Stop::now`].
#[derive(Clone, Debug, Default)]
pub struct Stop(Arc<AtomicU64>);

impl Stop {
    /// Gives up what is being drawn now. (Rough pictures, drawn while an object is turned, are finished all the same.)
    pub fn now(&self) {
        self.0.fetch_add(1, Relaxed);
    }

    /// How many times it was called: a picture begun at one count and done at another was given up.
    pub fn count(&self) -> u64 {
        self.0.load(Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shelf_keeps_the_last_ones_and_the_first_answer() {
        let s = Shelf::new(2);
        assert_eq!((s.get_or(1, || 'a'), s.get_or(1, || 'b')), ('a', 'a'));
        s.put(2, 'b');
        s.put(3, 'c');
        assert_eq!((s.get(&1), s.get(&2), s.get(&3)), (None, Some('b'), Some('c')));
        assert_eq!(s.put(3, 'd'), 'c');
    }

    #[test]
    fn an_engine_on_the_processor_opens_no_card() {
        let e = Engine::on_processor();
        assert!(e.card_name().is_none() && !e.wait_for_card(Duration::ZERO) && !e.traces_on_card());
    }
}
