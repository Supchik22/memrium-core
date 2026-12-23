//! Drawing an `IconDoc`: the layers are rasterised from their SVG, placed, recoloured for the clear and tinted looks and put
//! together with their blend modes. A layer with Liquid Glass also gets a shadow, frosts and bends what is behind it, lets
//! some of it through and catches light on its edges. `import_svg` makes a document out of an existing SVG icon, one layer
//! for each of its shapes.

use crate::icondoc::*;
use crate::svgedit::{self, ElementEdit, Outline, SvgDoc};
use image::{Rgba, RgbaImage};
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

pub(crate) mod gpu;
mod looks;
mod tune;

pub use looks::{Palette, DEFAULT_TINT, TRANSLUCENT_FADE};
pub use tune::*;

use crate::engine::{Engine, Stop};
use crate::error::Error;
use looks::{is_black_plate, treat};

/// Where the time of drawing goes, in nanoseconds: the layers' SVGs, getting a render ready for the card, the card's work,
/// the processor's `composite`. Read by examples/icon_bench.
pub static PROF: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

fn prof(k: usize, since: std::time::Instant) {
    PROF[k].fetch_add(since.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
}

// ----------------------------------------------------------------------------------------------- pixel buffers

thread_local! {
    /// Planes that were let go on this thread, for the next that are asked for.
    static SPARE: std::cell::RefCell<Vec<Vec<f32>>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// How much the spare planes of a thread may hold, in numbers (24 MB).
const SPARE_ROOM: usize = 6 << 20;

/// One plane of a picture: numbers row by row. A drawing takes and lets go of dozens of these for every layer, and room
/// of this size asked from the system each time comes as fresh pages, which costs more than the sums done in them (and
/// the threads of a theme build wait on each other for it): a plane let go is kept for the next one of its size.
#[derive(Default)]
pub struct Plane(Vec<f32>);

impl Plane {
    /// A plane of `len` numbers holding whatever was left there: for one that is written before it is read.
    fn any(len: usize) -> Plane {
        let kept = SPARE.with(|s| {
            let mut s = s.borrow_mut();
            s.iter().position(|v| v.len() == len).map(|k| s.swap_remove(k))
        });
        Plane(kept.unwrap_or_else(|| vec![0.0; len]))
    }

    fn filled(len: usize, v: f32) -> Plane {
        let mut p = Plane::any(len);
        p.0.fill(v);
        p
    }

    fn of(src: &[f32]) -> Plane {
        let mut p = Plane::any(src.len());
        p.0.copy_from_slice(src);
        p
    }
}

impl Clone for Plane {
    fn clone(&self) -> Plane {
        Plane::of(&self.0)
    }
}

impl std::ops::Deref for Plane {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        &self.0
    }
}

impl std::ops::DerefMut for Plane {
    fn deref_mut(&mut self) -> &mut [f32] {
        &mut self.0
    }
}

impl std::ops::Drop for Plane {
    fn drop(&mut self) {
        let v = std::mem::take(&mut self.0);
        if v.is_empty() || v.len() > SPARE_ROOM {
            return;
        }
        // (a thread that is ending has no room left to keep it in)
        let _ = SPARE.try_with(|s| {
            let mut s = s.borrow_mut();
            // room is made by letting planes of other sizes go first: the size being drawn now is the one wanted next
            let mut held: usize = s.iter().map(|o| o.len()).sum();
            while held + v.len() > SPARE_ROOM {
                let Some(k) = s.iter().position(|o| o.len() != v.len()) else { return };
                held -= s.swap_remove(k).len();
            }
            s.push(v);
        });
    }
}

/// A square picture of floats, premultiplied: planes r, g, b, a.
#[derive(Clone)]
pub struct Buf {
    /// its side in pixels
    pub n: usize,
    /// red, green, blue and alpha, premultiplied
    pub c: [Plane; 4],
    /// it began as an opaque picture that fills the square (what is behind an icon)
    pub(crate) ground: bool,
}

impl Buf {
    /// An empty one.
    pub fn new(n: usize) -> Buf {
        Buf { n, c: [0; 4].map(|_| Plane::filled(n * n, 0.0)), ground: false }
    }

    /// Of a picture with straight alpha.
    pub fn from_image(img: &RgbaImage) -> Buf {
        let n = img.width() as usize;
        let mut b = Buf::new(n);
        for (i, p) in img.pixels().enumerate() {
            let a = p[3] as f32 / 255.0;
            b.c[0][i] = p[0] as f32 / 255.0 * a;
            b.c[1][i] = p[1] as f32 / 255.0 * a;
            b.c[2][i] = p[2] as f32 / 255.0 * a;
            b.c[3][i] = a;
        }
        b
    }

    /// With straight alpha again.
    pub fn to_image(&self) -> RgbaImage {
        let mut img = RgbaImage::new(self.n as u32, self.n as u32);
        for (i, p) in img.pixels_mut().enumerate() {
            let a = self.c[3][i].clamp(0.0, 1.0);
            // (nothing here is below zero, so adding a half and cutting rounds)
            let un = |v: f32| if a > 0.0 { ((v / a).clamp(0.0, 1.0) * 255.0 + 0.5) as u8 } else { 0 };
            *p = Rgba([un(self.c[0][i]), un(self.c[1][i]), un(self.c[2][i]), (a * 255.0 + 0.5) as u8]);
        }
        img
    }

    /// `sample` of one plane.
    fn sample_plane(&self, k: usize, x: f32, y: f32) -> f32 {
        let n = self.n;
        let (x, y) = (x.clamp(0.0, n as f32 - 1.001), y.clamp(0.0, n as f32 - 1.001));
        let (x0, y0) = (x as usize, y as usize);
        let (fx, fy) = (x - x0 as f32, y - y0 as f32);
        let (top, bottom) = (&self.c[k][y0 * n + x0..y0 * n + x0 + 2], &self.c[k][(y0 + 1) * n + x0..(y0 + 1) * n + x0 + 2]);
        top[0] * (1.0 - fx) * (1.0 - fy) + top[1] * fx * (1.0 - fy) + bottom[0] * (1.0 - fx) * fy + bottom[1] * fx * fy
    }

    /// Bilinear sample of the four planes at (x, y) in pixels.
    fn sample(&self, x: f32, y: f32) -> [f32; 4] {
        let n = self.n;
        let (x, y) = (x.clamp(0.0, n as f32 - 1.001), y.clamp(0.0, n as f32 - 1.001));
        let (x0, y0) = (x as usize, y as usize);
        let (fx, fy) = (x - x0 as f32, y - y0 as f32);
        let at = |xx: usize, yy: usize, k: usize| self.c[k][yy * n + xx];
        let mut out = [0.0; 4];
        for k in 0..4 {
            out[k] = at(x0, y0, k) * (1.0 - fx) * (1.0 - fy) + at(x0 + 1, y0, k) * fx * (1.0 - fy) + at(x0, y0 + 1, k) * (1.0 - fx) * fy + at(x0 + 1, y0 + 1, k) * fx * fy;
        }
        out
    }
}

/// A part of a picture: columns `x0..x1` of rows `y0..y1`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Rect {
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
}

impl Rect {
    /// Wider by `d` pixels on every side, inside a picture of `n` pixels.
    fn grow(self, d: usize, n: usize) -> Rect {
        Rect { x0: self.x0.saturating_sub(d), y0: self.y0.saturating_sub(d), x1: (self.x1 + d).min(n), y1: (self.y1 + d).min(n) }
    }
}

/// The part of an `n` x `n` plane that holds everything above zero in it; None when nothing is.
fn bounds(plane: &[f32], n: usize) -> Option<Rect> {
    let filled = |y: usize| plane[y * n..(y + 1) * n].iter().any(|&v| v > 0.0);
    let y0 = (0..n).find(|&y| filled(y))?;
    let y1 = (y0..n).rev().find(|&y| filled(y))? + 1;
    let (mut x0, mut x1) = (n, 0);
    for y in y0..y1 {
        let row = &plane[y * n..(y + 1) * n];
        if let Some(a) = row[..x0].iter().position(|&v| v > 0.0) {
            x0 = a;
        }
        if let Some(b) = row[x1..].iter().rposition(|&v| v > 0.0) {
            x1 += b + 1;
        }
    }
    Some(Rect { x0, y0, x1, y1 })
}

/// A blur close to a Gaussian of deviation `sigma` is three passes of a box, across and down. This is the radius of that
/// box; None when there is nothing to blur.
fn box_radius(sigma: f32) -> Option<usize> {
    if sigma < 0.3 {
        return None;
    }
    let r = (((12.0 * sigma * sigma / 3.0 + 1.0).sqrt().round() as usize).max(1) | 1) / 2;
    (r > 0).then_some(r)
}

/// How many lines the blur runs side by side.
const LANES: usize = 8;

/// The three box passes of a blur over `LANES` lines of `len` pixels at once. The lines lie side by side in `a` (pixel k of
/// line l at `(r + k) * LANES + l`), with `r` pixels of nothing before and after them, which stand for what is outside the
/// picture; `b` is as big, and the result is left there. The mean of a box is from a running sum, kept in f64: in f32 what
/// is added and taken off again leaves a residue that stays on the rest of the line (and on the rows after the shapes),
/// which shows as streaks in the shadows. A running sum waits for itself at every pixel, which is why several lines are
/// run at once; and all three passes are done here, on a few lines that stay in the processor's cache, instead of each
/// pass going over the whole plane.
#[inline(always)]
fn box3(a: &mut [f64], b: &mut [f64], len: usize, r: usize) {
    let norm = 1.0 / (2 * r + 1) as f64;
    let (mut src, mut dst) = (a, b);
    for pass in 0..3 {
        let mut sum = [0.0f64; LANES];
        for head in src[..2 * r * LANES].chunks_exact(LANES) {
            for l in 0..LANES {
                sum[l] += head[l];
            }
        }
        for i in 0..len {
            let add = &src[(i + 2 * r) * LANES..(i + 2 * r + 1) * LANES];
            for l in 0..LANES {
                sum[l] += add[l];
            }
            let out = &mut dst[(i + r) * LANES..(i + r + 1) * LANES];
            for l in 0..LANES {
                out[l] = (sum[l] * norm).max(0.0);
            }
            let sub = &src[i * LANES..(i + 1) * LANES];
            for l in 0..LANES {
                sum[l] -= sub[l];
            }
        }
        if pass < 2 {
            std::mem::swap(&mut src, &mut dst);
        }
    }
}

/// The blur of box radius `r` of the part `w` of a plane, in place, as if there were nothing round that part: all the
/// passes across first, then all the passes down (they are sums along one axis each, so the order between the axes does
/// not matter), the passes down only for the columns `cols`. `pad` is room to work in.
#[inline(always)]
fn blur_part(plane: &mut [f32], n: usize, r: usize, w: Rect, cols: (usize, usize), pad: &mut Vec<f64>) {
    let len = w.x1 - w.x0;
    let size = (len + 2 * r) * LANES;
    let rows_of = |pad: &mut Vec<f64>, plane: Shared, y: usize| {
        pad.clear();
        pad.resize(2 * size, 0.0);
        let (a, b) = pad.split_at_mut(size);
        let rows = (w.y1 - y).min(LANES);
        for l in 0..rows {
            // SAFETY: rows y .. y + LANES are this call's alone
            let row = unsafe { plane.row(y + l, w.x0, w.x1) };
            for (k, &v) in row.iter().enumerate() {
                a[(r + k) * LANES + l] = v as f64;
            }
        }
        box3(a, b, len, r);
        for l in 0..rows {
            let row = unsafe { plane.row(y + l, w.x0, w.x1) };
            for (k, v) in row.iter_mut().enumerate() {
                *v = b[(r + k) * LANES + l] as f32;
            }
        }
    };
    let height = w.y1 - w.y0;
    let csize = (height + 2 * r) * LANES;
    let cols_of = |pad: &mut Vec<f64>, plane: Shared, x: usize| {
        pad.clear();
        pad.resize(2 * csize, 0.0);
        let (a, b) = pad.split_at_mut(csize);
        let lanes = (cols.1 - x).min(LANES);
        for k in 0..height {
            // SAFETY: columns x .. x + LANES are this call's alone
            let from = unsafe { plane.row(w.y0 + k, x, x + lanes) };
            for l in 0..lanes {
                a[(r + k) * LANES + l] = from[l] as f64;
            }
        }
        box3(a, b, height, r);
        for k in 0..height {
            let to = unsafe { plane.row(w.y0 + k, x, x + lanes) };
            for l in 0..lanes {
                to[l] = b[(r + k) * LANES + l] as f32;
            }
        }
    };
    let plane = Shared(plane.as_mut_ptr(), n);
    let row_runs: Vec<usize> = (w.y0..w.y1).step_by(LANES).collect();
    let col_runs: Vec<usize> = (cols.0..cols.1).step_by(LANES).collect();
    let threads = wide_threads(len * height);
    if threads <= 1 {
        for &y in &row_runs {
            rows_of(pad, plane, y);
        }
        for &x in &col_runs {
            cols_of(pad, plane, x);
        }
        return;
    }
    // (on all cores: runs of rows, then runs of columns, handed out in turn, each thread with its own pad)
    for (runs, by_rows) in [(&row_runs, true), (&col_runs, false)] {
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|sc| {
            for _ in 0..threads {
                sc.spawn(|| {
                    let mut pad = Vec::new();
                    loop {
                        let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(&at) = runs.get(k) else { break };
                        if by_rows {
                            rows_of(&mut pad, plane, at)
                        } else {
                            cols_of(&mut pad, plane, at)
                        }
                    }
                });
            }
        });
    }
}

/// A plane (`n` across) that threads write disjoint parts of.
#[derive(Clone, Copy)]
struct Shared(*mut f32, usize);
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

impl Shared {
    /// Pixels `x0 .. x1` of row `y`.
    ///
    /// SAFETY: in the plane, and no other thread is given any of them meanwhile.
    #[allow(clippy::mut_from_ref)]
    unsafe fn row(&self, y: usize, x0: usize, x1: usize) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.0.add(y * self.1 + x0), x1 - x0) }
    }
}

thread_local! {
    /// Whether the passes over a picture drawn on this thread may take all the cores: only where one picture is drawn at a
    /// time and someone waits for it (the editor's preview, an object being turned); a theme, drawn an icon a core on all
    /// of them already, is not helped.
    static WIDE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While it lives, the passes over the pictures drawn on this thread may take all the cores (or not): `Renderer::all_cores`
/// for as long as that renderer draws.
struct Cores(bool);

impl Cores {
    fn all(on: bool) -> Cores {
        Cores(WIDE.with(|w| w.replace(on)))
    }
}

impl std::ops::Drop for Cores {
    fn drop(&mut self) {
        WIDE.with(|w| w.set(self.0));
    }
}

/// The threads for a pass over `pixels` pixels: 1 when it is small or the cores are not to be taken.
pub(crate) fn wide_threads(pixels: usize) -> usize {
    if !WIDE.with(|w| w.get()) || pixels < 128 * 128 {
        return 1;
    }
    std::thread::available_parallelism().map_or(4, |n| n.get()).min(16)
}

/// The blur of a plane that is empty outside `filled`: only the part the blur reaches is worked on (the rest stays empty, as
/// the blur of nothing is). Returns that part.
#[inline(always)]
fn blur_grow(plane: &mut [f32], n: usize, sigma: f32, filled: Rect, room: &mut Vec<f64>) -> Rect {
    let Some(r) = box_radius(sigma) else { return filled };
    let reach = filled.grow(3 * r, n);
    blur_part(plane, n, r, reach, (reach.x0, reach.x1), room);
    reach
}

/// The blur of a plane of which only the part `need` is wanted afterwards: what is further from it than the three passes
/// reach is left out. That makes the edge of what is worked on wrong, a box further in with each pass, which is as far
/// as `need` begins; outside `need` the plane is left half blurred.
#[inline(always)]
fn blur_need(plane: &mut [f32], n: usize, sigma: f32, need: Rect, room: &mut Vec<f64>) {
    let Some(r) = box_radius(sigma) else { return };
    blur_part(plane, n, r, need.grow(3 * r, n), (need.x0, need.x1), room);
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// how hard the screened edge light works: the power of (1 - colour) is 1 + this * light
const HUE_GAIN: f32 = 16.0;

fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// `src` scaled by `s` about the centre and moved by `off` pixels.
fn transform(src: &Buf, s: f32, off: [f32; 2]) -> Buf {
    if (s - 1.0).abs() < 1e-4 && off[0].abs() < 1e-3 && off[1].abs() < 1e-3 {
        return src.clone();
    }
    let n = src.n;
    let c = n as f32 / 2.0;
    let mut out = Buf::new(n);
    let s = s.max(0.01);
    for y in 0..n {
        for x in 0..n {
            let sx = (x as f32 + 0.5 - c - off[0]) / s + c - 0.5;
            let sy = (y as f32 + 0.5 - c - off[1]) / s + c - 0.5;
            if sx < -1.0 || sy < -1.0 || sx > n as f32 || sy > n as f32 {
                continue;
            }
            let v = src.sample(sx, sy);
            for k in 0..4 {
                out.c[k][y * n + x] = v[k];
            }
        }
    }
    out
}

/// The picture `src` (any size, straight alpha) laid premultiplied on an empty `n` x `n` picture with its top left corner
/// at `at`.
fn place_at(src: &RgbaImage, n: usize, at: [i32; 2]) -> Buf {
    let mut out = Buf::new(n);
    let m = src.width() as i32;
    let raw = src.as_raw();
    let (x0, x1) = (at[0].max(0), (at[0] + m).min(n as i32));
    for y in at[1].max(0)..(at[1] + m).min(n as i32) {
        for x in x0..x1 {
            let p = &raw[((y - at[1]) * m + x - at[0]) as usize * 4..][..4];
            if p[3] == 0 {
                continue;
            }
            let (i, a) = (y as usize * n + x as usize, p[3] as f32 / 255.0);
            out.c[0][i] = p[0] as f32 / 255.0 * a;
            out.c[1][i] = p[1] as f32 / 255.0 * a;
            out.c[2][i] = p[2] as f32 / 255.0 * a;
            out.c[3][i] = a;
        }
    }
    out
}

// ----------------------------------------------------------------------------------------------- blending

fn blend_channel(mode: Blend, cb: f32, cs: f32) -> f32 {
    match mode {
        Blend::Normal => cs,
        Blend::Multiply => cb * cs,
        Blend::Screen => cb + cs - cb * cs,
        Blend::Overlay => {
            if cb <= 0.5 {
                2.0 * cb * cs
            } else {
                1.0 - 2.0 * (1.0 - cb) * (1.0 - cs)
            }
        }
        Blend::Darken => cb.min(cs),
        Blend::Lighten => cb.max(cs),
        Blend::Plus => (cb + cs).min(1.0),
    }
}

/// Put colour `cs` of alpha `a` over pixel `i` of `dst`.
fn put(dst: &mut Buf, i: usize, cs: [f32; 3], a: f32, mode: Blend) {
    if a <= 0.0 {
        return;
    }
    let ab = dst.c[3][i];
    for k in 0..3 {
        let pm = dst.c[k][i];
        let cb = if ab > 0.0 { (pm / ab).clamp(0.0, 1.0) } else { 0.0 };
        dst.c[k][i] = (1.0 - ab) * a * cs[k] + (1.0 - a) * pm + ab * a * blend_channel(mode, cb, cs[k]);
    }
    dst.c[3][i] = a + ab - a * ab;
}

// ----------------------------------------------------------------------------------------------- shapes

fn inside(shape: Shape, x: f32, y: f32, corner: f32) -> bool {
    match shape {
        Shape::None => true,
        Shape::Circle => x * x + y * y <= 1.0,
        Shape::Rounded => {
            let r = (0.44 * corner).clamp(0.04, 1.0);
            let (qx, qy) = (x.abs() - (1.0 - r), y.abs() - (1.0 - r));
            (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt() + qx.max(qy).min(0.0) <= r
        }
        Shape::Squircle => {
            let k = (2.0 + 3.0 / corner.max(0.2)).min(14.0);
            x.abs().powf(k) + y.abs().powf(k) <= 1.0
        }
        // a true superellipse, the curve Apple's icons are close to: the corner flows into the sides with no seam
        Shape::Super => {
            let k = (5.0 / corner.max(0.4)).clamp(2.5, 12.0);
            x.abs().powf(k) + y.abs().powf(k) <= 1.0
        }
    }
}

/// How much of each pixel the shape of half size `half` centred on the canvas covers (4 x 4 samples).
fn shape_mask(shape: Shape, n: usize, half: f32, corner: f32) -> Vec<f32> {
    let c = n as f32 / 2.0;
    let mut out = vec![0.0f32; n * n];
    let at = |x: f32, y: f32| inside(shape, (x - c) / half, (y - c) / half, corner);
    // the pixels well inside or outside need one look; only those on the edge are sampled finely (a coarse coverage steps
    // along a straight edge, and the glass lights the steps as a comb)
    const S: usize = 16;
    for y in 0..n {
        for x in 0..n {
            let (fx, fy) = (x as f32, y as f32);
            let corners = [at(fx, fy), at(fx + 1.0, fy), at(fx, fy + 1.0), at(fx + 1.0, fy + 1.0), at(fx + 0.5, fy + 0.5)];
            if corners.iter().all(|&v| v == corners[0]) {
                out[y * n + x] = if corners[0] { 1.0 } else { 0.0 };
                continue;
            }
            let mut hit = 0;
            for sy in 0..S {
                for sx in 0..S {
                    if at(fx + (sx as f32 + 0.5) / S as f32, fy + (sy as f32 + 0.5) / S as f32) {
                        hit += 1;
                    }
                }
            }
            out[y * n + x] = hit as f32 / (S * S) as f32;
        }
    }
    out
}

// ----------------------------------------------------------------------------------------------- the renderer

fn hash_of(parts: &[&dyn Fn(&mut std::collections::hash_map::DefaultHasher)]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for p in parts {
        p(&mut h);
    }
    h.finish()
}

/// Draws documents. It keeps the rasters of layers, so that changing a setting does not draw the SVGs again.
/// One picture of `Renderer::render_many`: a look, without its plate or with it, `n` pixels, the tinted looks in the colour
/// `tint` instead of the accent.
#[derive(Clone, Copy, Debug)]
pub struct Want {
    /// the look
    pub look: Appearance,
    /// without its plate (`Renderer::bare`)
    pub bare: bool,
    /// the side in pixels
    pub n: u32,
    /// the colour of a tinted look, when not the renderer's own
    pub tint: Option<[f32; 3]>,
}

/// What `render_many` has gathered so far.
#[derive(Default)]
struct Gather {
    job: gpu::Job,
    pictures: Vec<Gathered>,
}

enum Gathered {
    /// the next picture of the job
    Card,
    Done(RgbaImage),
}

/// Draws documents. It keeps the rasters of layers, so that changing a setting does not draw the SVGs again.
pub struct Renderer {
    engine: Engine,
    /// the colour of the tinted looks
    pub tint: [f32; 3],
    /// the darkest parts of a picture go deeper than the plate in the light tinted look (`Palette::sharp`)
    pub sharp_tint: bool,
    /// a picture may take all the cores: only where one is drawn at a time and someone waits for it (an editor's preview);
    /// many pictures, each on a thread of its own, are not helped
    pub all_cores: bool,
    /// lets another thread give up the careful pictures this one draws; without it they are always finished
    pub stop: Option<Stop>,
    rasters: HashMap<(u64, u32), Arc<RgbaImage>>,
    /// the flat version: every glass is replaced by a very plain one (a faint edge light and a small shadow)
    pub flat: bool,
    /// the global glass strength, applied on top of every glass setting
    pub tune: GlassTune,
    /// what is behind the icon (opaque): the glass blurs and bends it, and the picture then holds it
    pub backdrop: Option<Arc<RgbaImage>>,
    /// the layers only, cut to the plate but without it (on nothing): the shell draws the plate itself, as live glass over
    /// what is really behind the icon (the clear looks, see `LIVE_SUFFIX`)
    pub bare: bool,
    /// draw on the processor even when there is a graphics card
    pub cpu: bool,
    /// draw on the processor whenever the graphics card is busy with another thread's picture, instead of waiting for it
    /// (the threads of a theme build: the card draws one picture at a time, and the cores would stand idle meanwhile)
    pub share_card: bool,
    /// draw the tinted looks in this colour instead of `tint` (the look that tints each icon by its own colour)
    pub tint_override: Option<[f32; 3]>,
    /// the tinted looks take the colour of each icon instead of the accent (drawn by `render`, which finds that colour)
    pub tint_by_icon: bool,
    /// the pictures `render_many` is gathering: `render` leaves them here instead of drawing them
    gather: Option<Gather>,
    /// where on the card the next picture is to be left (`live`)
    pub(crate) target: Option<crate::live::Target>,
    /// the coverage of the plate's shape: (shape, size, corner)
    masks: HashMap<(u8, u32, u32), Arc<Vec<f32>>>,
    /// the wallpaper last resized, and what it was made of
    behind: Option<(Arc<RgbaImage>, Arc<RgbaImage>)>,
    /// the plate's masks blurred for its glass edge
    blurs: HashMap<(u8, u32, u32), Blurs>,
    /// pictures of the plate alone (on nothing), as the processor draws them
    plates: Vec<(PlateKey, Arc<Buf>)>,
    /// the dark look is being drawn from the settings of another look
    in_dark: bool,
    /// draw 3D objects roughly, as the editor does while something is dragged
    pub draft: bool,
    /// how many rays a side of a pixel the rough pictures have (0: one ray, with half the bounces in glass and no jitter;
    /// as many as [`Renderer::full_samples`]: as careful as the final picture, and the same)
    pub draft_samples: u32,
    /// draw 3D objects with one ray a pixel (sharp, a little rough at the edges): the editor's first picture once a drag is
    /// over, before the careful one
    pub quick: bool,
    /// the colour of the icon being drawn, when its plate is to be of that colour (`GlassTune::dress`)
    own: Option<[f32; 3]>,
    /// the icon being drawn is a folder or a file (`IconContext::is_object`): its layers are not dressed
    object: bool,
    /// how much of the side the drawing takes (`fit_of` the document being drawn)
    fit: f32,
    /// the colours found of icons: by all that the layers of a document are
    colours: HashMap<u64, [f32; 3]>,
    /// the SVGs of layers as they were read (None: not an SVG that can be drawn)
    trees: HashMap<u64, Option<Arc<resvg::usvg::Tree>>>,
}

/// All that the picture of a plate on nothing comes from.
#[derive(Clone, Copy, PartialEq)]
struct PlateKey {
    n: u32,
    shape: Shape,
    corner: f32,
    filled: bool,
    top: [f32; 3],
    bottom: [f32; 3],
    glass: Glass,
    flat: bool,
    tune: GlassTune,
}

/// The glass of the flat version: no bending, frosting or see-through, only a faint light on the edge and a small shadow.
fn primitive_glass(g: Glass) -> Glass {
    if !g.enabled {
        return g;
    }
    Glass { enabled: true, specular: 0.2, blur: 0.0, refraction: 0.0, translucency: 0.0, shadow: ShadowKind::Neutral, shadow_amount: 0.15, ..Glass::default() }
}

/// What a layer or group contributes at the top of the drawing: scale and shift (in pixels) of everything below it.
#[derive(Clone, Copy)]
struct Place {
    scale: f32,
    off: [f32; 2],
}

/// A part of the picture of a document's square ([`Renderer::render_part`]), in pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Part {
    /// the side of the whole square
    pub side: u32,
    /// where in it the part begins
    pub at: [i32; 2],
    /// how big the part is
    pub size: [u32; 2],
}

/// The layers of a document with no glass, ready to be laid on each other.
enum Flat<'a> {
    Layer(&'a Layer, Props),
    Group(Vec<Flat<'a>>, Props),
}

/// ... and drawn, for some rows.
enum Drawn {
    Layer(RgbaImage, Props),
    Group(Vec<Drawn>, Props),
}

/// The colour `cs` of alpha `a` over `under`, premultiplied (`put` of one pixel).
#[inline(always)]
fn over(under: [f32; 4], cs: [f32; 3], a: f32, mode: Blend) -> [f32; 4] {
    let ab = under[3];
    let mix = |k: usize| {
        let cb = if ab > 0.0 { (under[k] / ab).clamp(0.0, 1.0) } else { 0.0 };
        (1.0 - ab) * a * cs[k] + (1.0 - a) * under[k] + ab * a * blend_channel(mode, cb, cs[k])
    };
    [mix(0), mix(1), mix(2), a + ab - a * ab]
}

/// Row `y` of `all` laid over `row`.
fn lay(all: &[Drawn], y: usize, row: &mut [[f32; 4]]) {
    for d in all {
        match d {
            Drawn::Layer(img, p) => {
                let line = &img.as_raw()[y * row.len() * 4..][..row.len() * 4];
                for (u, q) in row.iter_mut().zip(line.chunks_exact(4)).filter(|(_, q)| q[3] != 0) {
                    let a = (q[3] as f32 / 255.0 * p.opacity).clamp(0.0, 1.0);
                    *u = over(*u, [q[0], q[1], q[2]].map(|v| v as f32 / 255.0), a, p.blend);
                }
            }
            Drawn::Group(inside, p) => {
                let mut own = vec![[0.0f32; 4]; row.len()];
                lay(inside, y, &mut own);
                for (u, q) in row.iter_mut().zip(&own).filter(|(_, q)| q[3] > 0.0) {
                    *u = over(*u, [q[0] / q[3], q[1] / q[3], q[2] / q[3]], (q[3] * p.opacity).clamp(0.0, 1.0), p.blend);
                }
            }
        }
    }
}

impl Renderer {
    /// The rays a side of a pixel of a careful picture of 3D objects `n` pixels across: 3 by 3 for a small icon, where
    /// every pixel shows; 2 by 2 for a big one, as smooth to the eye and twice as quick.
    pub fn full_samples(n: usize) -> u32 {
        if n <= 384 {
            3
        } else {
            2
        }
    }

    /// A renderer that draws on `engine`'s card and shares its memory, with the reference glass.
    pub fn new(engine: &Engine) -> Renderer {
        Renderer {
            engine: engine.clone(),
            tint: DEFAULT_TINT,
            sharp_tint: true,
            all_cores: false,
            stop: None,
            rasters: HashMap::new(),
            flat: false,
            tune: GlassTune::default(),
            backdrop: None,
            bare: false,
            cpu: false,
            share_card: false,
            tint_override: None,
            tint_by_icon: false,
            target: None,
            gather: None,
            masks: HashMap::new(),
            behind: None,
            blurs: HashMap::new(),
            plates: Vec::new(),
            in_dark: false,
            draft: false,
            draft_samples: 0,
            quick: false,
            own: None,
            object: false,
            fit: plate_fit(),
            colours: HashMap::new(),
            trees: HashMap::new(),
        }
    }

    /// The engine it draws on.
    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    /// What it makes the clear and tinted looks of now.
    pub fn palette(&self) -> Palette {
        Palette { tint: self.tint_override.unwrap_or(self.tint), clear: self.tune.clear_style(), sharp: self.sharp_tint }
    }

    /// The coverage of the plate's shape in a picture of `n` pixels, worked out once for each size.
    fn mask(&mut self, shape: Shape, n: u32) -> Arc<Vec<f32>> {
        let corner = self.tune.corner;
        self.masks.entry((shape.code(), n, corner.to_bits())).or_insert_with(|| Arc::new(shape_mask(shape, n as usize, n as f32 * plate_fit() / 2.0, corner))).clone()
    }

    /// The one colour of an icon: its layers' colours averaged, the more saturated the more weight, made bright and rich enough
    /// to tint a plate with. A grey icon gets a graphite.
    pub fn icon_colour(&mut self, doc: &IconDoc) -> [f32; 3] {
        if let Some(c) = doc.icon_tint {
            return c;
        }
        self.found_colour(doc)
    }

    /// The colour found from the layers, whatever was set by hand.
    pub fn found_colour(&mut self, doc: &IconDoc) -> [f32; 3] {
        let key = hash_of(&[&|h| format!("{:?}", doc.nodes).hash(h)]);
        if let Some(c) = self.colours.get(&key) {
            return *c;
        }
        let c = self.find_colour(doc);
        if self.colours.len() > 64 {
            self.colours.clear();
        }
        self.colours.insert(key, c);
        c
    }

    fn find_colour(&mut self, doc: &IconDoc) -> [f32; 3] {
        let (bare, over, own) = (self.bare, self.tint_override.take(), self.own.take());
        // (a picture of its own, drawn now, whatever `render_many` is gathering; always by the processor: the card's differs
        // by a hair, and the mark of a theme's picture holds this colour)
        let (gather, cpu) = (self.gather.take(), std::mem::replace(&mut self.cpu, true));
        // (and always in the same light: the colour is remembered, and a plate must not change it as the light goes round)
        let light = std::mem::replace(&mut self.tune.light, GlassTune::NEUTRAL.light);
        self.bare = true;
        let img = self.render_as(doc, Appearance::Default, 64);
        (self.bare, self.tune.light) = (bare, light);
        (self.gather, self.cpu) = (gather, cpu);
        self.tint_override = over;
        self.own = own;
        let (mut sum, mut w_sum) = ([0.0f32; 3], 0.0f32);
        for p in img.pixels() {
            let c = [p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0];
            let sat = c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2]);
            let w = p[3] as f32 / 255.0 * (0.02 + sat * sat);
            for k in 0..3 {
                sum[k] += c[k] * w;
            }
            w_sum += w;
        }
        if w_sum < 1e-3 {
            return [0.42, 0.44, 0.50];
        }
        let c = [sum[0] / w_sum, sum[1] / w_sum, sum[2] / w_sum];
        let (hi, lo) = (c[0].max(c[1]).max(c[2]), c[0].min(c[1]).min(c[2]));
        if hi - lo < 0.06 {
            return [0.42, 0.44, 0.50];
        }
        // brightest channel to 0.92, the colour pushed away from grey
        let k = 0.92 / hi.max(0.05);
        let c = [c[0] * k, c[1] * k, c[2] * k];
        let grey = (c[0] + c[1] + c[2]) / 3.0;
        [0, 1, 2].map(|i| (grey + (c[i] - grey) * 1.2).clamp(0.0, 1.0))
    }

    /// The drawn layer (straight alpha, `n` x `n`), recoloured when its settings or the look ask for it.
    pub fn raster(&mut self, layer: &Layer, props: &Props, app: Appearance, n: u32) -> Arc<RgbaImage> {
        let by = self.palette();
        let style = by.clear;
        let treated = (app.is_clear() && style != ClearStyle::Colour) || app.is_tinted();
        // (in a picture that is no icon a photo is drawn as sharp as it is; the icons keep looking as they do)
        let photo = self.fit == 1.0;
        let key_in = |look: Option<Appearance>| {
            hash_of(&[
                &|h| photo.hash(h),
                &|h| layer.svg.hash(h),
                &|h| props.fill.map(|c| c.map(|v| v.to_bits())).hash(h),
                &|h| gradient_bits(&props.gradient).hash(h),
                &|h| (look.map(|a| a.label()), if look.is_some_and(|a| a.is_tinted()) { (by.tint.map(|v| v.to_bits()), by.sharp) } else { ([0; 3], true) }, if look.is_some_and(|a| a.is_clear()) { style.code() } else { 0 }).hash(h),
            ])
        };
        let key = key_in(treated.then_some(app));
        if let Some(img) = self.rasters.get(&(key, n)) {
            return img.clone();
        }
        let since = std::time::Instant::now();
        // the drawing before it is recoloured is the same in every look: it is drawn once for them all
        let plain_key = key_in(None);
        let plain = self.rasters.get(&(plain_key, n)).cloned().ok_or(plain_key);
        let plain = match plain {
            Ok(img) => img,
            Err(plain_key) => {
                let mut img = self.drawing(layer, props, photo, n, [0, 0], [n, n]);
                if let Some(g) = props.gradient {
                    paint_gradient(&mut img, &g);
                }
                let img = Arc::new(img);
                self.keep(plain_key, n, img.clone());
                img
            }
        };
        if !treated {
            prof(0, since);
            return plain;
        }
        let mut img = (*plain).clone();
        for p in img.pixels_mut().filter(|p| p[3] != 0) {
            let c = treat([p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0], app, &by);
            *p = Rgba([(c[0] * 255.0 + 0.5) as u8, (c[1] * 255.0 + 0.5) as u8, (c[2] * 255.0 + 0.5) as u8, p[3]]);
        }
        let img = Arc::new(img);
        self.keep(key, n, img.clone());
        prof(0, since);
        img
    }

    /// The part `size` big at `at` of a layer's drawing `n` pixels wide, in its own colours. `photo`: a photo is as sharp as
    /// it can be.
    fn drawing(&mut self, layer: &Layer, props: &Props, photo: bool, n: u32, at: [i32; 2], size: [u32; 2]) -> RgbaImage {
        // (nothing else is worth looking into for a photo; one shape's colour does nothing to it)
        if photo && layer.svg.contains("<image") {
            let engine = self.engine.clone();
            let read = engine.kept().photos.get(hash_of(&[&|h| layer.svg.hash(h)]), || self.tree(layer, props));
            if let Some(Some(p)) = read.get() {
                return p.draw(n, at, size);
            }
        }
        self.tree(layer, props).and_then(|t| svgedit::rasterize_part(&t, n, at, size)).unwrap_or_else(|| RgbaImage::new(size[0], size[1]))
    }

    fn keep(&mut self, key: u64, n: u32, img: Arc<RgbaImage>) {
        if self.rasters.len() > 900 {
            self.rasters.clear();
        }
        self.rasters.insert((key, n), img);
    }

    /// The layer's SVG read (with the layer's one colour put in), kept for the other sizes and looks it is drawn in.
    fn tree(&mut self, layer: &Layer, props: &Props) -> Option<Arc<resvg::usvg::Tree>> {
        let key = hash_of(&[&|h| layer.svg.hash(h), &|h| props.fill.map(|c| c.map(|v| v.to_bits())).hash(h)]);
        if let Some(t) = self.trees.get(&key) {
            return t.clone();
        }
        let mut text = std::borrow::Cow::Borrowed(layer.svg.as_str());
        if let Some(fill) = props.fill {
            if let Some(d) = SvgDoc::from_text(&layer.svg) {
                let el = d.elements();
                let (has_fill, has_stroke) = el.first().map_or((true, false), |e| (e.fill.is_some(), e.stroke.is_some()));
                text = d.render_text(&[ElementEdit { index: 0, hidden: false, fill: has_fill.then_some(fill), stroke: has_stroke.then_some(fill) }], None).into();
            }
        }
        let tree = svgedit::parse_tree(&text).map(Arc::new);
        if self.trees.len() > 300 {
            self.trees.clear();
        }
        self.trees.insert(key, tree.clone());
        tree
    }

    /// Forget the drawings kept of the layers (those of a document that will not be drawn again).
    pub fn forget_layers(&mut self) {
        self.colours.clear();
        self.rasters.clear();
        self.trees.clear();
    }

    /// The plate as it is drawn: the document's own, except that the shape is the global one, and that the default look of an
    /// icon without a plate gets a light one (so that it is not the only look left bare).
    pub fn plate_for(&self, doc: &IconDoc, app: Appearance) -> Background {
        let by = self.palette();
        let mut b = by.background(doc, app);
        // (a folder or a file is the object itself: no plate in any look)
        if self.tune.plate == Shape::None || doc.context.is_object() {
            return Background { shape: Shape::None, fill: FillKind::None, glass: Glass { enabled: false, ..b.glass }, ..b };
        }
        if app == Appearance::Default && b.fill == FillKind::None {
            b = Background { fill: FillKind::System, glass: Glass { enabled: true, specular: 0.5, shadow: ShadowKind::Neutral, shadow_amount: 0.35, ..Glass::default() }, ..b };
        }
        // a plate nobody set, dressed: the icon's own colour, pale (the icon's colours are of that hue, and would be lost on
        // it at full strength)
        if let Some(c) = self.own.filter(|_| Self::plate_is_plain(doc, app)) {
            let (top, bottom) = (c.map(|v| mix(v, 1.0, 0.80)), c.map(|v| mix(v, 1.0, 0.62)));
            b = Background { fill: FillKind::Gradient, top, bottom, glass: Glass { specular: 0.6, ..b.glass }, ..b };
        }
        if (app == Appearance::Dark || self.in_dark) && is_black_plate(&b) {
            b = by.auto_background(Appearance::Dark, &b);
        }
        Background { shape: self.tune.plate, ..b }
    }

    /// Whether the plate of `doc` in look `app` is the one every icon gets (so `GlassTune::dress` may colour it). The dark
    /// look is left as it was: its one dark base for every icon is liked as it is.
    fn plate_is_plain(doc: &IconDoc, app: Appearance) -> bool {
        app == Appearance::Default && doc.background.default.fill == FillKind::None && !doc.context.is_object()
    }

    /// The glass of a layer as it is drawn: one that is not glass is made glass in the looks that dress plain icons.
    fn dressed(&self, g: Glass, app: Appearance) -> Glass {
        if self.tune.dress && !self.bare && !self.object && !g.enabled && app == Appearance::Default {
            Glass { enabled: true, specular: 0.6, refraction: 0.4, shadow: ShadowKind::Neutral, shadow_amount: 0.3, ..Glass::default() }
        } else {
            g
        }
    }

    /// The document as a picture of `n` x `n` pixels in the look `app`.
    pub fn render(&mut self, doc: &IconDoc, app: Appearance, n: u32) -> RgbaImage {
        let _cores = Cores::all(self.all_cores);
        // a look drawn from another look is that look's picture (the tinted-by-icon look asked for by the caller is not)
        if !self.tint_by_icon {
            let (from, by_icon) = doc.source(app);
            if by_icon || from != app {
                self.tint_by_icon = by_icon;
                // (a dark look borrowed from another one still gets the one black plate)
                self.in_dark = app == Appearance::Dark;
                let img = self.render_as(doc, from, n);
                self.in_dark = false;
                self.tint_by_icon = false;
                return img;
            }
        }
        self.render_as(doc, app, n)
    }

    /// The plate and the settings of every layer and group as look `app` really draws them (`GlassTune::dress` and the
    /// automatic glass of the clear and tinted looks included), for putting into another look so that it draws the same
    /// without following this one. What the look does to the colours of the layers when it draws them (the clear and tinted
    /// looks recolour) is not a setting and does not come along.
    pub fn drawn_settings(&mut self, doc: &IconDoc, app: Appearance) -> (Background, Vec<(u32, Props)>) {
        self.own = None;
        (self.object, self.fit) = (doc.context.is_object(), fit_of(doc.context));
        if self.tune.dress && !self.bare && Self::plate_is_plain(doc, app) {
            self.own = Some(self.icon_colour(doc));
        }
        let mut bg = self.plate_for(doc, app);
        self.own = None;
        // (the plate's colours as they are drawn: the system's and the automatic fills are made of the look)
        let (top, bottom) = match bg.fill {
            FillKind::Solid => (bg.top, bg.top),
            FillKind::System if app.is_dark() => (DARK_BASE_TOP, DARK_BASE_BOTTOM),
            FillKind::System => ([1.0, 1.0, 1.0], [0.90, 0.91, 0.94]),
            FillKind::Auto => (bg.top.map(|v| v + (1.0 - v) * 0.22), bg.top.map(|v| v * 0.92)),
            _ => (bg.top, bg.bottom),
        };
        let fill = match bg.fill {
            FillKind::System | FillKind::Auto => FillKind::Gradient,
            f => f,
        };
        // (the shape is the global one, which is never kept in a document: the document's own stays)
        bg = Background { shape: self.palette().background(doc, app).shape, fill, top, bottom, ..bg };
        let mut props = Vec::new();
        fn walk(r: &Renderer, nodes: &[Node], app: Appearance, out: &mut Vec<(u32, Props)>) {
            for n in nodes {
                let mut p = r.palette().props(n, app);
                if let Kind::Layer(_) = n.kind {
                    p.glass = r.dressed(p.glass, app);
                }
                out.push((n.id, p));
                walk(r, n.children(), app, out);
            }
        }
        walk(self, &doc.nodes, app, &mut props);
        (bg, props)
    }

    /// `render` of the look itself, whatever it is drawn from.
    fn render_as(&mut self, doc: &IconDoc, app: Appearance, n: u32) -> RgbaImage {
        self.own = None;
        (self.object, self.fit) = (doc.context.is_object(), fit_of(doc.context));
        if self.tune.dress && !self.bare && Self::plate_is_plain(doc, app) {
            self.own = Some(self.icon_colour(doc));
        }
        if self.tint_by_icon && app.is_tinted() && self.tint_override.is_none() {
            let c = self.icon_colour(doc);
            self.tint_override = Some(c);
            let img = self.render_as(doc, app, n);
            self.tint_override = None;
            return img;
        }
        // (the tests check the sums of the processor's version)
        let mut on_card = None;
        // (in a theme build the few icons with 3D objects are the processor's: they would hold the card for longer than the
        // hundreds of flat ones that wait for it)
        let apart = self.share_card && doc.layers().iter().any(|l| matches!(&l.kind, Kind::Layer(l) if crate::solid::Solid::is(&l.svg)));
        let engine = self.engine.clone();
        if let Some(card) = (!self.cpu && !apart && (!cfg!(test) || self.target.is_some())).then(|| engine.gpu()).flatten() {
            let mut job = self.gather.as_mut().map(|g| std::mem::take(&mut g.job)).unwrap_or_default();
            job.alone = self.gather.is_none() && !self.share_card && (n >= 256 || self.target.is_some());
            let written = gpu::write(self, card, &mut job, doc, app, n);
            if let Some(g) = &mut self.gather {
                g.job = job;
                on_card = written.then(|| RgbaImage::new(0, 0));
            } else if written {
                on_card = gpu::run(&engine, card, job, self.share_card, self.target.as_ref()).and_then(|mut v| v.pop());
                if let Some(t) = &mut self.target {
                    t.done = on_card.is_some();
                }
            }
        }
        if let (Some(g), Some(img)) = (&mut self.gather, &on_card) {
            g.pictures.push(Gathered::Card);
            return img.clone();
        }
        // the glass edge goes round the plate (not round the picture's alpha: the shadow under the plate would get it too);
        // the card has put it on already
        let edge = if on_card.is_none() { self.edge(doc, app) } else { None };
        let mut img = on_card.unwrap_or_else(|| self.render_cpu(doc, app, n));
        if let Some((shape, amount, light)) = edge {
            let mask = self.mask(shape, n);
            edge_glow(&mut img, &mask, amount, light, &engine);
        }
        if let Some(g) = &mut self.gather {
            g.pictures.push(Gathered::Done(std::mem::take(&mut img)));
        }
        img
    }

    /// The glass edge round the plate in look `app`: the plate's shape, how strong the edge is and where its light comes from.
    fn edge(&self, doc: &IconDoc, app: Appearance) -> Option<(Shape, f32, (f32, f32))> {
        if self.tune.edge_glow <= 0.0 || self.bare || self.flat {
            return None;
        }
        let bg = self.plate_for(doc, app);
        (bg.shape != Shape::None && bg.fill != FillKind::None).then(|| (bg.shape, self.tune.edge_glow, self.tune.light_toward()))
    }

    /// The wallpaper `bd` made `n` wide (the last one is kept: it is the same picture after picture).
    fn backdrop_at(&mut self, bd: Arc<RgbaImage>, n: u32) -> Arc<RgbaImage> {
        if let Some((_, img)) = self.behind.as_ref().filter(|(of, img)| Arc::ptr_eq(of, &bd) && img.width() == n) {
            return img.clone();
        }
        let img = Arc::new(image::imageops::resize(&*bd, n, n, image::imageops::FilterType::Triangle));
        self.behind = Some((bd, img.clone()));
        img
    }

    /// `edge_blurs` of the plate's mask.
    fn mask_blurs(&mut self, shape: Shape, n: u32) -> Blurs {
        let mask = self.mask(shape, n);
        self.blurs.entry((shape.code(), n, self.tune.corner.to_bits())).or_insert_with(|| Arc::new(edge_blurs(&mask, n as usize))).clone()
    }

    /// Several pictures of `doc` at once, in the order of `wants`: the card draws them in one go, many times quicker than one
    /// by one when they are small.
    pub fn render_many(&mut self, doc: &IconDoc, wants: &[Want]) -> Vec<RgbaImage> {
        let own = (self.bare, self.tint_override);
        // (the card has enough to do: nothing is written down for it)
        let engine = self.engine.clone();
        if !self.cpu && self.share_card && engine.gpu().is_some_and(|g| g.busy()) {
            self.cpu = true;
            let done = self.render_many(doc, wants);
            self.cpu = false;
            return done;
        }
        self.gather = Some(Gather::default());
        for w in wants {
            (self.bare, self.tint_override) = (w.bare, w.tint);
            self.render(doc, w.look, w.n);
        }
        let Gather { job, pictures } = self.gather.take().unwrap_or_default();
        // (nothing for the card: it is not even opened, for a renderer that is kept on the processor)
        let mut card = if job.is_empty() { None } else { engine.gpu().and_then(|g| gpu::run(&engine, g, job, self.share_card, None)).map(|v| v.into_iter()) };
        let cpu = std::mem::replace(&mut self.cpu, true);
        let done = pictures
            .into_iter()
            .zip(wants)
            .map(|(p, w)| match p {
                Gathered::Done(img) => img,
                Gathered::Card => match card.as_mut().and_then(|c| c.next()) {
                    Some(img) => img,
                    // (the card is busy: the processor)
                    None => {
                        (self.bare, self.tint_override) = (w.bare, w.tint);
                        self.render(doc, w.look, w.n)
                    }
                },
            })
            .collect();
        self.cpu = cpu;
        (self.bare, self.tint_override) = own;
        done
    }

    /// What is in the frame of the document's canvas (`Canvas`), its longer side `long` pixels. Of an icon it is `render`.
    pub fn render_canvas(&mut self, doc: &IconDoc, app: Appearance, long: u32) -> RgbaImage {
        /// a bigger square with glass in it is drawn this big and stretched: at 4096 it takes a gigabyte
        const MOST: f32 = 4096.0;
        let c = doc.canvas;
        if c.is_whole() {
            return self.render(doc, app, long);
        }
        let side = (long as f32 / c.frame[2].max(c.frame[3])).round().max(8.0);
        let part = Part { side: side as u32, at: [c.frame[0], c.frame[1]].map(|v| (v * side).round() as i32), size: c.pixels(long) };
        if let Some(img) = self.render_part(doc, app, part) {
            return img;
        }
        let side = side.min(MOST);
        let img = self.render(doc, app, side as u32);
        let [x, y, w, h] = c.frame.map(|v| (v * side).round() as u32);
        let part = image::imageops::crop_imm(&img, x, y, w.max(1), h.max(1)).to_image();
        let [w, h] = c.pixels(long);
        if part.dimensions() == (w, h) { part } else { image::imageops::resize(&part, w, h, image::imageops::FilterType::CatmullRom) }
    }

    /// The look the settings of `app` are taken from, and whether it is tinted in the icon's own colour (as `render` does it).
    fn drawn_from(&self, doc: &IconDoc, app: Appearance) -> (Appearance, bool) {
        if self.tint_by_icon { (app, app.is_tinted()) } else { doc.source(app) }
    }

    /// The layers of a picture that nothing is done to but to lay them on each other: no glass, no plate and no 3D object,
    /// whose every pixel hangs on those around it. None: it is not such a one.
    fn flat_layers<'a>(&self, doc: &'a IconDoc, app: Appearance) -> Option<Vec<Flat<'a>>> {
        fn all<'a>(r: &Renderer, nodes: &'a [Node], app: Appearance) -> Option<Vec<Flat<'a>>> {
            let mut out = Vec::new();
            for n in nodes {
                let p = r.palette().props(n, app);
                if !p.visible {
                    continue;
                }
                match &n.kind {
                    // (a gradient goes by the box of the whole shape)
                    Kind::Layer(l) if p.glass.enabled || p.gradient.is_some() || crate::solid::Solid::is(&l.svg) => return None,
                    Kind::Layer(l) => out.push(Flat::Layer(l, p)),
                    Kind::Group(g) => {
                        let still = (p.scale - 1.0).abs() < 1e-4 && p.offset == [0.0, 0.0];
                        if !still || (p.glass_mode == GlassMode::Combined && p.glass.enabled) {
                            return None;
                        }
                        let inside = all(r, &g.children, app)?;
                        // (a plain group is none)
                        if (p.opacity - 1.0).abs() < 1e-4 && p.blend == Blend::Normal {
                            out.extend(inside);
                        } else {
                            out.push(Flat::Group(inside, p));
                        }
                    }
                }
            }
            Some(out)
        }
        let app = self.drawn_from(doc, app).0;
        if doc.context != IconContext::Picture || self.bare || self.plate_for(doc, app).fill != FillKind::None {
            return None;
        }
        all(self, &doc.nodes, app)
    }

    /// Whether [`render_part`](Renderer::render_part) can draw `doc` in the look `app`.
    pub fn has_parts(&self, doc: &IconDoc, app: Appearance) -> bool {
        self.flat_layers(doc, app).is_some()
    }

    /// A part of the picture of `doc`, however big the whole of it is: only the part is drawn. Without what is behind it
    /// (`backdrop`). None for a document that has to be drawn whole: one with glass, a plate or a 3D object, and every icon.
    pub fn render_part(&mut self, doc: &IconDoc, app: Appearance, part: Part) -> Option<RgbaImage> {
        /// this many pixels at a time, as each layer has a picture of its own until they are laid on each other
        const AT_ONCE: u32 = 16 << 20;
        let layers = self.flat_layers(doc, app)?;
        let (app, by_icon) = self.drawn_from(doc, app);
        let own = self.tint_override;
        if by_icon && app.is_tinted() && own.is_none() {
            self.tint_override = Some(self.icon_colour(doc));
        }
        (self.object, self.fit) = (true, 1.0);
        let [w, h] = part.size;
        let mut out = RgbaImage::new(w, h);
        let high = (AT_ONCE / w.max(1)).clamp(1, h.max(1));
        for y in (0..h).step_by(high as usize) {
            let band = Part { at: [part.at[0], part.at[1] + y as i32], size: [w, high.min(h - y)], ..part };
            let mut drawn = self.draw_flat(&layers, app, band);
            let to = &mut out.as_mut()[(y as usize * w as usize) * 4..][..band.size[1] as usize * w as usize * 4];
            // (one photo and nothing more is what most of them are)
            if let [Drawn::Layer(img, p)] = &mut drawn[..] {
                if p.opacity == 1.0 {
                    to.copy_from_slice(img.as_raw());
                    continue;
                }
            }
            crate::photo::rows(to, w as usize * 4, |y, row| {
                let mut sums = vec![[0.0f32; 4]; w as usize];
                lay(&drawn, y, &mut sums);
                for (p, s) in row.chunks_exact_mut(4).zip(&sums) {
                    let a = s[3].clamp(0.0, 1.0);
                    let un = |v: f32| if a > 0.0 { ((v / a).clamp(0.0, 1.0) * 255.0 + 0.5) as u8 } else { 0 };
                    p.copy_from_slice(&[un(s[0]), un(s[1]), un(s[2]), (a * 255.0 + 0.5) as u8]);
                }
            });
        }
        self.tint_override = own;
        Some(out)
    }

    fn draw_flat(&mut self, layers: &[Flat<'_>], app: Appearance, part: Part) -> Vec<Drawn> {
        layers
            .iter()
            .map(|l| match l {
                Flat::Group(inside, p) => Drawn::Group(self.draw_flat(inside, app, part), *p),
                Flat::Layer(l, p) => Drawn::Layer(self.layer_part(l, p, app, (p.scale, p.offset), part), *p),
            })
            .collect()
    }

    /// The part of the square that `part` is, of one layer alone: scaled and shifted by `place`, in the colours of the look.
    fn layer_part(&mut self, layer: &Layer, p: &Props, app: Appearance, place: (f32, [f32; 2]), part: Part) -> RgbaImage {
        let nf = part.side as f32;
        // (as `draw_node` places it, by whole pixels)
        let m = (nf * place.0).round().max(8.0) as u32;
        let from = [0, 1].map(|k| part.at[k] - (nf / 2.0 + place.1[k] * nf - m as f32 / 2.0).round() as i32);
        // only what is in the drawing's own square is drawn
        let a = from.map(|v| v.clamp(0, m as i32));
        let b = [0, 1].map(|k| (from[k] + part.size[k] as i32).clamp(0, m as i32));
        if b[0] <= a[0] || b[1] <= a[1] {
            return RgbaImage::new(part.size[0], part.size[1]);
        }
        let size = [0, 1].map(|k| (b[k] - a[k]) as u32);
        let mut img = self.drawing(layer, p, true, m, a, size);
        let by = self.palette();
        if (app.is_clear() && by.clear != ClearStyle::Colour) || app.is_tinted() {
            crate::photo::rows(img.as_mut(), size[0] as usize * 4, |_, row| {
                for p in row.chunks_exact_mut(4).filter(|p| p[3] != 0) {
                    let c = treat([p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0], app, &by);
                    (0..3).for_each(|k| p[k] = (c[k] * 255.0 + 0.5) as u8);
                }
            });
        }
        if size == part.size {
            return img;
        }
        let mut out = RgbaImage::new(part.size[0], part.size[1]);
        image::imageops::replace(&mut out, &img, (a[0] - from[0]) as i64, (a[1] - from[1]) as i64);
        out
    }

    /// `render` on the processor.
    pub fn render_cpu(&mut self, doc: &IconDoc, app: Appearance, n: u32) -> RgbaImage {
        let _cores = Cores::all(self.all_cores);
        let nn = n as usize;
        let fit = fit_of(doc.context);
        self.fit = fit;
        let bg = self.plate_for(doc, app);
        let mask = (bg.shape != Shape::None).then(|| self.mask(bg.shape, n));
        let mask = mask.as_deref().map(|m| &m[..]);
        let mut accum = match &self.backdrop {
            Some(_) if self.bare => Buf::new(nn),
            Some(bd) => {
                let img = if bd.width() == n { (**bd).clone() } else { image::imageops::resize(&**bd, n, n, image::imageops::FilterType::Triangle) };
                Buf { ground: true, ..Buf::from_image(&img) }
            }
            None => Buf::new(nn),
        };

        // the plate
        let (ptop, pbottom) = match bg.fill {
            FillKind::Solid => (bg.top, bg.top),
            FillKind::System if app.is_dark() => (DARK_BASE_TOP, DARK_BASE_BOTTOM),
            FillKind::System => ([1.0, 1.0, 1.0], [0.90, 0.91, 0.94]),
            FillKind::Auto => (bg.top.map(|v| v + (1.0 - v) * 0.22), bg.top.map(|v| v * 0.92)),
            _ => (bg.top, bg.bottom),
        };
        // the plate on nothing is the same picture for every icon of a look (but for the plates set by hand): it is kept
        let plate_key = (self.backdrop.is_none() && !self.bare).then(|| PlateKey { n, shape: bg.shape, corner: self.tune.corner, filled: bg.fill != FillKind::None, top: ptop, bottom: pbottom, glass: bg.glass, flat: self.flat, tune: self.tune });
        if let Some(kept) = plate_key.as_ref().and_then(|k| self.plates.iter().find(|(have, _)| have == k)) {
            let accum = (*kept.1).clone();
            return self.draw_nodes(doc, app, accum, mask);
        }
        let mut plate = Buf::new(nn);
        if bg.fill != FillKind::None && !self.bare {
            let top = n as f32 * (1.0 - fit) / 2.0;
            for y in 0..nn {
                let t = ((y as f32 + 0.5 - top) / (n as f32 * fit)).clamp(0.0, 1.0);
                let c = [mix(ptop[0], pbottom[0], t), mix(ptop[1], pbottom[1], t), mix(ptop[2], pbottom[2], t)];
                for x in 0..nn {
                    let a = mask.map_or(1.0, |m| m[y * nn + x]);
                    let i = y * nn + x;
                    plate.c[0][i] = c[0] * a;
                    plate.c[1][i] = c[1] * a;
                    plate.c[2][i] = c[2] * a;
                    plate.c[3][i] = a;
                }
            }
        }
        // the plate is glass like any layer, but nothing clips its shadow
        let plate_glass = if self.flat { primitive_glass(bg.glass) } else { self.tune.apply(bg.glass) };
        if !self.bare {
            composite(&mut accum, plate, &Props { glass: plate_glass, ..Props::default() }, None, &self.tune.for_plate());
        }
        if let Some(key) = plate_key {
            if self.plates.len() >= 40 {
                self.plates.clear();
            }
            self.plates.push((key, Arc::new(accum.clone())));
        }
        self.draw_nodes(doc, app, accum, mask)
    }

    fn draw_nodes(&mut self, doc: &IconDoc, app: Appearance, mut accum: Buf, mask: Option<&[f32]>) -> RgbaImage {
        let fit = fit_of(doc.context);

        for node in &doc.nodes {
            self.draw_node(node, app, &mut accum, Place { scale: fit, off: [0.0, 0.0] }, mask);
        }
        accum.to_image()
    }

    fn draw_node(&mut self, node: &Node, app: Appearance, accum: &mut Buf, place: Place, mask: Option<&[f32]>) {
        let mut p = self.palette().props(node, app);
        if !p.visible {
            return;
        }
        if let Kind::Layer(_) = node.kind {
            p.glass = self.dressed(p.glass, app);
        }
        p.glass = if self.flat { primitive_glass(p.glass) } else { self.tune.apply(p.glass) };
        let n = accum.n;
        let nf = n as f32;
        match &node.kind {
            Kind::Layer(layer) if crate::solid::Solid::is(&layer.svg) => self.draw_solid(layer, &p, app, accum, place, mask),
            Kind::Layer(layer) => {
                // the drawing is made at the size it is shown, and put in place by whole pixels, so that scaling it up
                // does not blur it
                let k = p.scale * place.scale;
                let m = (nf * k).round().clamp(8.0, 2.0 * nf.max(512.0)) as u32;
                let img = self.raster(layer, &p, app, m);
                let off = [p.offset[0] * nf * place.scale + place.off[0], p.offset[1] * nf * place.scale + place.off[1]];
                let moved = place_at(&img, n, [(nf / 2.0 + off[0] - m as f32 / 2.0).round() as i32, (nf / 2.0 + off[1] - m as f32 / 2.0).round() as i32]);
                composite(accum, moved, &p, mask, &self.tune);
            }
            Kind::Group(g) => {
                let plain = (p.opacity - 1.0).abs() < 1e-4 && p.blend == Blend::Normal && (p.scale - 1.0).abs() < 1e-4 && p.offset == [0.0, 0.0];
                let combined = p.glass_mode == GlassMode::Combined && p.glass.enabled;
                if plain && !combined {
                    for c in &g.children {
                        self.draw_node(c, app, accum, place, mask);
                    }
                    return;
                }
                // the group is drawn on its own and then put on as one piece
                let mut inner = Buf::new(n);
                for c in &g.children {
                    self.draw_node(c, app, &mut inner, Place { scale: 1.0, off: [0.0, 0.0] }, None);
                }
                let moved = transform(&inner, p.scale * place.scale, [p.offset[0] * nf * place.scale + place.off[0], p.offset[1] * nf * place.scale + place.off[1]]);
                let own = if combined { p } else { Props { glass: Glass { enabled: false, ..p.glass }, ..p } };
                composite(accum, moved, &own, mask, &self.tune);
            }
        }
    }

    /// The 3D object a layer is, in the colours of the look, and where it is in a picture `n` wide.
    fn solid_of(&self, layer: &Layer, p: &Props, app: Appearance, n: usize, place: Place) -> Option<(crate::solid::Solid, crate::solid::View)> {
        use crate::solid;
        let mut s = solid::Solid::from_svg(&layer.svg)?;
        // (what the object holds is recoloured as the object is)
        let recolour = |s: &mut solid::Solid, t: Option<[f32; 3]>| {
            if let Some(t) = t {
                // (the parts keep how much lighter or darker than the object they are)
                let lum = |c: [f32; 3]| (c[0] + c[1] + c[2]) / 3.0;
                let base = lum(s.colour).max(0.05);
                for part in &mut s.parts {
                    let k = lum(part.colour) / base;
                    part.colour = if k >= 1.0 { let w = ((k - 1.0) / k).min(1.0); t.map(|v| v + (1.0 - v) * w) } else { t.map(|v| v * k) };
                }
                s.colour = t;
            } else {
                let grey = |c: [f32; 3]| [(c[0] + c[1] + c[2]) / 3.0; 3];
                s.colour = grey(s.colour);
                for part in &mut s.parts {
                    part.colour = grey(part.colour);
                }
            }
        };
        if app.is_tinted() || app.is_clear() {
            let t = app.is_tinted().then(|| self.palette().tint);
            recolour(&mut s, t);
            for inner in &mut s.inside {
                recolour(inner, t);
            }
        }
        let nf = n as f32;
        let k = p.scale * place.scale;
        let centre = [nf / 2.0 + p.offset[0] * nf * place.scale + place.off[0], nf / 2.0 + p.offset[1] * nf * place.scale + place.off[1]];
        let samples = if self.draft { self.draft_samples.min(Renderer::full_samples(n)) } else if self.quick { 1 } else { Renderer::full_samples(n) };
        // (with the layer's glass on, the shadow is the glass's)
        let shadow = !p.glass.enabled && self.solid_shadow(p) > 0.0;
        Some((s, solid::View { centre, unit: nf * k * 0.43, samples, plate: if self.fit == 1.0 { [0.0, nf] } else { [nf * PLATE_MARGIN, nf * (1.0 - PLATE_MARGIN)] }, card: !self.cpu && !cfg!(test), shadow }))
    }

    /// How dark the shadow a 3D object casts itself is (the glass tuning's shadow is for flat layers: an object's own only
    /// follows it a little).
    fn solid_shadow(&self, p: &Props) -> f32 {
        if self.flat { 0.0 } else { (0.25 + 0.25 * self.tune.shadow.clamp(0.0, 1.0)) * p.opacity }
    }

    /// A layer that is a 3D object (`crate::solid`): traced with what is drawn so far as the ground under it, then put on
    /// with its soft shadow.
    fn draw_solid(&mut self, layer: &Layer, p: &Props, app: Appearance, accum: &mut Buf, place: Place, mask: Option<&[f32]>) {
        use crate::solid;
        let n = accum.n;
        let Some((s, view)) = self.solid_of(layer, p, app, n, place) else { return };
        let ground = solid::Image { n, pixels: (0..n * n).map(|i| [accum.c[0][i], accum.c[1][i], accum.c[2][i], accum.c[3][i]]).collect() };
        let ground_key = hash_of(&[&|h| ground.pixels.iter().for_each(|p| p.map(f32::to_bits).hash(h))]);
        // (the same object on the same ground is the same picture: the editor draws the icon again for every change)
        let key = hash_of(&[
            &|h| layer.svg.hash(h),
            &|h| (s.colour.map(f32::to_bits), view.centre.map(f32::to_bits), view.unit.to_bits(), view.samples, view.shadow).hash(h),
            &|h| ground_key.hash(h),
        ]);
        let engine = self.engine.clone();
        let kept = engine.kept();
        let shot = kept.shots.get(&key).unwrap_or_else(|| {
            // (the ground is kept too: while an object is turned it stays the same, and its blurred copy is slow to make)
            let ground = kept.grounds.get_or(ground_key, || Arc::new(solid::Ground::new(&ground)));
            let begun = self.stop.as_ref().map(Stop::count);
            let given_up = || self.stop.as_ref().map(Stop::count) != begun;
            let shot = Arc::new(solid::render(&engine, &s, &ground, &view, &given_up));
            // (one given up half done is not kept)
            if shot.cut { shot } else { kept.shots.put(key, shot) }
        });
        let out = &shot.image;
        let Some(bb) = bounds(&out.pixels.iter().map(|p| p[3]).collect::<Vec<f32>>(), n) else { return };
        // with the layer's glass on, the object is put on as any flat layer is: its shadow, rim and the rest are the
        // glass's, the same as on the other layers of the icon
        if p.glass.enabled {
            let mut buf = Buf::new(n);
            for (i, q) in out.pixels.iter().enumerate() {
                for c in 0..4 {
                    buf.c[c][i] = q[c];
                }
            }
            composite(accum, buf, p, mask, &self.tune);
            return;
        }
        // the shadow it casts on what is under it (traced: soft away from the object, dark where it touches)
        let strength = if view.shadow { self.solid_shadow(p) } else { 0.0 };
        for (i, sh) in shot.shadow.iter().enumerate() {
            if sh[0] >= 0.999 && sh[1] >= 0.999 && sh[2] >= 0.999 {
                continue;
            }
            let m = strength * mask.map_or(1.0, |m| m[i]);
            for c in 0..3 {
                accum.c[c][i] *= (1.0 - (1.0 - sh[c]) * m).clamp(0.0, 1.0);
            }
        }
        for y in bb.y0..bb.y1 {
            for x in bb.x0..bb.x1 {
                let i = y * n + x;
                let m = p.opacity * mask.map_or(1.0, |m| m[i]);
                let q = out.pixels[i];
                let a = q[3] * m;
                if a <= 0.0 {
                    continue;
                }
                for c in 0..4 {
                    accum.c[c][i] = q[c] * m + accum.c[c][i] * (1.0 - a);
                }
            }
        }
    }

    /// The scale and shift (as fractions of the icon) that put layer `id` where it is drawn, and whether it is shown.
    pub fn placement(doc: &IconDoc, app: Appearance, id: u32) -> Option<(f32, [f32; 2], bool)> {
        let app = doc.source(app).0;
        fn path<'a>(nodes: &'a [Node], id: u32, out: &mut Vec<&'a Node>) -> bool {
            for n in nodes {
                out.push(n);
                if n.id == id || path(n.children(), id, out) {
                    return true;
                }
                out.pop();
            }
            false
        }
        let mut chain = Vec::new();
        if !path(&doc.nodes, id, &mut chain) {
            return None;
        }
        let fit = fit_of(doc.context);
        // from the layer up: the layer's own placement first, then each group's
        let (mut s, mut o, mut shown) = (1.0f32, [0.0f32, 0.0f32], true);
        for (k, n) in chain.iter().rev().enumerate() {
            // (where a layer is does not hang on what the clear and tinted looks are made of)
            let p = Palette::default().props(n, app);
            shown &= p.visible;
            if k == 0 {
                s = p.scale;
                o = p.offset;
            } else {
                // a plain group is not drawn on its own, so it moves nothing
                o = [o[0] * p.scale + p.offset[0], o[1] * p.scale + p.offset[1]];
                s *= p.scale;
            }
        }
        Some((s * fit, [o[0] * fit, o[1] * fit], shown))
    }

    /// The topmost visible layer under the point (x, y) of a picture of `n` pixels.
    pub fn hit(&mut self, doc: &IconDoc, app: Appearance, n: u32, x: f32, y: f32) -> Option<u32> {
        let app = doc.source(app).0;
        let layers: Vec<Node> = doc.layers().into_iter().cloned().collect();
        for node in layers.iter().rev() {
            let Kind::Layer(layer) = &node.kind else { continue };
            let Some((s, o, shown)) = Self::placement(doc, app, node.id) else { continue };
            if !shown {
                continue;
            }
            let props = self.palette().props(node, app);
            let img = self.raster(layer, &props, app, n);
            let c = n as f32 / 2.0;
            let sx = (x - c - o[0] * n as f32) / s + c;
            let sy = (y - c - o[1] * n as f32) / s + c;
            if sx < 0.0 || sy < 0.0 || sx >= n as f32 || sy >= n as f32 {
                continue;
            }
            if img.get_pixel(sx as u32, sy as u32)[3] > 40 {
                return Some(node.id);
            }
        }
        None
    }

    /// `silhouette` of only a part of the square, of a document that has parts.
    pub fn silhouette_part(&mut self, doc: &IconDoc, app: Appearance, id: u32, part: Part) -> Option<RgbaImage> {
        fn gather<'a>(node: &'a Node, out: &mut Vec<(u32, &'a Node, &'a Layer)>) {
            match &node.kind {
                Kind::Layer(l) => out.push((node.id, node, l)),
                Kind::Group(g) => g.children.iter().for_each(|c| gather(c, out)),
            }
        }
        let from = doc.source(app).0;
        let mut layers = Vec::new();
        gather(doc.find(id)?, &mut layers);
        let mut out = RgbaImage::from_pixel(part.size[0], part.size[1], Rgba([255, 255, 255, 0]));
        for (id, node, layer) in layers {
            let (s, o, _) = Self::placement(doc, app, id)?;
            let props = self.palette().props(node, from);
            // (its shape only: no look's colours)
            let img = self.layer_part(layer, &props, Appearance::Default, (s, o), part);
            out.pixels_mut().zip(img.pixels()).for_each(|(o, p)| o[3] = o[3].max(p[3]));
        }
        Some(out)
    }

    /// The shape of node `id` (a layer, or all the layers of a group) as the silhouette drawn on the icon, for outlining it.
    pub fn silhouette(&mut self, doc: &IconDoc, app: Appearance, id: u32, n: u32) -> Option<RgbaImage> {
        let app = doc.source(app).0;
        fn gather<'a>(node: &'a Node, out: &mut Vec<&'a Node>) {
            match &node.kind {
                Kind::Layer(_) => out.push(node),
                Kind::Group(g) => g.children.iter().for_each(|c| gather(c, out)),
            }
        }
        let mut layers = Vec::new();
        gather(doc.find(id)?, &mut layers);
        let layers: Vec<Node> = layers.into_iter().cloned().collect();
        let mut all = Buf::new(n as usize);
        for node in &layers {
            let Kind::Layer(layer) = &node.kind else { continue };
            let (s, o, _) = Self::placement(doc, app, node.id)?;
            let props = self.palette().props(node, app);
            let img = self.raster(layer, &props, app, n);
            let moved = transform(&Buf::from_image(&img), s, [o[0] * n as f32, o[1] * n as f32]);
            for i in 0..all.c[3].len() {
                all.c[3][i] = all.c[3][i].max(moved.c[3][i]);
            }
        }
        let mut out = RgbaImage::new(n, n);
        for (i, p) in out.pixels_mut().enumerate() {
            *p = Rgba([255, 255, 255, (all.c[3][i].clamp(0.0, 1.0) * 255.0) as u8]);
        }
        Some(out)
    }
}

/// A gradient as something to hash.
#[allow(clippy::type_complexity)]
fn gradient_bits(g: &Option<Gradient>) -> Option<([u32; 3], [u32; 3], u32, bool, Vec<([u32; 2], u32, [u32; 3])>)> {
    g.map(|g| (g.a.map(f32::to_bits), g.b.map(f32::to_bits), g.angle.to_bits(), g.radial, g.blobs.used().iter().map(|b| (b.at.map(f32::to_bits), b.size.to_bits(), b.colour.map(f32::to_bits))).collect::<Vec<_>>()))
}

/// The shape of `img` (its alpha) painted with the gradient: along its angle across the box of the shape, from the middle
/// of that box out, or with spots of colour (blobs) over the first colour.
fn paint_gradient(img: &mut RgbaImage, g: &Gradient) {
    let (w, h) = (img.width() as f32, img.height() as f32);
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0.0f32, 0.0f32);
    for (x, y, p) in img.enumerate_pixels() {
        if p[3] > 8 {
            x0 = x0.min(x as f32);
            y0 = y0.min(y as f32);
            x1 = x1.max(x as f32 + 1.0);
            y1 = y1.max(y as f32 + 1.0);
        }
    }
    if x1 <= x0 || y1 <= y0 {
        return;
    }
    let (bw, bh, cx, cy) = (x1 - x0, y1 - y0, (x0 + x1) / 2.0, (y0 + y1) / 2.0);
    let rad = g.angle.to_radians();
    let (dx, dy) = (rad.sin(), rad.cos());
    let span = (bw * dx.abs() + bh * dy.abs()).max(1.0);
    for (x, y, p) in img.enumerate_pixels_mut() {
        if p[3] == 0 {
            continue;
        }
        let (px, py) = (x as f32 + 0.5 - cx, y as f32 + 0.5 - cy);
        if g.blobs.count > 0 {
            // blobs live in the box of the shape (stretched with it, as an SVG radial gradient is)
            let c = g.blobs.colour_at(g.a, (px + bw / 2.0) / bw, (py + bh / 2.0) / bh);
            for k in 0..3 {
                p[k] = (c[k].clamp(0.0, 1.0) * 255.0).round() as u8;
            }
            continue;
        }
        let t = if g.radial { (px.hypot(py) / (bw.max(bh) / 2.0)).clamp(0.0, 1.0) } else { ((px * dx + py * dy) / span + 0.5).clamp(0.0, 1.0) };
        for k in 0..3 {
            p[k] = ((g.a[k] + (g.b[k] - g.a[k]) * t).clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
}

/// The empty border round the plate, a fraction of the icon: the same for every icon, so that all the plates are one size
/// (what a document holds as its margin is not used).
pub const PLATE_MARGIN: f32 = 0.04;

/// How much of the side of a picture the plate takes.
pub fn plate_fit() -> f32 {
    1.0 - 2.0 * PLATE_MARGIN
}

/// How much of the side a document of this kind takes: all of it when it is a picture and no icon, which needs no border.
pub fn fit_of(context: IconContext) -> f32 {
    if context == IconContext::Picture { 1.0 } else { plate_fit() }
}

/// The plate of every icon in the dark look.
pub const DARK_BASE_TOP: [f32; 3] = [0.12, 0.12, 0.14];
/// ... at its bottom.
pub const DARK_BASE_BOTTOM: [f32; 3] = [0.02, 0.02, 0.03];

// ----------------------------------------------------------------------------------------------- putting a layer on

/// Put `layer` (already placed) on `accum`, with the layer's opacity, blend mode and Liquid Glass.
fn composite(accum: &mut Buf, layer: Buf, p: &Props, mask: Option<&[f32]>, tune: &GlassTune) {
    let since = std::time::Instant::now();
    // the same sums, in wider registers where the processor has them (the build is for any x86-64)
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        #[target_feature(enable = "avx2")]
        unsafe fn wide(accum: &mut Buf, layer: Buf, p: &Props, mask: Option<&[f32]>, tune: &GlassTune) {
            composite_any(accum, layer, p, mask, tune)
        }
        // (safe: the processor was just asked for what `wide` is built for)
        unsafe { wide(accum, layer, p, mask, tune) };
        return prof(3, since);
    }
    composite_any(accum, layer, p, mask, tune);
    prof(3, since);
}

#[inline(always)]
fn composite_any(accum: &mut Buf, mut layer: Buf, p: &Props, mask: Option<&[f32]>, tune: &GlassTune) {
    let n = accum.n;
    // everything below is worked out only where the layer is, or as far from it as its blurs reach: a layer is seldom the
    // size of the icon, and all the rest of the picture stays as it is (an empty layer changes nothing at all)
    let Some(bb) = bounds(&layer.c[3], n) else { return };
    if let Some(m) = mask {
        for y in bb.y0..bb.y1 {
            for i in y * n + bb.x0..y * n + bb.x1 {
                for k in 0..4 {
                    layer.c[k][i] *= m[i];
                }
            }
        }
    }
    let room = &mut Vec::new();
    let g = p.glass;
    let nf = n as f32;
    let alpha = layer.c[3].clone();
    let glass = g.enabled;

    // the shape of the glass as the shell's glass shader sees it (src/glass.wgsl): how deep inside the silhouette a pixel is
    // (in pixels, drawn for a 128 pixel icon: everything scales with the picture) and which way the edge faces
    let unit = nf / 128.0;
    let sharp = tune.sharp.clamp(0.25, 2.5);
    let sharp01 = ((sharp - 0.25) / 2.25).clamp(0.0, 1.0);
    // the glass is a surface made the way the bevel is: the shape blurred into a smooth hill. Its slope says which way the
    // edge faces (the normal, round in every corner) and how much the glass bends there: steep at the edge, flat inside.
    // Nothing is drawn from the exact distance to the edge: that is measured to the pixels inside, so it follows their
    // steps (no smoothing on a curved edge), and its lines of equal distance turn into sharp boxes inside a corner
    let bezel = (0.09 * nf * tune.lens_width.clamp(0.2, 3.0)).max(2.0);
    // (these are written wherever they are read: within a pixel of what the blurred shape reaches)
    let (mut nrm_x, mut nrm_y, mut slope) = (Plane::default(), Plane::default(), Plane::default());
    // how much of the lens fits in the shape: none in a stroke thinner than the lens, where the two edges would bend the
    // picture towards each other and leave blotches along its middle
    let mut thick = Plane::default();
    if glass && (g.specular > 0.0 || g.refraction > 0.0 || g.inner_shadow > 0.0) {
        let mut hill = alpha.clone();
        let reach = blur_grow(&mut hill, n, bezel * 0.45, bb, room).grow(1, n);
        (nrm_x, nrm_y, slope, thick) = (Plane::any(n * n), Plane::any(n * n), Plane::any(n * n), Plane::any(n * n));
        let at = |x: usize, y: usize| hill[y.min(n - 1) * n + x.min(n - 1)];
        let mut peak = 1e-6f32;
        for y in reach.y0..reach.y1 {
            for x in reach.x0..reach.x1 {
                // (the hill rises inwards: the outward normal is minus its gradient)
                let (gx, gy) = (at(x + 1, y) - at(x.saturating_sub(1), y), at(x, y + 1) - at(x, y.saturating_sub(1)));
                // (the plain root, as the card takes it: `hypot` is a slow call that guards against sizes no slope has)
                let l = (gx * gx + gy * gy).sqrt();
                (nrm_x[y * n + x], nrm_y[y * n + x]) = if l > 1e-7 { (-gx / l, -gy / l) } else { (0.0, -1.0) };
                slope[y * n + x] = l;
                peak = peak.max(l);
                // a step inwards from here is still deep in the shape, unless it has come out of the other side
                let (ix, iy) = (x as f32 - nrm_x[y * n + x] * bezel * 0.8, y as f32 - nrm_y[y * n + x] * bezel * 0.8);
                let (x0, y0) = (ix.clamp(0.0, (n - 1) as f32), iy.clamp(0.0, (n - 1) as f32));
                let (fx, fy) = (x0.fract(), y0.fract());
                let (x0, y0) = (x0 as usize, y0 as usize);
                let deep = mix(mix(at(x0, y0), at(x0 + 1, y0), fx), mix(at(x0, y0 + 1), at(x0 + 1, y0 + 1), fx), fy);
                thick[y * n + x] = smooth((deep - 0.55) / 0.3);
            }
        }
        for y in reach.y0..reach.y1 {
            for v in &mut slope[y * n + reach.x0..y * n + reach.x1] {
                *v /= peak;
            }
        }
    }
    // the rounded edge of a bevel: as wide as it is asked to be
    let (mut bev_x, mut bev_y, mut bev_peak) = (Plane::default(), Plane::default(), 1e-4f32);
    if glass && g.bevel > 0.0 {
        let mut height = alpha.clone();
        let reach = blur_grow(&mut height, n, nf * (0.008 + 0.06 * g.bevel_width.clamp(0.0, 1.0)) / sharp, bb, room).grow(1, n);
        (bev_x, bev_y) = (Plane::any(n * n), Plane::any(n * n));
        let at = |x: usize, y: usize| height[y.min(n - 1) * n + x.min(n - 1)];
        for y in reach.y0..reach.y1 {
            for x in reach.x0..reach.x1 {
                let gx = (at(x + 1, y) - at(x.saturating_sub(1), y)) * 0.5;
                let gy = (at(x, y + 1) - at(x, y.saturating_sub(1))) * 0.5;
                bev_peak = bev_peak.max((gx * gx + gy * gy).sqrt());
                (bev_x[y * n + x], bev_y[y * n + x]) = (gx, gy);
            }
        }
    }
    // how far the glass bends what is behind it at a pixel: as steep as the hill is there
    let bend_at = |i: usize| -> f32 {
        if slope.is_empty() {
            return 0.0;
        }
        let k = slope[i];
        k * k * thick[i]
    };

    // the layer's own colour glowing round it
    if glass && g.glow > 0.0 {
        let mut s = alpha.clone();
        let reach = blur_grow(&mut s, n, nf * 0.05, bb, room);
        let mut colour = [layer.c[0].clone(), layer.c[1].clone(), layer.c[2].clone()];
        for k in 0..3 {
            blur_grow(&mut colour[k], n, nf * 0.05, bb, room);
        }
        for i in (reach.y0..reach.y1).flat_map(|y| y * n + reach.x0..y * n + reach.x1) {
            let sv = s[i];
            let mut a = (sv * g.glow * 0.9).clamp(0.0, 1.0);
            if let Some(m) = mask {
                a *= m[i];
            }
            if a <= 0.0 {
                continue;
            }
            let sa = sv.max(1e-4);
            put(accum, i, [(colour[0][i] / sa).clamp(0.0, 1.0), (colour[1][i] / sa).clamp(0.0, 1.0), (colour[2][i] / sa).clamp(0.0, 1.0)], a, Blend::Normal);
        }
    }

    // a shadow under the layer
    if glass && g.shadow != ShadowKind::None && g.shadow_amount > 0.0 {
        let mut s = alpha.clone();
        let reach = blur_grow(&mut s, n, nf * 0.03 * tune.shadow_soft, bb, room);
        let (tint, mut colour) = (g.shadow == ShadowKind::Chromatic, [Plane::default(), Plane::default(), Plane::default()]);
        if tint {
            for k in 0..3 {
                colour[k] = layer.c[k].clone();
                blur_grow(&mut colour[k], n, nf * 0.03 * tune.shadow_soft, bb, room);
            }
        }
        let dy = (nf * 0.025 * tune.shadow_dist).round() as usize;
        for y in reach.y0 + dy..(reach.y1 + dy).min(n) {
            for x in reach.x0..reach.x1 {
                let i = y * n + x;
                let sv = s[(y - dy) * n + x];
                // the far tail of the blur is cut off, or the box it reaches shows as a faint square round the shape
                let mut a = ((sv - 0.01) * 1.0101).max(0.0) * g.shadow_amount * 0.5;
                // a shadow that reaches the edge of the picture is cut there; it fades out before it, or the picture shows as a pale square
                a *= smooth(x.min(n - 1 - x).min(y.min(n - 1 - y)) as f32 / (nf * 0.035));
                if let Some(m) = mask {
                    a *= m[i];
                }
                if a <= 0.0 {
                    continue;
                }
                let c = if tint {
                    let sa = sv.max(1e-4);
                    let base = [colour[0][(y - dy) * n + x] / sa, colour[1][(y - dy) * n + x] / sa, colour[2][(y - dy) * n + x] / sa];
                    let l = 0.3 * base[0] + 0.59 * base[1] + 0.11 * base[2];
                    [(mix(l, base[0], 1.4) * 0.7).clamp(0.0, 1.0), (mix(l, base[1], 1.4) * 0.7).clamp(0.0, 1.0), (mix(l, base[2], 1.4) * 0.7).clamp(0.0, 1.0)]
                } else {
                    [0.03, 0.06, 0.14]
                };
                put(accum, i, c, a, Blend::Normal);
            }
        }
    }

    // what is behind the glass: frosted and bent
    // (there may be nothing behind yet: the first layer of a picture without a plate, the plate itself)
    let behind_empty = glass && (g.blur > 0.0 || g.refraction > 0.0) && bounds(&accum.c[3], n).is_none() && accum.c[..3].iter().all(|c| c.iter().all(|&v| v == 0.0));
    if glass && g.blur > 0.0 && !behind_empty {
        let mut frosted = accum.clone();
        for k in 0..4 {
            blur_need(&mut frosted.c[k], n, nf * 0.045 * g.blur, bb, room);
        }
        if accum.ground {
            // (the blur takes in nothing from beyond the edge, and is no thinner for it)
            for i in (bb.y0..bb.y1).flat_map(|y| y * n + bb.x0..y * n + bb.x1) {
                let a = frosted.c[3][i];
                if a > 1e-4 {
                    frosted.c.iter_mut().for_each(|c| c[i] /= a);
                }
            }
        }
        for i in (bb.y0..bb.y1).flat_map(|y| y * n + bb.x0..y * n + bb.x1) {
            let w = alpha[i].clamp(0.0, 1.0);
            if w > 0.0 {
                for k in 0..4 {
                    accum.c[k][i] = mix(accum.c[k][i], frosted.c[k][i], w);
                }
            }
        }
    }
    if glass && g.refraction > 0.0 && !slope.is_empty() && !behind_empty {
        let bend = nf * 0.11 * g.refraction;
        let behind = accum.clone();
        for y in bb.y0..bb.y1 {
            for x in bb.x0..bb.x1 {
                let i = y * n + x;
                let w = alpha[i].clamp(0.0, 1.0);
                if w <= 0.0 {
                    continue;
                }
                let k2 = bend_at(i);
                if k2 <= 0.0 {
                    continue;
                }
                // the edge bends the scene inwards; the colours by a little different amounts, so that the lens splits the light
                let (nx, ny) = (-nrm_x[i], -nrm_y[i]);
                // (each colour is read only from its own plane)
                let at = |k: usize, f: f32| behind.sample_plane(k, x as f32 + nx * bend * k2 * f, y as f32 + ny * bend * k2 * f);
                // (a fringe asked for splits what is behind much more)
                let split = 0.1 * tune.dispersion * (1.0 + 6.0 * g.fringe);
                let v = [at(0, 1.0 + split), at(1, 1.0), at(2, 1.0 - split), at(3, 1.0)];
                for k in 0..4 {
                    accum.c[k][i] = mix(accum.c[k][i], v[k], w);
                }
            }
        }
    }

    // the glass bends its own picture at the edges too, so the bending shows even when nothing is let through
    if glass && g.refraction > 0.0 && !slope.is_empty() {
        let bend = nf * 0.05 * g.refraction * tune.inner_bend;
        let own = layer.clone();
        for y in bb.y0..bb.y1 {
            for x in bb.x0..bb.x1 {
                let i = y * n + x;
                let la = own.c[3][i];
                if la <= 0.0 {
                    continue;
                }
                let k2 = bend_at(i);
                if k2 <= 0.0 {
                    continue;
                }
                let v = own.sample(x as f32 - nrm_x[i] * bend * k2, y as f32 - nrm_y[i] * bend * k2);
                // only the colour is bent, and only in from what is inside the shape: the silhouette and its soft edge stay as they were
                let w = smooth(((v[3] / la.max(1e-4)) - 0.3) / 0.6);
                if v[3] > 1e-4 && w > 0.0 {
                    for k in 0..3 {
                        let bent = v[k] / v[3] * la;
                        layer.c[k][i] = mix(own.c[k][i], bent, w);
                    }
                }
            }
        }
    }


    // the layer itself
    // (the translucency is a gradient down the layer, as in Apple's icons: opaque at the top, see-through at the bottom)
    // (or, when asked for, the same all over)
    let even = glass && g.even;
    let fade = if even { g.translucency } else if glass { TRANSLUCENT_FADE * g.translucency } else { 0.0 };
    let (top, span) = (bb.y0 as f32, ((bb.y1 - bb.y0) as f32).max(1.0));
    for y in bb.y0..bb.y1 {
        let row = if even { 1.0 } else { ((y as f32 + 0.5 - top) / span).clamp(0.0, 1.0) };
        let see_through = (1.0 - fade * row).clamp(0.0, 1.0);
        for i in y * n + bb.x0..y * n + bb.x1 {
            let la = layer.c[3][i];
            if la <= 0.0 {
                continue;
            }
            let cs = [layer.c[0][i] / la, layer.c[1][i] / la, layer.c[2][i] / la];
            put(accum, i, cs, (la * p.opacity * see_through).clamp(0.0, 1.0), p.blend);
        }
    }

    // the bevel: the edge turned to the light is lighter, the one turned away darker; and a shade inside along the edge
    if glass && (g.bevel > 0.0 || g.inner_shadow > 0.0) {
        let (lx, ly) = tune.light_dir();
        // (the shade along the edge from the blurred shape too, so that it is round in the corners)
        let mut inner = Plane::default();
        if g.inner_shadow > 0.0 {
            inner = alpha.clone();
            blur_grow(&mut inner, n, 0.04 * nf * tune.lens_width.clamp(0.2, 3.0), bb, room);
        }
        for i in (bb.y0..bb.y1).flat_map(|y| y * n + bb.x0..y * n + bb.x1) {
            let a = alpha[i];
            if a <= 0.0 {
                continue;
            }
            let da = accum.c[3][i];
            if g.bevel > 0.0 && !bev_x.is_empty() {
                let (nx, ny) = (bev_x[i] / bev_peak, bev_y[i] / bev_peak);
                let edge = (nx * nx + ny * ny).sqrt().clamp(0.0, 1.0);
                let facing = -(nx * lx + ny * ly);
                let v = facing.clamp(-1.0, 1.0) * edge.powf(0.7) * g.bevel * smooth(a) * p.opacity;
                for k in 0..3 {
                    let c = accum.c[k][i];
                    accum.c[k][i] = if v > 0.0 { mix(c, da, (v * 0.6).min(0.8)) } else { (c * (1.0 + v * 0.7)).max(0.0) };
                }
            }
            if g.inner_shadow > 0.0 && !inner.is_empty() {
                let edge = (2.0 * (1.0 - inner[i])).clamp(0.0, 1.0).powf(1.5);
                let v = (edge * g.inner_shadow * smooth(a) * p.opacity * 0.55).clamp(0.0, 0.8);
                for k in 0..3 {
                    accum.c[k][i] *= 1.0 - v;
                }
            }
        }
    }

    // light on the edges, as the shell's glass puts it (src/glass.wgsl): a thin line and a soft inner glow, both brightest
    // where the edge faces the light, with a weaker answer on the far side, and a darker inner edge on the unlit sides
    if glass && g.specular > 0.0 && !slope.is_empty() {
        let (lx, ly) = tune.light_dir();
        let rim = g.specular * tune.rim * 1.3 * p.opacity;
        // how near the edge a pixel is, for the soft light: from the blurred shape and not from the distance to the edge, whose
        // lines of equal distance turn into sharp boxes inside a corner
        let mut near = alpha.clone();
        blur_grow(&mut near, n, 10.0 * unit.max(0.25), bb, room);
        // the fine line on the edge from the shape blurred a little, so that it is smooth along a curve (antialiased)
        let mut line = alpha.clone();
        let line_reach = blur_grow(&mut line, n, ((1.6 + (0.55 - 1.6) * sharp01) * unit * tune.edge_width).max(0.6), bb, room);
        for i in (bb.y0..bb.y1).flat_map(|y| y * n + bb.x0..y * n + bb.x1) {
            let a = alpha[i];
            if a <= 0.0 {
                continue;
            }
            // (no pixel is skipped for being deep inside: the sheen lies over the whole glass, and a cut by the distance to
            // the edge showed as a square in the middle of the plate)
            // (in a stroke thinner than the lens the lens's slope is that of both edges at once, and light by it is patches:
            // there the edge faces as the fine line does)
            let nd = nrm_x[i] * lx + nrm_y[i] * ly;
            let nd = if thick[i] < 1.0 && line[i] < 1.0 {
                let (x, y) = (i % n, i / n);
                let at = |x: usize, y: usize| line[y.min(n - 1) * n + x.min(n - 1)];
                let (gx, gy) = (at(x + 1, y) - at(x.saturating_sub(1), y), at(x, y + 1) - at(x, y.saturating_sub(1)));
                let l = (gx * gx + gy * gy).sqrt();
                mix(if l > 1e-4 { -(gx * lx + gy * ly) / l } else { 0.0 }, nd, thick[i])
            } else {
                nd
            };
            let edge = ((2.0 * (1.0 - line[i]) - 0.5) * tune.edge_sharp + 0.5).clamp(0.0, 1.0);
            // (and no soft light there)
            let glow = (2.0 * (1.0 - near[i])).clamp(0.0, 1.0) * (1.0 - 0.7 * sharp01) * thick[i];
            let spec = nd.max(0.0).powf(1.6) + (-nd).max(0.0).powf(2.4) * 0.65;
            let da = accum.c[3][i];
            // (the rim fades where the glass is already bright, so that it never blows out to white)
            let lum = if da > 1e-4 { (0.299 * accum.c[0][i] + 0.587 * accum.c[1][i] + 0.114 * accum.c[2][i]) / da } else { 0.0 };
            let rim_k = 1.0 + (0.3 - 1.0) * smooth((lum - 0.35) / 0.45);
            let light = rim_k * (edge * (0.15 + 0.55 * spec) * (0.55 + 1.3 * sharp01) * tune.edge_line + glow * (0.055 + 0.075 * spec) * tune.soft_light) * rim;
            // (capped: with the rim turned up it would leave dark clouds where the edge turns from the light, in the corners)
            let dark = (0.05 * glow * (1.0 - spec.min(1.0)) * rim).min(0.12);
            // a soft sheen lying across the glass towards the light
            let (px, py) = ((i % n) as f32 / nf - 0.5, (i / n) as f32 / nf - 0.5);
            let sheen = (0.5 - (px * lx + py * ly) * 0.9).clamp(0.0, 1.0).powi(2) * g.specular * 0.05 * tune.sheen * p.opacity;
            // the glass covers `a` of the pixel, and the light is on the glass: it is lit (up to white) and then put on by
            // the coverage, so that the edge stays smooth (lit first and cut by the coverage after, an edge pixel the shape
            // barely touches was as white as one inside, and a curved edge showed its pixel steps)
            // the light is either white added, or a screen by a power that keeps the glass's own colour (hue_mix blends the
            // two); the edges away from the light then get a power darkening (it deepens the colour)
            let power = 1.0 + HUE_GAIN * (light + sheen);
            let deepen = 1.0 + tune.edge_dark * edge * (1.0 - spec.min(1.0));
            // the glass is deeper in its own colour along its whole edge, inside it (stronger away from the light), under
            // the light that is put on after
            let inner = 1.0 + tune.inner_dark * edge * (0.5 + 0.5 * (1.0 - spec.min(1.0)));
            for k in 0..3 {
                let c0 = accum.c[k][i];
                let c = if da > 1e-4 && inner > 1.0 { da * (c0 / da).clamp(0.0, 1.0).powf(inner) } else { c0 };
                let added = c + da * (light + sheen);
                let screened = if da > 1e-4 { da * (1.0 - (1.0 - (c / da).clamp(0.0, 1.0)).powf(power)) } else { added };
                let lit = mix(added, screened, tune.hue_mix);
                let lit = if da > 1e-4 && deepen > 1.0 { da * (lit / da).clamp(0.0, 1.0).powf(deepen) } else { lit };
                let lit = (lit - da * dark).clamp(0.0, da);
                accum.c[k][i] = mix(c0, lit, a.min(1.0));
            }
        }
        // the exterior light (Icon Composer's "Exterior" specular): the same edge line again on the outer side of the edge,
        // on what lies under the glass, so the edge is lit on both its sides
        if g.exterior > 0.0 {
            for i in (line_reach.y0..line_reach.y1).flat_map(|y| y * n + line_reach.x0..y * n + line_reach.x1) {
                let a = alpha[i].min(1.0);
                let da = accum.c[3][i];
                if a >= 1.0 || da <= 0.0 || line[i] <= 0.0 {
                    continue;
                }
                // (the blurred shape is 0.5 on the edge and falls outwards: a thin band just outside it)
                let band = ((2.0 * line[i]).clamp(0.0, 1.0) * (1.0 - a)).powf(1.5);
                let nd = nrm_x[i] * lx + nrm_y[i] * ly;
                let spec = nd.max(0.0).powf(1.6) + (-nd).max(0.0).powf(2.4) * 0.65;
                let light = (band * (0.15 + 0.55 * spec) * (0.55 + 1.3 * sharp01) * tune.edge_line * rim * g.exterior * 1.3).min(1.0);
                for k in 0..3 {
                    let c = accum.c[k][i];
                    accum.c[k][i] = (c + (da - c) * light).clamp(0.0, da);
                }
            }
        }
    }

    // the coloured fringe of a lens: along the edge the light splits, warm on the outer side of the edge and cool on its
    // inner side, stronger where the edge faces the light
    if glass && g.fringe > 0.0 {
        let (lx, ly) = tune.light_dir();
        let mut soft = alpha.clone();
        let reach = blur_grow(&mut soft, n, (1.1 * unit).max(0.6), bb, room);
        let normals = !nrm_x.is_empty();
        let (warm, cool) = ([1.0f32, 0.32, 0.18], [0.22f32, 0.5, 1.0]);
        for i in (reach.y0..reach.y1).flat_map(|y| y * n + reach.x0..y * n + reach.x1) {
            let (v, da) = (soft[i], accum.c[3][i]);
            if v <= 0.02 || v >= 0.98 || da <= 0.0 {
                continue;
            }
            // (0.5 is the edge: the warm band lies outside it, the cool one inside)
            let out = smooth((v - 0.08) / 0.3) * (1.0 - smooth((v - 0.42) / 0.16));
            let inn = smooth((v - 0.5) / 0.14) * (1.0 - smooth((v - 0.72) / 0.22));
            let facing = if normals { 0.55 + 0.45 * (nrm_x[i] * lx + nrm_y[i] * ly).max(0.0) } else { 0.8 };
            let w_out = (out * g.fringe * facing * 0.65 * p.opacity).min(0.9);
            let w_in = (inn * g.fringe * facing * 0.45 * p.opacity).min(0.9);
            for k in 0..3 {
                let c = accum.c[k][i];
                let c = mix(c, da * warm[k], w_out);
                accum.c[k][i] = mix(c, da * cool[k], w_in);
            }
        }
    }
}

// ----------------------------------------------------------------------------------------------- importing an SVG

/// A document made from an SVG icon: a layer for each shape, groups as the drawing has them. The plate is empty, so the
/// icon looks as it did until something is changed.
pub fn import_svg(name: &str, svg_text: &str) -> Result<IconDoc, Error> {
    let doc = SvgDoc::from_text(svg_text).ok_or_else(|| Error::Foreign("this is not an SVG picture".into()))?;
    let elements = doc.elements();
    if elements.is_empty() {
        return Err(Error::Foreign("this picture has no shapes".into()));
    }
    let mut out = IconDoc::new(name);
    fn build(doc: &SvgDoc, items: &[Outline], elements: &[svgedit::Element], out: &mut IconDoc) -> Vec<Node> {
        let mut nodes = Vec::new();
        for item in items {
            match item {
                Outline::Shape(i) => {
                    let e = &elements[*i];
                    let label = if e.id.is_empty() { format!("{} {}", e.tag, i + 1) } else { e.id.clone() };
                    let id = out.fresh_id();
                    nodes.push(Node { id, name: label, kind: Kind::Layer(Layer { svg: doc.render_text(&[], Some(*i)).into(), props: Variants::new(Props::default()) }) });
                }
                Outline::Group { name, children } => {
                    let kids = build(doc, children, elements, out);
                    let id = out.fresh_id();
                    let label = if name.is_empty() { format!("Group {id}") } else { name.clone() };
                    nodes.push(Node { id, name: label, kind: Kind::Group(Group { children: kids, props: Variants::new(Props::default()) }) });
                }
            }
        }
        nodes
    }
    let nodes = build(&doc, &doc.outline(), &elements, &mut out);
    out.nodes = nodes;
    // an icon's own picture fills its canvas: no empty border until a shadow needs one
    out.margin = 0.0;
    Ok(out)
}

// ----------------------------------------------------------------------------------------------- turning a layer

/// What can be done to the drawing of a layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SvgOp {
    /// left and right change places
    FlipH,
    /// top and bottom change places
    FlipV,
    /// a quarter turn clockwise
    RotateCw,
    /// a quarter turn the other way
    RotateCcw,
}

/// The SVG with its drawing flipped or turned about the centre of the picture: the drawing is wrapped in a group that
/// carries the transform, so that nothing in it is rewritten.
pub fn transform_svg(svg: &str, op: SvgOp) -> Option<String> {
    let open_at = svg.find("<svg")?;
    let open_end = open_at + svg[open_at..].find('>')? + 1;
    let close_at = svg.rfind("</svg>")?;
    if close_at < open_end || svg[..open_end].ends_with("/>") {
        return None;
    }
    let tag = &svg[open_at..open_end];
    let attr = |name: &str| -> Option<String> {
        let key = format!("{name}=\"");
        let from = tag.find(&key)? + key.len();
        Some(tag[from..from + tag[from..].find('"')?].to_string())
    };
    let nums = |s: &str| -> Vec<f32> { s.split([' ', ',']).filter_map(|t| t.parse().ok()).collect() };
    let (x, y, w, h) = match attr("viewBox").map(|v| nums(&v)) {
        Some(v) if v.len() == 4 => (v[0], v[1], v[2], v[3]),
        _ => (0.0, 0.0, attr("width")?.trim_end_matches("px").parse().ok()?, attr("height")?.trim_end_matches("px").parse().ok()?),
    };
    let (cx, cy) = (x + w / 2.0, y + h / 2.0);
    let t = match op {
        SvgOp::FlipH => format!("translate({} 0) scale(-1 1)", 2.0 * cx),
        SvgOp::FlipV => format!("translate(0 {}) scale(1 -1)", 2.0 * cy),
        SvgOp::RotateCw => format!("rotate(90 {cx} {cy})"),
        SvgOp::RotateCcw => format!("rotate(-90 {cx} {cy})"),
    };
    Some(format!("{}<g transform=\"{t}\">{}</g>{}", &svg[..open_end], &svg[open_end..close_at], &svg[close_at..]))
}

/// A box blur with radius `r`, three passes each way (close to a gaussian); outside the picture is 0.
fn blur_zero(src: &[f32], n: usize, r: usize) -> Vec<f32> {
    let mut a = src.to_vec();
    let mut b = vec![0f32; a.len()];
    let k = (2 * r + 1) as f32;
    for _ in 0..3 {
        for y in 0..n {
            let row = &a[y * n..(y + 1) * n];
            let at = |x: isize| if x < 0 || x >= n as isize { 0.0 } else { row[x as usize] };
            let mut acc: f32 = (-(r as isize)..=r as isize).map(at).sum();
            for x in 0..n {
                b[y * n + x] = acc / k;
                acc += at(x as isize + r as isize + 1) - at(x as isize - r as isize);
            }
        }
        for x in 0..n {
            let at = |y: isize| if y < 0 || y >= n as isize { 0.0 } else { b[y as usize * n + x] };
            let mut acc: f32 = (-(r as isize)..=r as isize).map(at).sum();
            for y in 0..n {
                a[y * n + x] = acc / k;
                acc += at(y as isize + r as isize + 1) - at(y as isize - r as isize);
            }
        }
    }
    a
}

/// The plate's coverage blurred for the rim of its glass edge, and wider for the bevel.
pub(crate) type Blurs = Arc<(Vec<f32>, Vec<f32>)>;

fn edge_blurs(shape: &[f32], n: usize) -> (Vec<f32>, Vec<f32>) {
    let side = n as f32 * plate_fit();
    let (r_rim, r_bevel) = (((side * 0.02).round() as usize).max(1), ((side * 0.045).round() as usize).max(2));
    (blur_zero(shape, n, r_rim), blur_zero(shape, n, r_bevel))
}

/// The glass edge of the phone's launcher (`android/src/apps.rs`, `glass_edges`) on a finished icon: along the outline
/// of `shape` (the plate's coverage, n × n) a thin bright rim, strongest on the side turned to the light (`toward`, a
/// unit vector from the glass to the light) and weaker on the opposite one, and a faint bevel inside it, lighter towards
/// the light and darker away from it. `amount` scales it all (1 is the phone's). The picture has straight alpha.
pub fn edge_glow(img: &mut RgbaImage, shape: &[f32], amount: f32, toward: (f32, f32), engine: &Engine) {
    let n = img.width() as usize;
    if n < 8 || shape.len() != n * n || img.height() as usize != n {
        return;
    }
    // (the plate is the same picture after picture: its two blurs are kept)
    let key = {
        let mut h = 0xcbf29ce484222325u64 ^ (n as u64) << 32 ^ plate_fit().to_bits() as u64;
        for v in shape {
            h = (h ^ v.to_bits() as u64).wrapping_mul(0x100000001b3);
        }
        h
    };
    let blurs = engine.kept().edges.get_or(key, || Arc::new(edge_blurs(shape, n)));
    let (rim, bevel) = (&blurs.0, &blurs.1);
    let (lx, ly) = toward;
    let at = |v: &[f32], x: usize, y: usize| v[y.min(n - 1) * n + x.min(n - 1)];
    let normal = |v: &[f32], x: usize, y: usize| {
        let gx = at(v, x + 1, y) - at(v, x.saturating_sub(1), y);
        let gy = at(v, x, y + 1) - at(v, x, y.saturating_sub(1));
        let l = (gx * gx + gy * gy).sqrt();
        if l < 1e-5 {
            (0.0, 0.0)
        } else {
            (-gx / l, -gy / l)
        }
    };
    let px = img.as_mut();
    // (in bands of rows, on all the cores the editor lets it take)
    let band = n.div_ceil(wide_threads(n * n) * 4).max(1);
    let paint = |y0: usize, rows: &mut [u8]| {
        for (dy, line) in rows.chunks_mut(n * 4).enumerate() {
            let y = y0 + dy;
            for x in 0..n {
                let a = shape[y * n + x];
                if a <= 0.0 {
                    continue;
                }
                // (deep inside the shape there is neither rim nor bevel)
                if rim[y * n + x] >= 0.97 && bevel[y * n + x] > 0.9999 {
                    continue;
                }
                let edge = ((0.97 - rim[y * n + x]) / 0.42).clamp(0.0, 1.0).powf(1.3);
                let (nx, ny) = normal(rim, x, y);
                let facing = nx * lx + ny * ly;
                let light = 0.2 + 0.8 * facing.max(0.0).powf(1.2) + 0.6 * (-facing).max(0.0).powf(1.5);
                let t_rim = (edge * light * 0.8 * amount).min(0.85);
                let band_of = ((1.0 - bevel[y * n + x]).clamp(0.0, 1.0) * 1.6).min(1.0);
                let (bx, by) = normal(bevel, x, y);
                let shade = (bx * lx + by * ly) * band_of * amount;
                let p = &mut line[x * 4..][..4];
                for c in 0..3 {
                    let mut v = p[c] as f32;
                    if shade > 0.0 {
                        v += (255.0 - v) * (shade * 0.22).min(1.0);
                    } else {
                        v *= (1.0 + shade * 0.18).max(0.0);
                    }
                    v += (255.0 - v) * t_rim;
                    p[c] = v.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    };
    if band >= n {
        paint(0, px);
    } else {
        std::thread::scope(|sc| {
            for (k, rows) in px.chunks_mut(band * n * 4).enumerate() {
                let paint = &paint;
                sc.spawn(move || paint(k * band, rows));
            }
        });
    }
}

#[cfg(test)]
mod tests {
    fn renderer() -> Renderer {
        Renderer::new(&Engine::on_processor())
    }

    /// A renderer that draws the layers as the document has them: no plate, and plain layers left plain.
    fn bare() -> Renderer {
        let mut r = renderer();
        r.tune.plate = Shape::None;
        r.tune.dress = false;
        r
    }

    #[test]
    fn a_look_can_be_drawn_from_another_look_or_from_tinted_by_icon() {
        let mut doc = import_svg("t", ICON).unwrap();
        let mut r = renderer();
        let (default, dark) = (r.render(&doc, Appearance::Default, 96), r.render(&doc, Appearance::Dark, 96));
        assert_ne!(default.as_raw(), dark.as_raw());
        // dark drawn as the default look
        doc.bases[1] = Base::Look(Appearance::Default);
        assert_eq!(r.render(&doc, Appearance::Dark, 96).as_raw(), default.as_raw(), "the same picture");
        assert_eq!(r.render(&doc, Appearance::Default, 96).as_raw(), default.as_raw(), "the default look is not changed by that");
        // the default look drawn as tinted by icon: what a caller asking for that look gets
        doc.bases = [Base::Own; 6];
        let mut by_icon = renderer();
        by_icon.tint_by_icon = true;
        let tinted = by_icon.render(&doc, Appearance::TintedLight, 96);
        doc.bases[0] = Base::TintedByIcon;
        assert_eq!(r.render(&doc, Appearance::Default, 96).as_raw(), tinted.as_raw());
        // and the dark one after the default one, which is after the tinted one
        doc.bases[1] = Base::Look(Appearance::Default);
        assert_eq!(r.render(&doc, Appearance::Dark, 96).as_raw(), tinted.as_raw());
        assert!(!r.tint_by_icon, "the renderer is left as it was");
        // two looks drawn from each other end up drawn as themselves
        doc.bases = [Base::Own; 6];
        doc.bases[0] = Base::Look(Appearance::Dark);
        doc.bases[1] = Base::Look(Appearance::Default);
        assert_eq!(doc.source(Appearance::Default), (Appearance::Default, false));
        r.render(&doc, Appearance::Default, 64);
    }

    #[test]
    fn a_look_taken_from_another_can_be_made_its_own_and_draws_the_same() {
        let mut doc = import_svg("t", ICON).unwrap();
        let mut r = renderer();
        let shown = r.render(&doc, Appearance::Default, 96);
        // dark drawn as the default look, then made unique: its own settings are those, and nothing is followed any more
        doc.bases[1] = Base::Look(Appearance::Default);
        let (bg, props) = r.drawn_settings(&doc, Appearance::Default);
        doc.background.pin(Appearance::Dark, bg);
        for (id, p) in props {
            doc.find_mut(id).unwrap().props_mut().pin(Appearance::Dark, p);
        }
        doc.bases[1] = Base::Own;
        assert_eq!(r.render(&doc, Appearance::Dark, 96).as_raw(), shown.as_raw(), "dark now draws what default draws, by itself");
        // and it is its own: a change in the default look does not reach it
        let id = doc.layers()[0].id;
        let mut p = Palette::default().props(doc.find(id).unwrap(), Appearance::Default);
        p.opacity = 0.4;
        Palette::default().set_props(doc.find_mut(id).unwrap(), Appearance::Default, p);
        assert_eq!(r.render(&doc, Appearance::Dark, 96).as_raw(), shown.as_raw(), "dark is not moved by it");
        assert_ne!(r.render(&doc, Appearance::Default, 96).as_raw(), shown.as_raw());
    }

    #[test]
    fn every_black_plate_of_the_dark_look_is_the_same() {
        let r = renderer();
        let mut doc = IconDoc::new("x");
        let usual = r.plate_for(&doc, Appearance::Dark);
        let mut b = Palette::default().background(&doc, Appearance::Dark);
        (b.top, b.bottom, b.glass.specular) = ([0.2, 0.2, 0.23], [0.1, 0.1, 0.12], 0.1);
        doc.background.pin(Appearance::Dark, b);
        assert_eq!(r.plate_for(&doc, Appearance::Dark), usual);
        // a colour is the icon's own, and no plate stays none
        for (fill, top) in [(FillKind::Gradient, [0.2, 0.24, 0.36]), (FillKind::None, [0.1, 0.1, 0.1])] {
            (b.fill, b.top) = (fill, top);
            doc.background.pin(Appearance::Dark, b);
            let got = r.plate_for(&doc, Appearance::Dark);
            assert_eq!((got.fill, got.top), (fill, top));
        }
    }

    #[test]
    fn a_plain_icon_is_dressed_in_the_default_look_only() {
        let doc = import_svg("t", r##"<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 64 64"><circle cx="32" cy="32" r="16" fill="#2060ff"/></svg>"##).unwrap();
        let mut plain = renderer();
        plain.tune.dress = false;
        let mut dressed = renderer();
        assert!(dressed.tune.dress, "icons are dressed unless it is turned off");
        // (10, 32): on the plate, left of the circle
        let (white, pale) = (px(&plain.render(&doc, Appearance::Default, 128), 10, 64), px(&dressed.render(&doc, Appearance::Default, 128), 10, 64));
        assert!(white[2].abs_diff(white[0]) < 12, "the plate every icon gets is white: {white:?}");
        assert!(pale[2] > pale[0] + 20 && pale[0] > 150, "dressed, it is a pale blue, the colour of the icon: {pale:?}");
        // the layer is glass: light on its edge and a shadow under it change the picture round it
        let (a, b) = (plain.render(&doc, Appearance::Default, 128), dressed.render(&doc, Appearance::Default, 128));
        assert_ne!(px(&a, 64, 98), px(&b, 64, 98), "the shadow under the circle");
        // the dark look is the same either way
        assert_eq!(plain.render(&doc, Appearance::Dark, 128).as_raw(), dressed.render(&doc, Appearance::Dark, 128).as_raw(), "dark is left as it was");
        // a plate set by hand is kept
        let mut own = doc.clone();
        own.background.default = Background { fill: FillKind::Solid, top: [0.0, 1.0, 0.0], ..own.background.default };
        let green = px(&dressed.render(&own, Appearance::Default, 128), 10, 64);
        assert!(green[1] > 200 && green[0] < 60, "{green:?}");
    }

    use super::*;

    const ICON: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 64 64">
 <rect id="back" x="8" y="8" width="48" height="48" fill="#ff0000"/>
 <g id="pair"><circle cx="32" cy="32" r="14" fill="#0000ff"/><circle cx="46" cy="18" r="6" fill="#00ff00"/></g>
</svg>"##;

    fn px(img: &RgbaImage, x: u32, y: u32) -> [u8; 4] {
        img.get_pixel(x, y).0
    }

    /// The graphics card draws what the processor draws: every part of the glass, a group drawn on its own, every look and
    /// a size of each blur (the one-pass blur up to 512 pixels, the box at a time above). Without a dedicated card there is
    /// nothing to compare.
    /// The passes over a picture on all the cores (the editor's) give the very same picture as on one: 3D object, glass,
    /// edge glow and all.
    #[test]
    fn all_the_cores_draw_the_same_picture_as_one() {
        let mut doc = import_svg("t", ICON).unwrap();
        let ids: Vec<u32> = doc.layers().iter().map(|l| l.id).collect();
        for id in &ids {
            let p = &mut doc.find_mut(*id).unwrap().props_mut().default;
            p.glass = Glass { enabled: true, specular: 0.8, blur: 0.6, refraction: 0.7, translucency: 0.3, shadow: ShadowKind::Chromatic, shadow_amount: 0.5, bevel: 0.4, bevel_width: 0.5, inner_shadow: 0.3, glow: 0.3, exterior: 0.0, fringe: 0.0, even: false };
        }
        // and a glass jar as a 3D layer (with its own shadow and fringe)
        if let Some(Kind::Layer(l)) = doc.find_mut(ids[0]).map(|n| &mut n.kind) {
            let jar = crate::solid::Solid { material: crate::solid::Material::Crystal, fringe: 1.0, ..crate::solid::Solid::default() };
            l.svg = jar.to_svg().into();
        }
        let mut r = renderer();
        r.tune.edge_glow = 1.0;
        let one = r.render(&doc, Appearance::Default, 600);
        let mut r = renderer();
        r.all_cores = true;
        r.tune.edge_glow = 1.0;
        let all = r.render(&doc, Appearance::Default, 600);
        assert!(one.as_raw() == all.as_raw(), "the same to the bit");
    }

    #[test]
    fn two_renderers_at_once_keep_their_own_tint_and_glass() {
        let doc = import_svg("t", ICON).unwrap();
        let engine = Engine::on_processor();
        let one = |tint: [f32; 3], clear: ClearStyle| {
            let mut r = Renderer::new(&engine);
            (r.tint, r.tune.clear) = (tint, clear);
            [Appearance::TintedLight, Appearance::ClearLight].map(|look| r.render(&doc, look, 64).into_raw())
        };
        let (red, ink) = (one([0.9, 0.1, 0.1], ClearStyle::Frost), one([0.1, 0.2, 0.9], ClearStyle::Ink));
        assert!(red[0] != ink[0] && red[1] != ink[1]);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| (0..8).for_each(|_| assert!(one([0.9, 0.1, 0.1], ClearStyle::Frost) == red)));
                s.spawn(|| (0..8).for_each(|_| assert!(one([0.1, 0.2, 0.9], ClearStyle::Ink) == ink)));
            }
        });
    }

    #[test]
    fn an_even_translucency_has_no_gradient_and_full_leaves_nothing_of_the_colour() {
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64"><rect x="8" y="8" width="48" height="48" fill="#ff0000"/></svg>"##;
        let mut doc = import_svg("t", svg).unwrap();
        let id = doc.layers()[0].id;
        let mut shot = |even: bool, translucency: f32| {
            let glass = Glass { enabled: true, specular: 0.0, refraction: 0.0, shadow: ShadowKind::None, translucency, even, ..Glass::default() };
            doc.find_mut(id).unwrap().props_mut().default.glass = glass;
            let img = bare().render(&doc, Appearance::Default, 128);
            [px(&img, 64, 30)[3], px(&img, 64, 98)[3]]
        };
        let [top, bottom] = shot(false, 0.5);
        assert!(top > bottom + 60, "a gradient: {top} {bottom}");
        let [top, bottom] = shot(true, 0.5);
        assert!(top == bottom && top.abs_diff(128) < 3, "even: {top} {bottom}");
        assert_eq!(shot(true, 1.0), [0, 0]);
    }

    #[test]
    fn the_card_draws_what_the_processor_draws() {
        let mut doc = import_svg("t", ICON).unwrap();
        let ids: Vec<u32> = doc.layers().iter().map(|l| l.id).collect();
        for (k, id) in ids.iter().enumerate() {
            let p = &mut doc.find_mut(*id).unwrap().props_mut().default;
            p.glass = Glass { enabled: true, specular: 0.8, blur: 0.6, refraction: 0.7, translucency: 0.3, shadow: if k == 0 { ShadowKind::Chromatic } else { ShadowKind::Neutral }, shadow_amount: 0.5, bevel: 0.4, bevel_width: 0.5, inner_shadow: 0.3, glow: 0.3, exterior: 0.0, fringe: 0.0, even: false };
            p.glass.even = k == 1;
            p.blend = if k == 2 { Blend::Overlay } else { Blend::Normal };
        }
        let group = doc.nodes[1].id;
        doc.find_mut(group).unwrap().props_mut().default = Props { opacity: 0.8, scale: 0.9, offset: [0.03, -0.02], glass: Glass { enabled: true, ..Glass::default() }, glass_mode: GlassMode::Combined, ..Props::default() };
        let mut cpu = renderer();
        cpu.tune.bevel = 0.2;
        let engine = Engine::default();
        let Some(g) = engine.gpu() else { return };
        let mut card = Renderer { tune: cpu.tune, ..Renderer::new(&engine) };
        for look in Appearance::ALL {
            for n in [64, 700] {
                let mut job = gpu::Job::default();
                if !gpu::write(&mut card, g, &mut job, &doc, look, n) {
                    return;
                }
                let b = gpu::run(&engine, g, job, false, None).unwrap().remove(0);
                let mut a = cpu.render_cpu(&doc, look, n);
                // (the card puts the glass edge on as well)
                if let Some((shape, amount, light)) = cpu.edge(&doc, look) {
                    edge_glow(&mut a, &cpu.mask(shape, n), amount, light, &engine);
                }
                let diffs: Vec<u8> = a.as_raw().iter().zip(b.as_raw()).map(|(x, y)| x.abs_diff(*y)).collect();
                let mean = diffs.iter().map(|&d| d as f64).sum::<f64>() / diffs.len() as f64;
                let worst = diffs.iter().max().copied().unwrap_or(0);
                assert!(mean < 0.05 && worst <= 32, "{look:?} at {n}: mean {mean:.4}, worst {worst}");
            }
        }
    }

    #[test]
    fn an_import_has_a_layer_per_shape_and_looks_like_the_svg() {
        let doc = import_svg("t", ICON).unwrap();
        assert_eq!(doc.layers().len(), 3);
        assert!(matches!(doc.nodes[1].kind, Kind::Group(_)), "the <g> became a group");
        let img = bare().render(&doc, Appearance::Default, 64);
        assert_eq!(px(&img, 32, 32), [0, 0, 255, 255], "the blue circle on the red square");
        assert_eq!(px(&img, 12, 50), [255, 0, 0, 255]);
        assert_eq!(px(&img, 2, 2)[3], 0);
    }

    #[test]
    fn opacity_hiding_and_blending_change_the_picture() {
        let mut doc = import_svg("t", ICON).unwrap();
        let circle = doc.layers()[1].id;
        let mut r = bare();
        // hidden: the red square shows where the circle was
        {
            let p = &mut doc.find_mut(circle).unwrap().props_mut().default;
            p.visible = false;
        }
        assert_eq!(px(&r.render(&doc, Appearance::Default, 64), 32, 32), [255, 0, 0, 255]);
        // half transparent: red and blue mixed
        {
            let p = &mut doc.find_mut(circle).unwrap().props_mut().default;
            p.visible = true;
            p.opacity = 0.5;
        }
        let mixed = px(&r.render(&doc, Appearance::Default, 64), 32, 32);
        assert!(mixed[0] > 100 && mixed[2] > 100, "red and blue: {mixed:?}");
        // multiplied: blue times red is black
        {
            let p = &mut doc.find_mut(circle).unwrap().props_mut().default;
            p.opacity = 1.0;
            p.blend = Blend::Multiply;
        }
        let black = px(&r.render(&doc, Appearance::Default, 64), 32, 32);
        assert!(black[0] < 20 && black[2] < 20, "multiply: {black:?}");
    }

    #[test]
    fn a_layer_can_be_recoloured_scaled_and_moved() {
        let mut doc = import_svg("t", ICON).unwrap();
        let square = doc.layers()[0].id;
        let mut r = bare();
        {
            let p = &mut doc.find_mut(square).unwrap().props_mut().default;
            p.scale = 0.5;
            p.fill = Some([1.0, 1.0, 0.0]);
        }
        let img = r.render(&doc, Appearance::Default, 64);
        assert_eq!(px(&img, 22, 42), [255, 255, 0, 255], "yellow now, and smaller");
        assert_eq!(px(&img, 12, 50)[3], 0, "no longer reaches the corner");
        doc.find_mut(square).unwrap().props_mut().default.offset = [0.25, 0.0];
        let moved = r.render(&doc, Appearance::Default, 64);
        assert_eq!(px(&moved, 56, 42), [255, 255, 0, 255], "moved right");
    }

    #[test]
    fn the_dark_and_tinted_looks_have_their_own_settings() {
        let mut doc = import_svg("t", ICON).unwrap();
        let square = doc.layers()[0].id;
        {
            let n = doc.find_mut(square).unwrap();
            let mut p = Palette::default().props(n, Appearance::Dark);
            p.visible = false;
            Palette::default().set_props(n, Appearance::Dark, p);
        }
        let mut r = renderer();
        r.tune.dress = false;
        assert_eq!(px(&r.render(&doc, Appearance::Default, 64), 12, 50), [255, 0, 0, 255]);
        // hidden in the dark look only: what is there is the dark plate, the same for every icon
        let dark = px(&r.render(&doc, Appearance::Dark, 64), 12, 50);
        assert!(dark[0] < 80 && dark[3] == 255, "the layer is gone and the dark base shows: {dark:?}");
        let other = import_svg("other", r##"<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 64 64"><rect width="64" height="64" fill="#00ff00"/></svg>"##).unwrap();
        let plate = |d: &IconDoc| Palette::default().background(d, Appearance::Dark);
        assert_eq!(plate(&doc).top, plate(&other).top, "the base of the dark icons is always the same");
        // the tinted looks paint everything in the tint colour (a purple here): plate and layers
        r.tint = [0.42, 0.34, 0.80];
        let tinted = px(&r.render(&doc, Appearance::TintedLight, 64), 12, 50);
        assert!(tinted[2] > tinted[1] + 20, "purple-ish plate: {tinted:?}");
        let clear = px(&r.render(&doc, Appearance::ClearLight, 64), 12, 50);
        assert!((clear[0] as i32 - clear[2] as i32).abs() < 12, "the clear look is grey: {clear:?}");
        // a look that was set keeps what it was given
        doc.background.default.fill = FillKind::Solid;
        Palette::default().set_background(&mut doc, Appearance::TintedDark, Background { shape: Shape::Circle, fill: FillKind::Solid, top: [1.0, 0.0, 0.0], bottom: [1.0, 0.0, 0.0], glass: Glass::default() });
        let own = px(&r.render(&doc, Appearance::TintedDark, 64), 32, 4);
        assert!(own[0] > 200 && own[1] < 60, "its own plate colour: {own:?}");
    }

    #[test]
    fn a_look_inherits_from_the_default_look_and_from_its_parent_look() {
        let mut doc = import_svg("t", ICON).unwrap();
        let circle = doc.layers()[1].id;
        let mut r = bare();
        // the circle is hidden in the default look afterwards: the dark look, which set nothing about it, follows
        doc.find_mut(circle).unwrap().props_mut().default.visible = false;
        assert_eq!(px(&r.render(&doc, Appearance::Dark, 64), 32, 32), [255, 0, 0, 255], "hidden in the dark look too");
        // set in the dark look, it stays so when the default look changes
        let n = doc.find_mut(circle).unwrap();
        let mut p = Palette::default().props(n, Appearance::Dark);
        p.visible = true;
        Palette::default().set_props(n, Appearance::Dark, p);
        assert_eq!(px(&r.render(&doc, Appearance::Dark, 64), 32, 32), [0, 0, 255, 255], "shown in the dark look");
        assert_eq!(px(&r.render(&doc, Appearance::Default, 64), 32, 32), [255, 0, 0, 255], "still hidden in the default one");
    }

    #[test]
    fn a_layer_can_be_painted_with_a_gradient_and_have_a_bevel_and_a_glow() {
        let mut doc = import_svg("t", ICON).unwrap();
        let id = doc.layers()[0].id;
        let mut p = Palette::default().props(doc.find(id).unwrap(), Appearance::Default);
        p.gradient = Some(Gradient { a: [0.0, 0.0, 1.0], b: [1.0, 0.0, 0.0], ..Gradient::default() });
        Palette::default().set_props(doc.find_mut(id).unwrap(), Appearance::Default, p);
        let img = bare().render(&doc, Appearance::Default, 64);
        let (top, bottom) = (px(&img, 20, 10), px(&img, 20, 54));
        assert!(top[2] > 150 && top[0] < 100, "blue at the top: {top:?}");
        assert!(bottom[0] > 150 && bottom[2] < 100, "red at the bottom: {bottom:?}");
        // a radial one is the first colour in the middle of the shape
        p.gradient = Some(Gradient { radial: true, ..p.gradient.unwrap() });
        Palette::default().set_props(doc.find_mut(id).unwrap(), Appearance::Default, p);
        let plain = bare().render(&doc, Appearance::Default, 64);
        assert!(px(&plain, 12, 50)[0] > 100 || px(&plain, 12, 50)[2] > 100, "painted");
        // bevel, inner shadow and glow change the picture
        for (name, glass) in [
            ("bevel", Glass { enabled: true, bevel: 1.0, ..Glass::default() }),
            ("inner shadow", Glass { enabled: true, inner_shadow: 1.0, ..Glass::default() }),
            ("glow", Glass { enabled: true, glow: 1.0, ..Glass::default() }),
        ] {
            let mut q = p;
            q.glass = Glass { specular: 0.0, shadow: ShadowKind::None, refraction: 0.0, ..glass };
            Palette::default().set_props(doc.find_mut(id).unwrap(), Appearance::Default, q);
            let with = bare().render(&doc, Appearance::Default, 64);
            assert_ne!(with.as_raw(), plain.as_raw(), "{name} changes the picture");
        }
    }

    #[test]
    fn a_gradient_of_blobs_puts_each_colour_where_its_blob_is() {
        let mut doc = import_svg("t", ICON).unwrap();
        let id = doc.layers()[0].id;
        let mut p = Palette::default().props(doc.find(id).unwrap(), Appearance::Default);
        let mut blobs = Blobs::default();
        blobs.spots[0] = Blob { at: [0.1, 0.5], size: 0.5, colour: [1.0, 0.0, 0.0] };
        blobs.spots[1] = Blob { at: [0.9, 0.5], size: 0.5, colour: [0.0, 1.0, 0.0] };
        blobs.count = 2;
        p.gradient = Some(Gradient { a: [0.0, 0.0, 1.0], blobs, ..Gradient::default() });
        Palette::default().set_props(doc.find_mut(id).unwrap(), Appearance::Default, p);
        let img = bare().render(&doc, Appearance::Default, 64);
        let (l, r) = (px(&img, 14, 32), px(&img, 50, 32));
        assert!(l[0] > l[1] && l[0] > 120, "red on the left: {l:?}");
        assert!(r[1] > r[0] && r[1] > 120, "green on the right: {r:?}");
    }

    #[test]
    fn flipping_and_turning_a_layer_moves_its_drawing() {
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 64 64"><rect x="0" y="0" width="16" height="16" fill="#ff0000"/></svg>"##;
        let at = |s: &str, x: u32, y: u32| px(&bare().render(&import_svg("t", s).unwrap(), Appearance::Default, 64), x, y);
        assert_eq!(at(svg, 4, 4), [255, 0, 0, 255]);
        assert_eq!(at(&transform_svg(svg, SvgOp::FlipH).unwrap(), 60, 4), [255, 0, 0, 255]);
        assert_eq!(at(&transform_svg(svg, SvgOp::FlipV).unwrap(), 4, 60), [255, 0, 0, 255]);
        assert_eq!(at(&transform_svg(svg, SvgOp::RotateCw).unwrap(), 60, 4), [255, 0, 0, 255]);
        assert_eq!(at(&transform_svg(svg, SvgOp::RotateCcw).unwrap(), 4, 60), [255, 0, 0, 255]);
    }

    #[test]
    fn the_clear_look_can_keep_the_colours_of_the_layers() {
        let doc = import_svg("t", ICON).unwrap();
        let red_at = |colour: bool| {
            let mut r = bare();
            r.tune = GlassTune { colour_clear: colour, ..GlassTune::default() };
            px(&r.render(&doc, Appearance::ClearLight, 64), 12, 50)
        };
        let grey = red_at(false);
        let coloured = red_at(true);
        assert!((grey[0] as i32 - grey[2] as i32).abs() < 12, "the clear look is grey: {grey:?}");
        assert!(coloured[0] as i32 > coloured[1] as i32 + 60, "kept red: {coloured:?}");
    }

    #[test]
    fn the_auto_style_is_frost_over_a_dark_picture_and_contrast_over_a_light_one() {
        let (dark_back, light_back) = ([0.20, 0.10, 0.30], [0.97, 0.98, 1.0]);
        // the codes the tuning file keeps did not move
        assert_eq!(ClearStyle::from_code(0), ClearStyle::Frost);
        assert_eq!(ClearStyle::from_code(3), ClearStyle::Colour);
        assert_eq!(ClearStyle::from_code(4), ClearStyle::Auto);
        assert!(ClearStyle::Auto.follows_backdrop());
        // dark picture: Frost exactly
        assert_eq!(auto_ink(dark_back, 0.9, false), frost_ink(dark_back, 0.9, false));
        assert_eq!(ClearStyle::Auto.plate_tint_over(dark_back, false), ClearStyle::Frost.plate_tint(false));
        // light picture: a white symbol on smoky glass, the shadow under it still dark
        let white = auto_ink(light_back, 1.0, false);
        assert!(white.iter().all(|v| *v > 0.97), "a white symbol: {white:?}");
        assert!(auto_ink(light_back, 0.06, false)[0] < 0.2, "the shadow stays dark");
        assert_eq!(ClearStyle::Auto.plate_tint_over(light_back, false), ClearStyle::Contrast.plate_tint(false));
        assert_eq!(ClearStyle::Auto.plate_tint_over(light_back, true), ClearStyle::Contrast.plate_tint(true));
        // in between it is in between, and never jumps
        let mut last = 0.0;
        for i in 0..=100 {
            let v = i as f32 / 100.0;
            let k = auto_amount([v; 3]);
            assert!(k >= last && (k - last) < 0.08, "{v}: {k}");
            last = k;
        }
        assert!(last == 1.0 && auto_amount([0.0; 3]) == 0.0);
    }

    #[test]
    fn sharpness_changes_how_crisp_the_edges_of_the_glass_are() {
        let mut doc = import_svg("t", ICON).unwrap();
        let id = doc.layers()[0].id;
        let mut p = Palette::default().props(doc.find(id).unwrap(), Appearance::Default);
        p.glass = Glass { enabled: true, specular: 1.0, refraction: 1.0, ..Glass::default() };
        Palette::default().set_props(doc.find_mut(id).unwrap(), Appearance::Default, p);
        let draw = |sharp: f32| {
            let mut r = bare();
            r.tune = GlassTune { sharp, ..r.tune };
            r.render(&doc, Appearance::Default, 128)
        };
        assert_ne!(draw(0.3).as_raw(), draw(2.0).as_raw(), "soft and crisp glass are not the same picture");
        assert_eq!(draw(GlassTune::default().sharp).as_raw(), bare().render(&doc, Appearance::Default, 128).as_raw(), "the reference sharpness is what the plain renderer uses");
    }

    #[test]
    fn a_picture_behind_the_glass_is_blurred_and_kept() {
        let doc = import_svg("t", ICON).unwrap();
        let mut r = bare();
        r.backdrop = Some(Arc::new(RgbaImage::from_pixel(64, 64, Rgba([10, 200, 30, 255]))));
        let img = r.render(&doc, Appearance::Default, 64);
        assert_eq!(px(&img, 2, 2), [10, 200, 30, 255], "the picture holds the backdrop where nothing is drawn");
        assert_eq!(px(&img, 12, 50), [255, 0, 0, 255], "and the layers are on it");
    }
}
