//! The ray tracer, drawing objects in the manner of the desktop's flat icons rather than as photographs: faces in clean
//! colours, lighter towards the light, a soft gloss and a light rim; glass as the flat glass layers are, a frosted window
//! onto the plate and the layers under the object, filled with its own colour. The object casts real soft shadows on that
//! ground, and has the red and blue edge of the desktop's glass.

use super::mesh::{self, add, cross, mul, sub, unit, Mesh, V};
use super::kernel::kernel::{to_linear, EYE, GROUND};
use super::{Material, Solid};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, OnceLock};

/// A square picture, premultiplied.
#[derive(Clone, PartialEq)]
pub struct Image {
    pub n: usize,
    pub pixels: Vec<[f32; 4]>,
}

impl Image {
    pub fn new(n: usize) -> Image {
        Image { n, pixels: vec![[0.0; 4]; n * n] }
    }
}

/// What the tracer gives: the object, and how much each pixel of the ground under it is darkened (1 is not at all).
pub struct Shot {
    pub image: Image,
    pub shadow: Vec<[f32; 3]>,
    /// it was given up half done (`stop`): not to be shown nor kept
    pub cut: bool,
}

/// how many times the careful pictures being traced were given up (`stop`)
static STOPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Give up the careful pictures being traced now (a rough one, drawn while an object is turned, is never given up): the
/// editor calls it when the object is taken again, so that it does not wait for a picture that is out of date already.
pub fn stop() {
    STOPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The count of `stop`s: a picture begun at one count and finished at another was given up.
pub fn stops() -> u64 {
    STOPS.load(std::sync::atomic::Ordering::Relaxed)
}

thread_local! {
    /// the pictures this thread traces may be given up by `stop` (the editor's preview); others, as the pictures written
    /// into the icon theme, are always finished
    static STOPPABLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Let `stop` give up the pictures this thread traces from now on.
pub fn stoppable(on: bool) {
    STOPPABLE.with(|s| s.set(on));
}


/// The picture behind the object in linear light, sharp and blurred (for the rough materials).
pub struct Ground {
    sharp: Image,
    soft: OnceLock<Image>,
    /// the hue of the whole picture (linear, its lightness taken out): what the room is lit with for clear glass
    hue: OnceLock<[f32; 3]>,
}

impl Ground {
    pub fn new(picture: &Image) -> Ground {
        let pixels = picture.pixels.iter().map(|p| {
            let a = p[3];
            if a <= 1e-5 {
                return [0.0; 4];
            }
            [to_linear(p[0] / a) * a, to_linear(p[1] / a) * a, to_linear(p[2] / a) * a, a]
        }).collect();
        Ground { sharp: Image { n: picture.n, pixels }, soft: OnceLock::new(), hue: OnceLock::new() }
    }

    fn hue(&self) -> [f32; 3] {
        *self.hue.get_or_init(|| {
            let mut sum = [0.0f32; 3];
            for p in &self.sharp.pixels {
                sum = [sum[0] + p[0], sum[1] + p[1], sum[2] + p[2]];
            }
            let lum = (0.2126 * sum[0] + 0.7152 * sum[1] + 0.0722 * sum[2]).max(1e-6);
            sum.map(|v| (v / lum).clamp(0.0, 3.0))
        })
    }

    fn soft(&self) -> &Image {
        self.soft.get_or_init(|| {
            // three box blurs along the rows and the columns: near enough a Gaussian
            let n = self.sharp.n;
            let r = (n / 28).max(1) as isize;
            let mut a = self.sharp.pixels.clone();
            let mut b = a.clone();
            for pass in 0..6 {
                let (step, line) = if pass % 2 == 0 { (1, n) } else { (n, 1) };
                for k in 0..n {
                    let at = |i: isize| a[k * line + i.clamp(0, n as isize - 1) as usize * step];
                    let mut sum = [0.0f32; 4];
                    for i in -r..=r {
                        let p = at(i);
                        sum = std::array::from_fn(|c| sum[c] + p[c]);
                    }
                    for i in 0..n as isize {
                        b[k * line + i as usize * step] = sum.map(|v| v / (2 * r + 1) as f32);
                        let (inn, out) = (at(i + r + 1), at(i - r));
                        sum = std::array::from_fn(|c| sum[c] + inn[c] - out[c]);
                    }
                }
                std::mem::swap(&mut a, &mut b);
            }
            Image { n, pixels: a }
        })
    }
}

/// Where the object is in the picture.
#[derive(Clone, Copy)]
pub struct View {
    /// the pixel under the middle of the object
    pub centre: [f32; 2],
    /// pixels to a unit of the world
    pub unit: f32,
    /// rays along each side of a pixel (1 .. 3); 0 draws a rough picture, one ray for four pixels
    pub samples: u32,
    /// nothing of the ground is taken from outside these pixels (the plate)
    pub plate: [f32; 2],
    /// the shadow may be traced on the dedicated graphics card (when the GPU preset keeps it on)
    pub card: bool,
    /// the shadow is wanted (an object put on as a glass layer has the glass's)
    pub shadow: bool,
}

// (far: next to no perspective, the parallel edges of an isometric drawing)

struct Node {
    lo: V,
    hi: V,
    /// a leaf: the first triangle and how many; else the second child (the first follows the node) and 0
    at: u32,
    count: u32,
}

struct Tree {
    mesh: Mesh,
    nodes: Vec<Node>,
    order: Vec<u32>,
    /// which triangles have their normals facing into the object (`inward`)
    inward: std::sync::OnceLock<Vec<bool>>,
}


impl Tree {
    fn new(mesh: Mesh) -> Tree {
        let mut tree = Tree { order: (0..mesh.corners.len() as u32).collect(), nodes: Vec::new(), mesh, inward: Default::default() };
        if !tree.order.is_empty() {
            let centres: Vec<V> = tree.mesh.corners.iter().map(|t| mul(add(add(t[0], t[1]), t[2]), 1.0 / 3.0)).collect();
            let n = tree.order.len();
            tree.split(&centres, 0, n, 0);
            // the triangles put in the order of the leaves, so that a leaf's are read one after another
            let order = std::mem::take(&mut tree.order);
            let m = &mut tree.mesh;
            m.corners = order.iter().map(|&i| m.corners[i as usize]).collect();
            m.normals = order.iter().map(|&i| m.normals[i as usize]).collect();
            if !m.part.is_empty() {
                m.part = order.iter().map(|&i| m.part[i as usize]).collect();
            }
            if !m.under.is_empty() {
                m.under = order.iter().map(|&i| m.under[i as usize]).collect();
            }
        }
        tree
    }

    /// The box round triangles `from..to` (of `order`).
    fn bounds(&self, from: usize, to: usize) -> (V, V) {
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for &i in &self.order[from..to] {
            for p in self.mesh.corners[i as usize] {
                lo = [0, 1, 2].map(|k| lo[k].min(p[k]));
                hi = [0, 1, 2].map(|k| hi[k].max(p[k]));
            }
        }
        (lo, hi)
    }

    /// Split where the two halves are cheapest to look through (by the area of their boxes, the surface area heuristic,
    /// over 12 bins along each side of the middles), or in half when no place is better.
    ///
    /// No deeper than the walk's stack holds (a box at the last step down keeps all its triangles): each step down keeps
    /// one box on the stack for later.
    fn split(&mut self, centres: &[V], from: usize, to: usize, depth: usize) {
        let (lo, hi) = self.bounds(from, to);
        let me = self.nodes.len();
        self.nodes.push(Node { lo, hi, at: from as u32, count: (to - from) as u32 });
        let count = to - from;
        if count <= 4 || depth + 2 >= super::kernel::kernel::STACK {
            return;
        }
        let (mut clo, mut chi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for &i in &self.order[from..to] {
            let c = centres[i as usize];
            clo = [0, 1, 2].map(|k| clo[k].min(c[k]));
            chi = [0, 1, 2].map(|k| chi[k].max(c[k]));
        }
        let size = sub(chi, clo);
        let area = |lo: V, hi: V| {
            let e = sub(hi, lo).map(|v| v.max(0.0));
            e[0] * e[1] + e[1] * e[2] + e[2] * e[0]
        };
        const BINS: usize = 12;
        let bin_of = |c: V, axis: usize| (((c[axis] - clo[axis]) / size[axis] * BINS as f32) as usize).min(BINS - 1);
        // (the cost, the side of the box it is split along, the bin the right part starts with)
        let mut best = (f32::MAX, 0usize, 0usize);
        for axis in (0..3).filter(|&a| size[a] > 1e-9) {
            let mut bins = [([f32::MAX; 3], [f32::MIN; 3], 0usize); BINS];
            for &i in &self.order[from..to] {
                let b = &mut bins[bin_of(centres[i as usize], axis)];
                for p in self.mesh.corners[i as usize] {
                    b.0 = [0, 1, 2].map(|k| b.0[k].min(p[k]));
                    b.1 = [0, 1, 2].map(|k| b.1[k].max(p[k]));
                }
                b.2 += 1;
            }
            // the cost of each place between bins: the boxes and counts left of it and right of it
            let mut left = [(0.0f32, 0usize); BINS];
            let (mut l, mut h, mut c) = ([f32::MAX; 3], [f32::MIN; 3], 0);
            for k in 0..BINS - 1 {
                l = [0, 1, 2].map(|j| l[j].min(bins[k].0[j]));
                h = [0, 1, 2].map(|j| h[j].max(bins[k].1[j]));
                c += bins[k].2;
                left[k] = (if c > 0 { area(l, h) } else { 0.0 }, c);
            }
            let (mut l, mut h, mut c) = ([f32::MAX; 3], [f32::MIN; 3], 0);
            for k in (1..BINS).rev() {
                l = [0, 1, 2].map(|j| l[j].min(bins[k].0[j]));
                h = [0, 1, 2].map(|j| h[j].max(bins[k].1[j]));
                c += bins[k].2;
                let (la, lc) = left[k - 1];
                if lc == 0 || c == 0 {
                    continue;
                }
                let cost = la * lc as f32 + area(l, h) * c as f32;
                if cost < best.0 {
                    best = (cost, axis, k);
                }
            }
        }
        let mut half = from;
        if best.0 < f32::MAX {
            let (_, axis, at) = best;
            for j in from..to {
                if bin_of(centres[self.order[j] as usize], axis) < at {
                    self.order.swap(half, j);
                    half += 1;
                }
            }
        }
        if half == from || half == to {
            // (all the middles in one place: any halves do)
            half = (from + to) / 2;
        }
        self.split(centres, from, half, depth + 1);
        self.nodes[me].at = self.nodes.len() as u32;
        self.nodes[me].count = 0;
        self.split(centres, half, to, depth + 1);
    }


}


// ------------------------------------------------------------------------------------------------------------ the studio

/// A soft box: a lit rectangle seen from the object, brightest in its middle. `w` and `h` are its half sides as tangents of
/// the angle, `right` and `up` the way they lie; the light is linear.
struct Lamp {
    dir: V,
    right: V,
    up: V,
    w: f32,
    h: f32,
    rgb: [f32; 3],
}

impl Lamp {
    fn new(dir: V, w: f32, h: f32, rgb: [f32; 3]) -> Lamp {
        let dir = unit(dir);
        let refer = if dir[1].abs() > 0.8 { [0.0, 0.0, -1.0] } else { [0.0, 1.0, 0.0] };
        let right = unit(cross(refer, dir));
        Lamp { dir, right, up: cross(dir, right), w, h, rgb }
    }
}

/// The room the object stands in, as a photographer lights a product: a big soft box at the light, a wide one overhead,
/// two narrow strips behind for the rims, a faint fill from the front; the walls fade from a light ceiling to a dark floor.
struct Studio {
    lamps: Vec<Lamp>,
    /// where the key and top boxes are, for the shadows
    key: V,
    top: V,
}


impl Studio {
    fn new(light: V) -> Studio {
        let top = unit([0.0, 1.0, 0.35]);
        let lamps = vec![
            // the key: a big box where the light is
            Lamp::new(light, 0.62, 0.42, [3.6, 3.5, 3.3]),
            // a wide one over the object
            Lamp::new(top, 1.0, 0.45, [2.2, 2.25, 2.4]),
            // two tall strips behind it, one each side: the bright lines along its edges
            Lamp::new([-0.95, 0.15, -0.3], 0.07, 1.1, [4.6, 4.8, 5.2]),
            Lamp::new([0.95, 0.05, -0.4], 0.05, 1.0, [3.2, 3.1, 3.0]),
            // a faint fill from the front, low
            Lamp::new([-light[0] * 0.6, -0.3, 1.0], 0.9, 0.5, [0.4, 0.42, 0.45]),
        ];
        Studio { lamps, key: light, top }
    }
}

// --------------------------------------------------------------------------------------------------------------- shading

/// One object of a scene: the main one, or one held in it.
struct Obj<'a> {
    tree: Arc<Tree>,
    solid: &'a Solid,
    /// how far the object reaches on the screen (world x and y): left, right, bottom, top
    ext: [f32; 4],
}

struct Scene<'a> {
    /// the main object first, then what it holds
    objects: Vec<Obj<'a>>,
    ground: &'a Ground,
    studio: &'a Studio,
    view: View,
    /// the rows of the matrix that takes the world to the object
    turn: [V; 3],
}


impl Scene<'_> {
    /// The scene as the kernels in `kernel.rs` take it: every object's tree and triangles one after another (their
    /// indices counted from the start of all of them), the objects, the studio's lamps and the ground, sharp and then
    /// blurred (blurred only when something clear will look through to it).
    fn pack(&self) -> Packed {
        use biformis::{v3, v4};
        let clear = clear(&self.objects);
        let (objects, flat) = flatten(&self.objects);
        let n = self.ground.sharp.n;
        let mut ground: Vec<biformis::V4> = self.ground.sharp.pixels.iter().map(|p| v4(p[0], p[1], p[2], p[3])).collect();
        if clear {
            ground.extend(self.ground.soft().pixels.iter().map(|p| v4(p[0], p[1], p[2], p[3])));
        }
        let hue = if clear { self.ground.hue() } else { [1.0; 3] };
        let setup = super::kernel::kernel::Setup { hue: v3(hue[0], hue[1], hue[2]), soft_at: if clear { (n * n) as u32 } else { 0 }, ..setup_of(self.studio, &self.view, self.turn, n, objects.len()) };
        Packed { flat, objects, lamps: lamps_of(self.studio), ground, setup }
    }

    /// The object over a grid of points `step` pixels apart over `x0..x1, y0..y1` (premultiplied sRGB); each point fills
    /// its `step` by `step` square of `out`. On the processor it goes in bands of rows, so that a picture given up
    /// (`given_up`) stops soon. `device`: where to trace it, else as `kernel::device` decides.
    fn pixels(&self, p: &Packed, out: &mut [[f32; 4]], (x0, x1, y0, y1): (usize, usize, usize, usize), step: usize, device: Option<&biformis::Device>, given_up: &dyn Fn() -> bool) {
        use super::kernel::kernel::pixel;
        let n = self.ground.sharp.n;
        let (gx, gy) = (x0 / step * step, y0 / step * step);
        let (cols, rows) = ((x1 - gx).div_ceil(step), (y1 - gy).div_ceil(step));
        // (a pixel's rays: the samples, and some more for what glass bends and mirrors)
        let side = self.view.samples.clamp(1, 3) as u64;
        let device = device.unwrap_or_else(|| super::kernel::device(self.view.card, (cols * rows) as u64 * side * side * 4));
        // (on the processor in four bands: a picture given up stops within a quarter of its time)
        let band = if matches!(device, biformis::Device::Cpu(_)) { rows.div_ceil(4).max(16) } else { rows };
        let mut row = 0;
        while row < rows {
            if given_up() {
                return;
            }
            let count = band.min(rows - row);
            let mut setup = p.setup;
            (setup.x0, setup.y0, setup.cols, setup.step) = (gx as u32, (gy + row * step) as u32, cols as u32, step as u32);
            let got = pixel::run(device, (cols * count) as u32, &p.flat.nodes, &p.flat.tris, &p.flat.shades, &p.objects, &p.ground, &p.lamps, &[setup]);
            for (i, c) in got.into_iter().enumerate() {
                let (x, y) = (gx + (i % cols) * step, gy + (row + i / cols) * step);
                for dy in 0..step.min(n - y) {
                    for dx in 0..step.min(n - x) {
                        out[(y + dy) * n + x + dx] = c;
                    }
                }
            }
            row += count;
        }
    }

    /// How much light from the studio reaches the ground under the object, per colour (1 is all of it), on a grid of points
    /// `step` pixels apart over `x0..x1, y0..y1`; each point fills its `step` by `step` square of `out`.
    /// `device`: where to trace it, else as `kernel::device` decides.
    fn shadow(&self, p: &Packed, out: &mut [[f32; 3]], (x0, x1, y0, y1): (usize, usize, usize, usize), step: usize, rays: u32, device: Option<&biformis::Device>) {
        use super::kernel::kernel::light;
        let n = self.ground.sharp.n;
        let (gx, gy) = (x0 / step * step, y0 / step * step);
        let (cols, rows) = ((x1 - gx).div_ceil(step), (y1 - gy).div_ceil(step));
        let mut setup = p.setup;
        (setup.x0, setup.y0, setup.cols, setup.step, setup.rays) = (gx as u32, gy as u32, cols as u32, step as u32, rays);
        let count = (cols * rows) as u32;
        let device = device.unwrap_or_else(|| super::kernel::device(self.view.card, count as u64 * rays as u64 * 3));
        let got = light::run(device, count, &p.flat.nodes, &p.flat.tris, &p.objects, &[setup]);
        for (i, l) in got.into_iter().enumerate() {
            let (x, y) = (gx + (i % cols) * step, gy + (i / cols) * step);
            for dy in 0..step.min(n - y) {
                for dx in 0..step.min(n - x) {
                    out[(y + dy) * n + x + dx] = l;
                }
            }
        }
    }
}

/// The trees and triangles of a scene's objects as flat lists for the kernels: what turning, lighting and moving the scene
/// does not change.
pub(crate) struct Flat {
    pub nodes: Vec<super::kernel::kernel::Node>,
    pub tris: Vec<super::kernel::kernel::Tri>,
    pub shades: Vec<super::kernel::kernel::Shade>,
}

fn clear(objects: &[Obj]) -> bool {
    objects.iter().any(|o| o.solid.material.clear())
}

fn lamps_of(studio: &Studio) -> Vec<super::kernel::kernel::Lamp> {
    let v = |p: V| biformis::v3(p[0], p[1], p[2]);
    studio.lamps.iter().map(|l| super::kernel::kernel::Lamp { dir: v(l.dir), right: v(l.right), up: v(l.up), w: l.w, h: l.h, rgb: v(l.rgb) }).collect()
}

/// The kernels' `Setup` but for the ground's hue and blurred copy and the grid.
fn setup_of(studio: &Studio, view: &View, turn: [V; 3], n: usize, objects: usize) -> super::kernel::kernel::Setup {
    let v = |p: V| biformis::v3(p[0], p[1], p[2]);
    super::kernel::kernel::Setup {
        turn_x: v(turn[0]),
        turn_y: v(turn[1]),
        turn_z: v(turn[2]),
        key: v(studio.key),
        top: v(studio.top),
        hue: v([1.0; 3]),
        centre_x: view.centre[0],
        centre_y: view.centre[1],
        unit: view.unit,
        k: (EYE - GROUND) / EYE,
        plate_lo: view.plate[0],
        plate_hi: view.plate[1],
        n: n as u32,
        soft_at: 0,
        sharp_at: 0,
        hue_at: u32::MAX,
        samples: view.samples,
        x0: 0,
        y0: 0,
        cols: 1,
        step: 1,
        rays: 0,
        objects: objects as u32,
    }
}

/// The objects of a scene for the kernels, and their trees and triangles one after another (kept for the scenes drawn last:
/// they are megabytes, and the same while an object is turned).
fn flatten(objects: &[Obj]) -> (Vec<super::kernel::kernel::Object>, Arc<Flat>) {
    use super::kernel::kernel::{Node, Object, Shade, Tri, CRYSTAL, GLASS, JELLY, METAL, PLASTIC};
    use biformis::{v3, v4};
    let v = |p: V| v3(p[0], p[1], p[2]);
    let (mut out, mut first_node, mut first_tri) = (Vec::new(), 0u32, 0u32);
    let mut starts = Vec::new();
    for ob in objects {
        let s = ob.solid;
        // light through glass is only a little dimmed, and takes its colour (clear glass less)
        let c = s.colour.map(to_linear);
        let pass = match s.material {
            Material::Crystal => c.map(|c| 0.7 + 0.25 * c),
            m if m.clear() => c.map(|c| 0.35 + 0.5 * c),
            _ => [0.0; 3],
        };
        let material = match s.material {
            Material::Glass => GLASS,
            Material::Plastic => PLASTIC,
            Material::Metal => METAL,
            Material::Jelly => JELLY,
            Material::Crystal => CRYSTAL,
        };
        out.push(Object {
            root: if ob.tree.nodes.is_empty() { u32::MAX } else { first_node },
            material,
            cube: (s.form == super::Form::Cube) as u32,
            pass: v(pass),
            colour: v(s.colour),
            size: v(s.size),
            ext: v4(ob.ext[0], ob.ext[1], ob.ext[2], ob.ext[3]),
            light: s.light,
            bevel: s.bevel,
            ior: s.ior,
            dispersion: s.dispersion,
            rough: s.rough,
            density: s.density,
            haze: s.haze,
            wet: !s.drops.is_empty() as u32,
        });
        starts.push((first_node, first_tri));
        first_node += ob.tree.nodes.len() as u32;
        first_tri += ob.tree.mesh.corners.len() as u32;
    }
    // (the trees are held with the lists, so that an address in the key stays its own)
    type Kept = (u64, Vec<Arc<Tree>>, Arc<Flat>);
    static KEPT: Mutex<Vec<Kept>> = Mutex::new(Vec::new());
    let mut h = DefaultHasher::new();
    for ob in objects {
        (Arc::as_ptr(&ob.tree) as usize, ob.solid.colour.map(f32::to_bits)).hash(&mut h);
        ob.solid.parts.iter().for_each(|p| p.colour.map(f32::to_bits).hash(&mut h));
    }
    let key = h.finish();
    if let Some((_, _, flat)) = KEPT.lock().unwrap().iter().find(|k| k.0 == key) {
        return (out, flat.clone());
    }
    let mut flat = Flat { nodes: Vec::with_capacity(first_node as usize), tris: Vec::with_capacity(first_tri as usize), shades: Vec::with_capacity(first_tri as usize) };
    for (ob, (first_node, first_tri)) in objects.iter().zip(starts) {
        let (t, s) = (&ob.tree, ob.solid);
        flat.nodes.extend(t.nodes.iter().map(|nd| Node { lo: v(nd.lo), hi: v(nd.hi), at: nd.at + if nd.count == 0 { first_node } else { first_tri }, count: nd.count }));
        let m = &t.mesh;
        flat.tris.extend(m.corners.iter().map(|c| Tri { a: v(c[0]), b: v(c[1]), c: v(c[2]) }));
        flat.shades.extend(m.normals.iter().enumerate().map(|(i, nm)| {
            // the colour of the part the triangle belongs to
            // (a drop's is the glass's; what it needs to know is how the surface under it faces)
            let colour = match m.part.get(i) {
                Some(&mesh::WET) => m.under[i],
                Some(&k) if k > 0 => s.parts.get(k as usize - 1).map_or(s.colour, |p| p.colour),
                _ => s.colour,
            };
            Shade { na: v(nm[0]), nb: v(nm[1]), nc: v(nm[2]), colour: v(colour), wet: (m.part.get(i) == Some(&mesh::WET)) as u32 as f32 }
        }));
    }
    let flat = Arc::new(flat);
    let mut kept = KEPT.lock().unwrap();
    if kept.len() >= 12 {
        kept.remove(0);
    }
    kept.push((key, objects.iter().map(|o| o.tree.clone()).collect(), flat.clone()));
    (out, flat)
}

/// The scene as flat lists for the kernels (`Scene::pack`).
struct Packed {
    flat: Arc<Flat>,
    objects: Vec<super::kernel::kernel::Object>,
    lamps: Vec<super::kernel::kernel::Lamp>,
    ground: Vec<biformis::V4>,
    setup: super::kernel::kernel::Setup,
}


impl Tree {
    /// Which triangles have their normals facing into the object: a form or a model may be built either way, face by face.
    /// From just over a face that looks outwards, a ray along its normal goes through the surface an even number of times.
    fn inward(&self) -> &[bool] {
        self.inward.get_or_init(|| {
            let m = &self.mesh;
            m.corners.iter().zip(&m.normals).map(|(c, n)| {
                let flat = unit(cross(sub(c[1], c[0]), sub(c[2], c[0])));
                let d = if mesh::dot(flat, add(add(n[0], n[1]), n[2])) < 0.0 { mul(flat, -1.0) } else { flat };
                // (a little off the normal, so as not to run along the edges of a regular form)
                let aim = unit(add(d, [0.0131, 0.0077, -0.0103]));
                let o = add(mul(add(add(c[0], c[1]), c[2]), 1.0 / 3.0), mul(d, 1e-4));
                self.crossings(o, aim) % 2 == 1
            }).collect()
        })
    }

    /// How many times the ray goes through the surface.
    fn crossings(&self, o: V, d: V) -> usize {
        let (mut kept, mut times) = (vec![0usize], 0);
        while let Some(i) = kept.pop() {
            let Some(node) = self.nodes.get(i) else { continue };
            let (mut near, mut far) = (0.0f32, f32::MAX);
            for k in 0..3 {
                let inv = 1.0 / if d[k].abs() < 1e-9 { 1e-9 } else { d[k] };
                let (a, b) = ((node.lo[k] - 1e-6 - o[k]) * inv, (node.hi[k] + 1e-6 - o[k]) * inv);
                (near, far) = (near.max(a.min(b)), far.min(a.max(b)));
            }
            if near > far {
                continue;
            }
            if node.count == 0 {
                kept.extend([i + 1, node.at as usize]);
                continue;
            }
            for c in &self.mesh.corners[node.at as usize..(node.at + node.count) as usize] {
                let (e1, e2) = (sub(c[1], c[0]), sub(c[2], c[0]));
                let p = cross(d, e2);
                let det = mesh::dot(e1, p);
                if det.abs() < 1e-14 {
                    continue;
                }
                let s = sub(o, c[0]);
                let q = cross(s, e1);
                let (u, v, t) = (mesh::dot(s, p) / det, mesh::dot(d, q) / det, mesh::dot(e2, q) / det);
                times += (u >= 0.0 && v >= 0.0 && u + v <= 1.0 && t > 0.0) as usize;
            }
        }
        times
    }

    /// This tree and `b`'s under one new box, both meshes facing outwards: what `self` is built for stays (the object under
    /// the drops, while more are sprayed on it).
    fn with(&self, b: Tree) -> Tree {
        let (Some(ra), Some(rb)) = (self.nodes.first(), b.nodes.first()) else { return b };
        let (tris, first_b) = (self.mesh.corners.len(), 1 + self.nodes.len() as u32);
        let mut nodes = vec![Node { lo: [0, 1, 2].map(|k| ra.lo[k].min(rb.lo[k])), hi: [0, 1, 2].map(|k| ra.hi[k].max(rb.hi[k])), at: first_b, count: 0 }];
        nodes.extend(self.nodes.iter().map(|n| Node { lo: n.lo, hi: n.hi, at: if n.count == 0 { n.at + 1 } else { n.at }, count: n.count }));
        nodes.extend(b.nodes.iter().map(|n| Node { lo: n.lo, hi: n.hi, at: if n.count == 0 { n.at + first_b } else { n.at + tris as u32 }, count: n.count }));
        let m = &self.mesh;
        let mut part = if m.part.is_empty() { vec![0; tris] } else { m.part.clone() };
        part.extend(&b.mesh.part);
        let mesh = Mesh {
            corners: m.corners.iter().chain(&b.mesh.corners).copied().collect(),
            normals: m.normals.iter().zip(self.inward()).map(|(n, flip)| if *flip { n.map(|v| mul(v, -1.0)) } else { *n }).chain(b.mesh.normals.iter().copied()).collect(),
            part,
            under: vec![[0.0; 3]; tris].into_iter().chain(b.mesh.under.iter().copied()).collect(),
        };
        Tree { mesh, nodes, order: Vec::new(), inward: Default::default() }
    }
}

/// The object with the drops of water on it. (The last few only: each touch of the spray makes another.)
fn tree_of(s: &Solid) -> Arc<Tree> {
    let base = dry_tree(s);
    if s.drops.is_empty() {
        return base;
    }
    type Kept = (usize, Vec<[f32; 7]>, Arc<Tree>, Arc<Tree>);
    static KEPT: Mutex<Vec<Kept>> = Mutex::new(Vec::new());
    let mut kept = KEPT.lock().unwrap();
    if let Some(k) = kept.iter().find(|k| k.0 == Arc::as_ptr(&base) as usize && k.1 == s.drops) {
        return k.3.clone();
    }
    let tree = Arc::new(base.with(Tree::new(mesh::drops(&s.drops))));
    if kept.len() >= 6 {
        kept.remove(0);
    }
    kept.push((Arc::as_ptr(&base) as usize, s.drops.clone(), base, tree.clone()));
    tree
}

/// Where the object (without what lies on it) is under pixels of the picture `view` is of: the place on its surface and the
/// way that faces, both in the object's own space.
pub fn touch(solid: &Solid, view: &View, pixels: &[[f32; 2]]) -> Vec<Option<[V; 2]>> {
    use super::kernel::kernel::nearest;
    use biformis::v3;
    let dry = Solid { drops: Vec::new(), inside: Vec::new(), ..solid.clone() };
    let turn = rotation(&dry);
    let list = [Obj { tree: dry_tree(&dry), solid: &dry, ext: [0.0; 4] }];
    let (objects, flat) = flatten(&list);
    let own = |v: V| { let d = |r: V| mesh::dot(r, v); [d(turn[0]), d(turn[1]), d(turn[2])] };
    let eye = own([0.0, 0.0, EYE]);
    pixels
        .iter()
        .map(|p| {
            let d = own(unit([(p[0] - view.centre[0]) / view.unit, (view.centre[1] - p[1]) / view.unit, -EYE]));
            let h = nearest(&flat.nodes, &flat.tris, &objects, 1, v3(eye[0], eye[1], eye[2]), v3(d[0], d[1], d[2]))?;
            let n = list[0].tree.mesh.normals[h.tri as usize];
            let n = unit(add(add(mul(n[0], 1.0 - h.u - h.v), mul(n[1], h.u)), mul(n[2], h.v)));
            Some([add(eye, mul(d, h.t)), if mesh::dot(n, d) > 0.0 { mul(n, -1.0) } else { n }])
        })
        .collect()
}

/// The triangles of an object and the tree over them, kept for the objects drawn last (turning and lighting them does not
/// change their shape). Without its drops of water.
fn dry_tree(s: &Solid) -> Arc<Tree> {
    static KEPT: Mutex<Vec<(u64, Arc<Tree>)>> = Mutex::new(Vec::new());
    let mut h = DefaultHasher::new();
    (s.form as u8, s.depth.to_bits(), s.bevel.to_bits(), s.count, s.merge.to_bits(), s.seed).hash(&mut h);
    s.size.map(f32::to_bits).hash(&mut h);
    (s.at.map(f32::to_bits), s.scale.to_bits(), s.spin.map(f32::to_bits)).hash(&mut h);
    for p in &s.parts {
        (p.form as u8, p.size.map(f32::to_bits), p.at.map(f32::to_bits), p.bevel.to_bits()).hash(&mut h);
    }
    for r in &s.rings {
        r.len().hash(&mut h);
        r.iter().for_each(|p| p.map(f32::to_bits).hash(&mut h));
    }
    s.points.iter().for_each(|p| p.map(f32::to_bits).hash(&mut h));
    s.faces.hash(&mut h);
    let key = h.finish();
    let mut kept = KEPT.lock().unwrap();
    if let Some((_, t)) = kept.iter().find(|k| k.0 == key) {
        return t.clone();
    }
    let tree = Arc::new(Tree::new(mesh::build(s)));
    // (enough for a scene: a jar and what is in it)
    if kept.len() >= 32 {
        kept.remove(0);
    }
    kept.push((key, tree.clone()));
    tree
}

fn studio_for(light: f32) -> Arc<Studio> {
    static KEPT: Mutex<Option<(u32, Arc<Studio>)>> = Mutex::new(None);
    let mut kept = KEPT.lock().unwrap();
    if let Some((k, s)) = kept.as_ref() {
        if *k == light.to_bits() {
            return s.clone();
        }
    }
    let a = light.to_radians();
    let s = Arc::new(Studio::new(unit([a.cos(), a.sin(), 0.9])));
    *kept = Some((light.to_bits(), s.clone()));
    s
}

fn rotation(s: &Solid) -> [V; 3] {
    let (t, p, r) = (s.turn.to_radians(), s.tilt.to_radians(), s.roll.to_radians());
    // the object's axes as the world sees them: rolled about z, then turned about y, then tipped about x
    let spin = |v: V| {
        let v = [v[0] * r.cos() - v[1] * r.sin(), v[0] * r.sin() + v[1] * r.cos(), v[2]];
        let v = [v[0] * t.cos() + v[2] * t.sin(), v[1], -v[0] * t.sin() + v[2] * t.cos()];
        [v[0], v[1] * p.cos() - v[2] * p.sin(), v[1] * p.sin() + v[2] * p.cos()]
    };
    [spin([1.0, 0.0, 0.0]), spin([0.0, 1.0, 0.0]), spin([0.0, 0.0, 1.0])]
}

/// The main object and what it holds, each with how far it reaches on the screen.
fn objects_of(solid: &Solid) -> Vec<Obj<'_>> {
    let turn = rotation(solid);
    std::iter::once(solid)
        .chain(solid.inside.iter())
        .map(|s| {
            let tree = tree_of(s);
            let mut e = [f32::MAX, f32::MIN, f32::MAX, f32::MIN];
            for p in tree.mesh.corners.iter().flatten() {
                let w = [0, 1].map(|k| turn[0][k] * p[0] + turn[1][k] * p[1] + turn[2][k] * p[2]);
                e = [e[0].min(w[0]), e[1].max(w[0]), e[2].min(w[1]), e[3].max(w[1])];
            }
            Obj { tree, solid: s, ext: e }
        })
        .collect()
}

/// Which pixels of a picture `n` wide an object is traced over, and how finely.
struct Grid {
    /// the pixels the object can reach: its ball, seen with the eye's perspective
    x: (usize, usize),
    y: (usize, usize),
    /// ... and its shadow, further than the object, down and away from the light
    sx: (usize, usize),
    sy: (usize, usize),
    /// the pixels between two points of the object and of the shadow, the rays of a point of the shadow toward each light
    step: usize,
    sstep: usize,
    rays: u32,
    /// how far the shadow is smoothed (a few rays a pixel are grainy, and it was worked out on a coarser grid)
    r: usize,
}

fn grid(objects: &[Obj], view: &View, n: usize) -> Option<Grid> {
    let reach = view.unit * EYE / (EYE - 1.1) * 1.1;
    let span = |c: f32, r: f32| (((c - r).floor().max(0.0)) as usize, ((c + r).ceil().max(0.0) as usize).min(n));
    let (x, y) = (span(view.centre[0], reach), span(view.centre[1], reach));
    if x.0 >= x.1 || y.0 >= y.1 {
        return None;
    }
    let far = reach * 1.45;
    let rough = view.samples == 0;
    // (a rough picture of clear glass, slow to trace, is worked out on a coarser grid still)
    let glassy = objects.iter().any(|o| o.solid.material == Material::Crystal);
    let sstep = if rough && glassy { 8 } else if rough || n >= 256 { 4 } else { 2 };
    Some(Grid {
        x,
        y,
        sx: span(view.centre[0], far),
        sy: span(view.centre[1], far),
        step: if !rough { 1 } else if glassy { 4 } else { 2 },
        sstep,
        rays: if rough { 3 } else if view.samples == 1 { 12 } else { 32 },
        r: (n as f32 / 60.0).ceil().max(sstep as f32 * 1.5) as usize,
    })
}

/// How strong the coloured edge is (the edge is the glass's: matte and metal things get only a hint of it), and how many
/// pixels the colours of the shadow part.
fn edge_of(solid: &Solid, n: usize) -> (f32, usize) {
    (solid.fringe * if solid.material.clear() { 1.0 } else { 0.35 }, ((n as f32 / 110.0) * solid.fringe).round().max(0.0) as usize)
}

/// A grid of points the kernels are run over: the first pixel, how many points across and down, the pixels between two.
#[derive(Clone, Copy)]
pub(crate) struct Points {
    pub x: u32,
    pub y: u32,
    pub cols: u32,
    pub rows: u32,
    pub step: u32,
}

/// `render` written down for the card (`iconrender::gpu` runs it between its own passes).
pub(crate) struct Plan {
    pub flat: Arc<Flat>,
    pub objects: Vec<super::kernel::kernel::Object>,
    pub lamps: Vec<super::kernel::kernel::Lamp>,
    /// without where the ground is, and without a grid
    pub setup: super::kernel::kernel::Setup,
    pub object: Points,
    /// the shadow's points and rays, how far it is smoothed and its colours part (None: not wanted)
    pub shadow: Option<(Points, u32, u32, u32)>,
    /// how strong the coloured edge is (0: none)
    pub fringe: f32,
    /// the ground is looked at blurred too, and its hue
    pub clear: bool,
}

/// How far the ground is blurred (three boxes of this radius).
pub(crate) fn soft_radius(n: usize) -> usize {
    (n / 28).max(1)
}

/// What the card has to do for the object in a picture `n` wide; None: it is out of the picture.
pub(crate) fn plan(solid: &Solid, view: &View, n: usize) -> Option<Plan> {
    let objects = objects_of(solid);
    let g = grid(&objects, view, n)?;
    let studio = studio_for(solid.light);
    let clear = clear(&objects);
    let (list, flat) = flatten(&objects);
    let points = |x: (usize, usize), y: (usize, usize), step: usize| {
        let (gx, gy) = (x.0 / step * step, y.0 / step * step);
        Points { x: gx as u32, y: gy as u32, cols: (x.1 - gx).div_ceil(step) as u32, rows: (y.1 - gy).div_ceil(step) as u32, step: step as u32 }
    };
    let (edge, part) = if view.samples == 0 { (0.0, 0) } else { edge_of(solid, n) };
    Some(Plan {
        setup: setup_of(&studio, view, rotation(solid), n, list.len()),
        flat,
        objects: list,
        lamps: lamps_of(&studio),
        object: points(g.x, g.y, g.step),
        shadow: view.shadow.then(|| (points(g.sx, g.sy, g.sstep), g.rays, g.r as u32, part as u32)),
        fringe: edge,
        clear,
    })
}

/// The object alone (premultiplied, its alpha the part of each pixel it covers) as it looks in front of `ground`, and the
/// shadow it casts on that ground.
pub fn render(solid: &Solid, ground: &Ground, view: &View) -> Shot {
    let n = ground.sharp.n;
    let studio = studio_for(solid.light);
    let scene = Scene { objects: objects_of(solid), ground, studio: &studio, view: *view, turn: rotation(solid) };
    let mut image = Image::new(n);
    let mut shadow = vec![[1.0f32; 3]; n * n];
    let Some(g) = grid(&scene.objects, view, n) else { return Shot { image, shadow, cut: false } };
    let ((x0, x1), (y0, y1), (sx0, sx1), (sy0, sy1)) = (g.x, g.y, g.sx, g.sy);
    let rough = view.samples == 0;
    let begun = stops();
    let stoppable = STOPPABLE.with(|s| s.get());
    let given_up = || stoppable && !rough && stops() != begun;
    let packed = scene.pack();
    scene.pixels(&packed, &mut image.pixels, (x0, x1, y0, y1), g.step, None, &given_up);
    if view.shadow && !given_up() {
        scene.shadow(&packed, &mut shadow, (sx0, sx1, sy0, sy1), g.sstep, g.rays, None);
    }
    let r = g.r as isize;
    // (a running sum along each line: the same box as adding up the 2r+1 pixels round each one, in a fraction of the time)
    for pass in 0..if view.shadow { 4 } else { 0 } {
        let copy = shadow.clone();
        let rows = pass % 2 == 0;
        let (lines, (a0, a1)) = if rows { ((sy0, sy1), (sx0, sx1)) } else { ((sx0, sx1), (sy0, sy1)) };
        let out = Shared(shadow.as_mut_ptr());
        each_line(lines.0..lines.1, (a1 - a0) * (lines.1 - lines.0), |line| {
            let at = |j: isize| if rows { line * n + j as usize } else { j as usize * n + line };
            let (mut sum, mut count) = ([0.0f32; 3], 0.0f32);
            let first = a0 as isize;
            for j in (first - r).max(0)..(first + r + 1).min(n as isize) {
                let p = copy[at(j)];
                sum = [sum[0] + p[0], sum[1] + p[1], sum[2] + p[2]];
                count += 1.0;
            }
            for x in a0..a1 {
                // SAFETY: each line writes its own pixels only
                unsafe { out.put(at(x as isize), sum.map(|v| v / count)) };
                let (gone, come) = (x as isize - r, x as isize + r + 1);
                if gone >= 0 {
                    let p = copy[at(gone)];
                    sum = [sum[0] - p[0], sum[1] - p[1], sum[2] - p[2]];
                    count -= 1.0;
                }
                if come < n as isize {
                    let p = copy[at(come)];
                    sum = [sum[0] + p[0], sum[1] + p[1], sum[2] + p[2]];
                    count += 1.0;
                }
            }
        });
    }
    if !rough {
        let (edge, off) = edge_of(solid, n);
        fringe(&mut image, edge, (x0, x1, y0, y1));
        // the shadow parts a little, red one way and blue the other, as the glass's shadows do
        let off = if view.shadow { off as isize } else { 0 };
        if off > 0 {
            let copy = shadow.clone();
            for y in sy0..sy1 {
                for x in sx0..sx1 {
                    let at = |dx: isize| copy[((y as isize + dx).clamp(0, n as isize - 1) as usize) * n + (x as isize + dx).clamp(0, n as isize - 1) as usize];
                    shadow[y * n + x] = [at(-off)[0], copy[y * n + x][1], at(off)[2]];
                }
            }
        }
    }
    Shot { image, shadow, cut: given_up() }
}

/// The coloured edge of the desktop's glass along the inside of the object's outline: red to one side, blue to the other,
/// a little light between.
fn fringe(img: &mut Image, amount: f32, (x0, x1, y0, y1): (usize, usize, usize, usize)) {
    if amount <= 0.0 {
        return;
    }
    let n = img.n;
    let alpha: Vec<f32> = img.pixels.iter().map(|p| p[3]).collect();
    // a pixel near the edge is one whose neighbourhood is part empty
    let r = (n as f32 / 70.0).max(1.0) as isize;
    let mut soft = alpha.clone();
    for pass in 0..2 {
        let copy = soft.clone();
        let out = Shared(soft.as_mut_ptr());
        each_line(y0..y1, (x1 - x0) * (y1 - y0), |y| {
            for x in x0..x1 {
                let mut sum = 0.0;
                for k in -r..=r {
                    let (xx, yy) = if pass == 0 { (x as isize + k, y as isize) } else { (x as isize, y as isize + k) };
                    if xx >= 0 && yy >= 0 && (xx as usize) < n && (yy as usize) < n {
                        sum += copy[yy as usize * n + xx as usize];
                    }
                }
                // SAFETY: each row writes its own pixels only
                unsafe { out.put(y * n + x, sum / (2 * r + 1) as f32) };
            }
        });
    }
    let band = |x: isize, y: isize| -> f32 {
        if x < 0 || y < 0 || x as usize >= n || y as usize >= n {
            return 0.0;
        }
        let i = y as usize * n + x as usize;
        ((alpha[i] - soft[i]) * 2.6).clamp(0.0, 1.0)
    };
    let off = (n as f32 / 128.0).max(1.0).round() as isize;
    let out = Shared(img.pixels.as_mut_ptr());
    each_line(y0..y1, (x1 - x0) * (y1 - y0), |y| {
        for x in x0..x1 {
            let i = y * n + x;
            let a = alpha[i];
            if a <= 0.0 {
                continue;
            }
            let (xi, yi) = (x as isize, y as isize);
            let (red, blue, mid) = (band(xi - off, yi - off), band(xi + off, yi + off), band(xi, yi));
            if red + blue + mid <= 0.0 {
                continue;
            }
            let add = [red * 1.0 + blue * 0.16 + mid * 0.3, red * 0.2 + blue * 0.58 + mid * 0.3, red * 0.36 + blue * 1.0 + mid * 0.3];
            // SAFETY: each row changes its own pixels only (and reads only `alpha` and `soft`)
            let p = unsafe { out.at(i) };
            for c in 0..3 {
                p[c] = (p[c] * (1.0 - 0.25 * amount * (red + blue).min(1.0)) + add[c] * amount * 1.1 * a).min(a);
            }
        }
    });
}

/// A picture that threads write disjoint pixels of.
#[derive(Clone, Copy)]
struct Shared<T>(*mut T);
unsafe impl<T: Send> Send for Shared<T> {}
unsafe impl<T: Send> Sync for Shared<T> {}

impl<T> Shared<T> {
    /// SAFETY: `i` is in the picture and no other thread writes or reads it meanwhile.
    unsafe fn put(&self, i: usize, v: T) {
        unsafe { *self.0.add(i) = v };
    }

    /// SAFETY: as `put`.
    #[allow(clippy::mut_from_ref)]
    unsafe fn at(&self, i: usize) -> &mut T {
        unsafe { &mut *self.0.add(i) }
    }
}

/// `f` for every line of `lines`, on the cores the editor lets the passes over a picture take (see
/// `iconrender::wide_threads`), `pixels` being how many the pass works on.
fn each_line(lines: std::ops::Range<usize>, pixels: usize, f: impl Fn(usize) + Sync) {
    let threads = crate::iconrender::wide_threads(pixels);
    if threads <= 1 {
        lines.for_each(f);
        return;
    }
    let next = std::sync::atomic::AtomicUsize::new(lines.start);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| loop {
                let y = next.fetch_add(4, std::sync::atomic::Ordering::Relaxed);
                if y >= lines.end {
                    break;
                }
                (y..(y + 4).min(lines.end)).for_each(&f);
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solid::Form;

    fn ground(n: usize) -> Ground {
        // stripes, for the glass to bend
        let mut img = Image::new(n);
        for (i, p) in img.pixels.iter_mut().enumerate() {
            let stripe = (i / n) / (n / 8) % 2 == 0;
            *p = if stripe { [0.9, 0.3, 0.35, 1.0] } else { [0.2, 0.25, 0.4, 1.0] };
        }
        Ground::new(&img)
    }

    fn scene<'a>(solid: &'a Solid, ground: &'a Ground, studio: &'a Studio, samples: u32) -> Scene<'a> {
        let n = ground.sharp.n as f32;
        let view = View { centre: [n / 2.0, n / 2.0], unit: n * 0.35, samples, plate: [0.0, n], card: false, shadow: true };
        Scene { objects: objects_of(solid), ground, studio, view, turn: rotation(solid) }
    }

    fn solids() -> Vec<(&'static str, Solid)> {
        let ball = Solid { colour: [0.1, 0.9, 0.2], at: [0.3, 0.0, 0.0], ..Solid::held(Form::Sphere) };
        let crystal = Solid { material: Material::Crystal, colour: [0.9, 0.5, 0.3], ..Solid::of(Form::Cube) };
        vec![
            ("plastic cube", Solid { material: Material::Plastic, colour: [0.2, 0.5, 0.9], ..Solid::of(Form::Cube) }),
            ("metal sphere", Solid { material: Material::Metal, colour: [0.9, 0.7, 0.3], ..Solid::of(Form::Sphere) }),
            ("glass cylinder", Solid { material: Material::Glass, colour: [0.3, 0.8, 0.9], dispersion: 0.5, ..Solid::of(Form::Cylinder) }),
            ("jelly cube", Solid { material: Material::Jelly, colour: [0.9, 0.3, 0.6], ..Solid::of(Form::Cube) }),
            ("clear jar with a ball", Solid { inside: vec![ball], ..crystal.clone() }),
            ("rainbow clear sphere", Solid { dispersion: 0.8, density: 0.4, ..Solid { form: Form::Sphere, ..crystal.clone() } }),
            ("ice", Solid { haze: 0.6, rough: 0.3, ..crystal }),
        ]
    }



    /// Every material, a clear jar with a ball in it, ice and a rainbow, roughly and carefully: the cards draw what the
    /// processor draws but for a few pixels on the edges of triangles (a ray that grazes one may meet it or not).
    #[test]
    fn every_card_draws_what_the_processor_draws() {
        let n = 96;
        let g = ground(n);
        let cards: Vec<biformis::Device> = biformis::Device::gpus().into_iter().filter(|d| matches!(d, biformis::Device::Gpu(g) if !g.software())).collect();
        for (name, solid) in solids() {
            let studio = studio_for(solid.light);
            for samples in [0, 2] {
                let scene = scene(&solid, &g, &studio, samples);
                let packed = scene.pack();
                let mut want = vec![[0.0f32; 4]; n * n];
                scene.pixels(&packed, &mut want, (0, n, 0, n), 1, Some(&biformis::Device::cpu()), &|| false);
                assert!(want.iter().filter(|p| p[3] > 0.5).count() > 500, "{name} is drawn");
                for d in &cards {
                    let mut got = vec![[0.0f32; 4]; n * n];
                    scene.pixels(&packed, &mut got, (0, n, 0, n), 1, Some(d), &|| false);
                    let off = want.iter().zip(&got).filter(|(a, b)| (0..4).any(|c| (a[c] - b[c]).abs() > 2.0 / 255.0)).count();
                    assert!(off * 200 < n * n, "{name}, samples {samples}, {}: {off} pixels differ", d.name());
                }
            }
        }
    }

    /// How long the pixels take on the processor and on the dedicated card, three calls in a row:
    /// `cargo test --release -p memrium-core --lib solid::trace::tests::timings -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn timings() {
        for n in [256, 512] {
            let g = ground(n);
            for (name, solid) in solids() {
                let studio = studio_for(solid.light);
                let scene = scene(&solid, &g, &studio, 2);
                let packed = scene.pack();
                let mut new = vec![[0.0f32; 4]; n * n];
                let devices = [biformis::Device::cpu()].into_iter().chain(biformis::Device::dedicated()).chain(biformis::Device::both()).collect::<Vec<_>>();
                let mut line = format!("{n} {name}:");
                for d in &devices {
                    d.wait_ready(&super::super::kernel::kernel::pixel::KERNEL, std::time::Duration::from_secs(60));
                    scene.pixels(&packed, &mut new, (0, n, 0, n), 1, Some(d), &|| false);
                    let t = std::time::Instant::now();
                    for _ in 0..3 {
                        scene.pixels(&packed, &mut new, (0, n, 0, n), 1, Some(d), &|| false);
                    }
                    line += &format!(" {:.1} ms", t.elapsed().as_secs_f64() * 1e3 / 3.0);
                    if let biformis::Device::Both(_, g) = d {
                        line += &format!(" (card {:.0} %)", *g.share.lock().unwrap() * 100.0);
                    }
                }
                eprintln!("{line}");
            }
        }
    }

    /// All the scenes six times over, as a sheet of icons calls them, on the processor, the card and both (which learns
    /// as it goes): `cargo test --release -p memrium-core --lib solid::trace::tests::rounds -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn rounds() {
        let n = 512;
        let g = ground(n);
        let scenes: Vec<_> = solids().into_iter().map(|(_, solid)| (solid.light, solid)).collect();
        let devices = [biformis::Device::cpu()].into_iter().chain(biformis::Device::dedicated()).chain(biformis::Device::both()).collect::<Vec<_>>();
        for d in &devices {
            d.wait_ready(&super::super::kernel::kernel::pixel::KERNEL, std::time::Duration::from_secs(60));
            let mut out = vec![[0.0f32; 4]; n * n];
            let built: Vec<_> = scenes.iter().map(|(light, solid)| (studio_for(*light), solid)).collect();
            let mut total = std::time::Duration::ZERO;
            for round in 0..6 {
                for (studio, solid) in &built {
                    let scene = scene(solid, &g, studio, 2);
                    let packed = scene.pack();
                    let t = std::time::Instant::now();
                    scene.pixels(&packed, &mut out, (0, n, 0, n), 1, Some(d), &|| false);
                    if round > 0 {
                        total += t.elapsed();
                    }
                }
            }
            eprintln!("{}: {:.0} ms a round", d.name(), total.as_secs_f64() * 1e3 / 5.0);
        }
    }

    /// The shadow of a tinted glass jar with a ball in it: there, coloured by the glass, and the same on every real card
    /// as on the processor (the one kernel in `kernel.rs`).
    #[test]
    fn the_shadow_is_the_same_on_the_processor_and_every_card() {
        let n = 256;
        let mut img = Image::new(n);
        for p in img.pixels.iter_mut() {
            *p = [0.8, 0.7, 0.6, 1.0];
        }
        let ground = Ground::new(&img);
        let ball = Solid { colour: [0.1, 0.9, 0.2], at: [0.3, 0.0, 0.0], ..Solid::held(Form::Sphere) };
        let solid = Solid { material: Material::Crystal, colour: [0.9, 0.5, 0.3], inside: vec![ball], ..Solid::of(Form::Cube) };
        let studio = studio_for(solid.light);
        let scene = scene(&solid, &ground, &studio, 2);
        let packed = scene.pack();
        let (area, step, rays) = ((20, 236, 30, 250), 2, 12);
        let mut want = vec![[1.0f32; 3]; n * n];
        scene.shadow(&packed, &mut want, area, step, rays, Some(&biformis::Device::cpu()));
        let shaded = want.iter().filter(|p| p[0] < 0.95).count();
        assert!(shaded > 2000, "there is a shadow: {shaded}");
        // (the glass lets the light through in its own colour: red more than blue)
        assert!(want.iter().any(|p| p[0] > p[2] + 0.05 && p[0] < 0.95), "coloured by the glass");
        // (glass lets most of the light through: its shadow is light, a little deeper where the ball is too)
        let darkest = want.iter().map(|p| p[0] + p[1] + p[2]).fold(3.0, f32::min);
        assert!(darkest > 1.5 && darkest < 2.8, "a glass's shadow is light: {darkest}");
        for d in biformis::Device::gpus().into_iter().filter(|d| matches!(d, biformis::Device::Gpu(g) if !g.software())) {
            let mut got = vec![[1.0f32; 3]; n * n];
            scene.shadow(&packed, &mut got, area, step, rays, Some(&d));
            let off = want.iter().zip(&got).filter(|(a, b)| (0..3).any(|c| (a[c] - b[c]).abs() > 0.02)).count();
            assert!(off * 1000 < n * n, "{}: {off} pixels differ", d.name());
        }
    }

    /// Glass under drops is one body with them: all of it must face outwards, whichever way a form was built, and a dry
    /// spot of a wet object looks as it did dry.
    #[test]
    fn a_wet_object_faces_outwards_and_stays_itself_between_the_drops() {
        for form in Form::BUILT_IN {
            let dry = Solid { material: Material::Crystal, rough: 0.0, dispersion: 0.0, ..Solid::of(form) };
            let view = View { centre: [64.0; 2], unit: 55.0, samples: 1, plate: [0.0, 128.0], card: false, shadow: false };
            let spots = touch(&dry, &view, &[[64.0, 90.0], [100.0, 64.0], [64.0, 64.0]]);
            let mut wet = dry.clone();
            for [at, up] in spots.into_iter().flatten() {
                assert!(wet.wet(at, up, 0.03));
            }
            assert!(!wet.drops.is_empty(), "{form:?} is touched");
            let tree = tree_of(&wet);
            let wrong = tree.inward().iter().filter(|i| **i).count();
            // (a drop's underside is in the glass, and is not counted out of it)
            let under = tree.mesh.part.iter().filter(|p| **p == mesh::WET).count();
            assert!(wrong <= under + tree.mesh.corners.len() / 200, "{form:?}: {wrong} of {} face in", tree.mesh.corners.len());
            let mut img = Image::new(128);
            img.pixels.fill([0.5, 0.6, 0.7, 1.0]);
            let shot = |s: &Solid| render(s, &Ground::new(&img), &view).image.pixels;
            let (a, b) = (shot(&dry), shot(&wet));
            let changed = a.iter().zip(&b).filter(|(a, b)| (0..4).any(|c| (a[c] - b[c]).abs() > 0.06)).count();
            assert!(changed < 128 * 128 / 6, "{form:?}: {changed} pixels are not as they were");
        }
    }
}
