//! The ray tracer, drawing objects in the manner of the desktop's flat icons rather than as photographs: faces in clean
//! colours, lighter towards the light, a soft gloss and a light rim; glass as the flat glass layers are, a frosted window
//! onto the plate and the layers under the object, filled with its own colour. The object casts real soft shadows on that
//! ground, and has the red and blue edge of the desktop's glass.

use super::mesh::{self, add, cross, dot, mul, sub, unit, Mesh, V};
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
}

fn to_linear(v: f32) -> f32 {
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

fn to_srgb(v: f32) -> f32 {
    let v = v.max(0.0);
    if v <= 0.0031308 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }
}

/// sRGB (0 .. 1) to OKLab, and back: the space the drawn faces are coloured in, where lighter and darker keep the hue.
fn oklab(c: [f32; 3]) -> [f32; 3] {
    let [r, g, b] = c.map(to_linear);
    let l = (0.412_221_47 * r + 0.536_332_54 * g + 0.051_445_99 * b).cbrt();
    let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
    let s = (0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b).cbrt();
    [0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s, 1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s, 0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s]
}

fn from_oklab(c: [f32; 3]) -> [f32; 3] {
    let l = (c[0] + 0.396_337_78 * c[1] + 0.215_803_76 * c[2]).powi(3);
    let m = (c[0] - 0.105_561_346 * c[1] - 0.063_854_17 * c[2]).powi(3);
    let s = (c[0] - 0.089_484_18 * c[1] - 1.291_485_5 * c[2]).powi(3);
    [4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_94 * s, -1.268_438 * l + 2.609_757_4 * m - 0.341_319_38 * s, -0.004_196_086_3 * l - 0.703_418_6 * m + 1.707_614_7 * s].map(|v| to_srgb(v.clamp(0.0, 1.0)))
}

/// A colour moved in lightness, chroma (times) and hue (degrees), in OKLab.
fn shift(lab: [f32; 3], dl: f32, chroma: f32, hue: f32) -> [f32; 3] {
    let (c, h) = (lab[1].hypot(lab[2]) * chroma, lab[2].atan2(lab[1]) + hue.to_radians());
    [lab[0] + dl, c * h.cos(), c * h.sin()]
}

/// The faces of a drawn object, as the icons paint a box: (lightness, chroma, hue) against the object's colour at the top
/// and at the bottom of the face. The colour is the lit side's, at its top.
const LID: [[f32; 3]; 2] = [[0.093, 0.745, 10.7], [0.012, 0.995, 5.0]];
const LIT: [[f32; 3]; 2] = [[0.0, 1.0, 0.0], [-0.097, 1.088, -2.5]];
const SHADE: [[f32; 3]; 2] = [[-0.108, 1.09, -3.5], [-0.249, 1.099, -8.8]];
/// where on the object (from its top, as a part of its height) the lid's paint runs, and the sides'
/// where the lines along the edges are, by how much the rounding faces the viewer: the lid's front edges, its back edge,
/// the upright edge
static EDGE: [f32; 6] = [0.62, 0.74, 0.62, 0.5, 0.55, 0.7];
const LID_SPAN: [f32; 2] = [0.0, 0.51];
const SIDE_SPAN: [f32; 2] = [0.255, 1.0];

fn smooth(lo: f32, hi: f32, x: f32) -> f32 {
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A number in 0 .. 1 that looks random, from a few others.
fn noise(a: u32, b: u32, c: u32) -> f32 {
    let mut h = a.wrapping_mul(0x9E3779B1) ^ b.wrapping_mul(0x85EBCA77) ^ c.wrapping_mul(0xC2B2AE3D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A2D39);
    h ^= h >> 15;
    (h >> 8) as f32 / (1 << 24) as f32
}

/// The picture behind the object in linear light, sharp and blurred (for the rough materials).
pub struct Ground {
    sharp: Image,
    soft: OnceLock<Image>,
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
        Ground { sharp: Image { n: picture.n, pixels }, soft: OnceLock::new() }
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
}

// (far: next to no perspective, the parallel edges of an isometric drawing)
const EYE: f32 = 200.0;
const GROUND: f32 = -1.25;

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
}

struct Hit {
    t: f32,
    tri: usize,
    u: f32,
    v: f32,
}

impl Tree {
    fn new(mesh: Mesh) -> Tree {
        let mut tree = Tree { order: (0..mesh.corners.len() as u32).collect(), nodes: Vec::new(), mesh };
        if !tree.order.is_empty() {
            let n = tree.order.len();
            tree.split(0, n);
        }
        tree
    }

    fn split(&mut self, from: usize, to: usize) {
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for &i in &self.order[from..to] {
            for p in self.mesh.corners[i as usize] {
                lo = [0, 1, 2].map(|k| lo[k].min(p[k]));
                hi = [0, 1, 2].map(|k| hi[k].max(p[k]));
            }
        }
        let me = self.nodes.len();
        self.nodes.push(Node { lo, hi, at: from as u32, count: (to - from) as u32 });
        if to - from <= 4 {
            return;
        }
        let size = sub(hi, lo);
        let axis = (0..3).max_by(|&a, &b| size[a].total_cmp(&size[b])).unwrap_or(0);
        let corners = &self.mesh.corners;
        let mid = |i: u32| corners[i as usize].iter().map(|p| p[axis]).sum::<f32>();
        let half = (from + to) / 2;
        self.order[from..to].select_nth_unstable_by(half - from, |&a, &b| mid(a).total_cmp(&mid(b)));
        self.split(from, half);
        self.nodes[me].at = self.nodes.len() as u32;
        self.nodes[me].count = 0;
        self.split(half, to);
    }

    fn hit(&self, o: V, d: V) -> Option<Hit> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv = d.map(|v| 1.0 / if v.abs() < 1e-9 { 1e-9 } else { v });
        let mut best: Option<Hit> = None;
        let mut far = f32::MAX;
        let mut stack = [0u32; 64];
        let mut top = 1;
        while top > 0 {
            top -= 1;
            let i = stack[top] as usize;
            let node = &self.nodes[i];
            let (mut t0, mut t1) = (0.0f32, far);
            for k in 0..3 {
                let (a, b) = ((node.lo[k] - o[k]) * inv[k], (node.hi[k] - o[k]) * inv[k]);
                t0 = t0.max(a.min(b));
                t1 = t1.min(a.max(b) + 1e-5);
            }
            if t0 > t1 {
                continue;
            }
            if node.count == 0 {
                stack[top] = node.at;
                stack[top + 1] = i as u32 + 1;
                top += 2;
                continue;
            }
            for &tri in &self.order[node.at as usize..(node.at + node.count) as usize] {
                let [a, b, c] = self.mesh.corners[tri as usize];
                let (e1, e2) = (sub(b, a), sub(c, a));
                let p = cross(d, e2);
                let det = dot(e1, p);
                if det.abs() < 1e-10 {
                    continue;
                }
                let s = sub(o, a);
                let u = dot(s, p) / det;
                if !(-1e-5..=1.00001).contains(&u) {
                    continue;
                }
                let q = cross(s, e1);
                let v = dot(d, q) / det;
                if v < -1e-5 || u + v > 1.00001 {
                    continue;
                }
                let t = dot(e2, q) / det;
                if t > 2e-4 && t < far {
                    far = t;
                    best = Some(Hit { t, tri: tri as usize, u, v });
                }
            }
        }
        best
    }

    /// The smoothed normal at a hit, turned to face the ray.
    fn normal(&self, h: &Hit, d: V) -> V {
        let [a, b, c] = self.mesh.normals[h.tri];
        let n = unit(add(add(mul(a, 1.0 - h.u - h.v), mul(b, h.u)), mul(c, h.v)));
        let [p, q, r] = self.mesh.corners[h.tri];
        let flat = unit(cross(sub(q, p), sub(r, p)));
        let flat = if dot(flat, d) > 0.0 { mul(flat, -1.0) } else { flat };
        let n = if dot(n, flat) < 0.0 { mul(n, -1.0) } else { n };
        // (a smoothed normal must not look away from the ray where the surface itself does not)
        if dot(n, d) < -0.02 { n } else { flat }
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
    /// the light falling on a surface facing each way (latitude and longitude), for the matte materials
    irradiance: Vec<[f32; 3]>,
    /// where the key and top boxes are, for the shadows
    key: V,
    top: V,
}

const IRR_W: usize = 32;
const IRR_H: usize = 16;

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
        let mut s = Studio { lamps, irradiance: Vec::new(), key: light, top };
        // the cosine-weighted light over each half of the sphere, from a spread of directions
        let dirs: Vec<V> = (0..900).map(|i| {
            let y = 1.0 - 2.0 * (i as f32 + 0.5) / 900.0;
            let r = (1.0 - y * y).sqrt();
            let a = i as f32 * 2.399_963;
            [r * a.cos(), y, r * a.sin()]
        }).collect();
        let seen: Vec<[f32; 3]> = dirs.iter().map(|d| s.radiance(*d, 0.35)).collect();
        s.irradiance = (0..IRR_W * IRR_H).map(|i| {
            let n = Self::dir_of(i % IRR_W, i / IRR_W);
            let mut sum = [0.0f32; 3];
            for (d, l) in dirs.iter().zip(&seen) {
                let c = dot(*d, n);
                if c > 0.0 {
                    sum = [sum[0] + l[0] * c, sum[1] + l[1] * c, sum[2] + l[2] * c];
                }
            }
            sum.map(|v| v * 2.0 / dirs.len() as f32 * 2.0)
        }).collect();
        s
    }

    fn dir_of(x: usize, y: usize) -> V {
        let (lon, lat) = ((x as f32 + 0.5) / IRR_W as f32 * std::f32::consts::TAU, (y as f32 + 0.5) / IRR_H as f32 * std::f32::consts::PI);
        [lat.sin() * lon.cos(), lat.cos(), lat.sin() * lon.sin()]
    }

    /// What is seen along `d` (in the world). A rough surface sees the boxes larger and dimmer.
    fn radiance(&self, d: V, rough: f32) -> [f32; 3] {
        let y = d[1];
        let (ceiling, horizon, floor) = ([0.62, 0.65, 0.71], [0.33, 0.33, 0.35], [0.07, 0.07, 0.08]);
        let mut c = if y >= 0.0 {
            let t = y.powf(0.6);
            [0, 1, 2].map(|i| horizon[i] + (ceiling[i] - horizon[i]) * t)
        } else {
            let t = (-y).powf(0.45);
            [0, 1, 2].map(|i| horizon[i] + (floor[i] - horizon[i]) * t)
        };
        let soft = 0.03 + rough * rough * 0.9;
        for l in &self.lamps {
            let a = dot(d, l.dir);
            if a <= 0.05 {
                continue;
            }
            let (u, v) = (dot(d, l.right) / a, dot(d, l.up) / a);
            // the distance out of the rectangle, softened at its edge
            let out = (u.abs() - l.w).max(v.abs() - l.h);
            let inside = 1.0 - smooth(-soft, soft, out);
            if inside <= 0.0 {
                continue;
            }
            // brightest in the middle, as a diffuser is
            let middle = 1.0 - 0.45 * ((u / (l.w + soft)).powi(2) + (v / (l.h + soft)).powi(2)).min(1.0);
            let keep = l.w * l.h / ((l.w + soft * 0.8) * (l.h + soft * 0.8));
            let k = inside * middle * keep;
            c = [c[0] + l.rgb[0] * k, c[1] + l.rgb[1] * k, c[2] + l.rgb[2] * k];
        }
        c
    }
}

// --------------------------------------------------------------------------------------------------------------- shading

struct Scene<'a> {
    tree: &'a Tree,
    solid: &'a Solid,
    /// the object's colour in linear light
    colour: [f32; 3],
    ground: &'a Ground,
    studio: &'a Studio,
    view: View,
    /// the rows of the matrix that takes the world to the object
    turn: [V; 3],
    /// how far the object reaches on the screen (world x and y): left, right, bottom, top
    ext: [f32; 4],
}

impl Scene<'_> {
    fn to_object(&self, v: V) -> V {
        [dot(self.turn[0], v), dot(self.turn[1], v), dot(self.turn[2], v)]
    }
    fn to_world(&self, v: V) -> V {
        add(add(mul(self.turn[0], v[0]), mul(self.turn[1], v[1])), mul(self.turn[2], v[2]))
    }

    /// What lies at `o` along `d` (both in the object's space) once the ray is out of the object.
    fn beyond(&self, o: V, d: V, rough: f32) -> [f32; 3] {
        let (o, d) = (self.to_world(o), self.to_world(d));
        let room = self.studio.radiance(d, rough);
        if d[2] > -0.05 {
            return room;
        }
        let t = (GROUND - o[2]) / d[2];
        let (x, y) = (o[0] + d[0] * t, o[1] + d[1] * t);
        // (the same pixel as the eye sees there: a ray that goes straight through lands where it started)
        let k = self.view.unit * EYE / (EYE - GROUND);
        let [lo, hi] = self.view.plate;
        let px = (self.view.centre[0] + x * k).clamp(lo, hi - 1.0);
        let py = (self.view.centre[1] - y * k).clamp(lo, hi - 1.0);
        let img = if rough > 0.02 { self.ground.soft() } else { &self.ground.sharp };
        let mut p = sample(img, px, py);
        if rough > 0.02 && rough < 0.5 {
            let s = sample(&self.ground.sharp, px, py);
            let m = (rough / 0.5).sqrt();
            p = std::array::from_fn(|i| s[i] + (p[i] - s[i]) * m);
        }
        // (grazing rays fade into the room, so that there is no hard line between the two)
        let w = (-d[2] / 0.45).clamp(0.0, 1.0);
        [0, 1, 2].map(|i| room[i] + (p[i] + room[i] * (1.0 - p[3]) - room[i]) * w)
    }

    /// The colour seen along a ray (in the object's space, linear light), if it meets the object. Drawn as the desktop's
    /// flat icons are, not as a photograph: clean faces in the object's colour, lighter towards the light and deeper away
    /// from it, one soft gloss, a light rim along the edge; glass is a frosted, tinted window onto the plate.
    fn shade(&self, o: V, d: V, _salt: u32) -> Option<[f32; 3]> {
        let h = self.tree.hit(o, d)?;
        let s = self.solid;
        let n = self.tree.normal(&h, d);
        let at = add(o, mul(d, h.t));
        let facing = (-dot(n, d)).clamp(0.0, 1.0);
        // the light, the normal and the eye in the world, where "up" and "towards the light" mean what they look like
        let nw = self.to_world(n);
        // (the light of the drawing: from the side and above more than from the front, so that the sides differ)
        let key = { let a = s.light.to_radians(); unit([a.cos(), a.sin() * 0.55 + 0.15, 0.4]) };
        let eye = self.to_world(mul(d, -1.0));
        let half = unit(add(key, eye));
        let col = match self.tree.mesh.part.get(h.tri) {
            Some(&k) if k > 0 => s.parts.get(k as usize - 1).map_or(s.colour, |p| p.colour),
            _ => s.colour,
        };
        let mix = |a: [f32; 3], b: [f32; 3], t: f32| [0, 1, 2].map(|c| a[c] + (b[c] - a[c]) * t);
        let white = [1.0; 3];
        // how a face turns to the light, wrapped round so that the side away from it is shaded, not black; faces looking up
        // are a little lighter, as the boxes and records of the icons have their tops lit
        let turn = (dot(nw, key) * 0.5 + 0.5 + nw[1].max(0.0) * 0.22).clamp(0.0, 1.0);
        // and every face deepens towards the bottom, as a drawn one does
        let low = smooth(0.75, -0.75, self.to_world(at)[1]);
        let raw = smooth(0.05, 0.92, turn);
        // (mostly on the shaded side: the lit one stays clean)
        let low = low * (1.0 - raw * 0.75);
        let tone = (raw + 0.15 - 0.45 * low).clamp(0.0, 1.0);
        // a tightly rounded edge catches the light as a bright line, as the edges of the drawn boxes do: how sharply the
        // surface turns across the triangle hit (a narrow bevel turns fast, a ball slowly)
        let crease = {
            let (c, m) = (&self.tree.mesh.corners[h.tri], &self.tree.mesh.normals[h.tri]);
            let mut k = 0.0f32;
            for (a, b) in [(0, 1), (1, 2), (2, 0)] {
                let far = sub(c[a], c[b]);
                k = k.max(dot(m[a], m[b]).clamp(-1.0, 1.0).acos() / dot(far, far).sqrt().max(1e-4));
            }
            smooth(5.0, 14.0, k)
        };
        let line = crease * smooth(-0.1, 0.6, dot(nw, unit(add(key, [0.0, 1.2, 0.6]))));
        let edge = smooth(0.45, 0.97, 1.0 - facing);
        // the rim catches the light on the side facing it
        let rim = edge * (0.45 + 0.55 * (nw[0] * key[0] + nw[1] * key[1]).max(0.0) / (key[0].hypot(key[1]) + 1e-3));
        let gloss = |sharp: f32| smooth(1.0 - 0.14 / sharp, 1.0 - 0.02 / sharp, dot(nw, half));
        let srgb = match s.material {
            Material::Plastic => {
                // painted as the icons paint: three faces (the lid, the side in the light, the side away from it), each
                // with its own run of colour from its top to its bottom, blended by the way the surface faces
                let w = self.to_world(at);
                let [l, r, b, t] = self.ext;
                let down = ((t - w[1]) / (t - b).max(1e-4)).clamp(0.0, 1.0);
                let across = ((w[0] - l) / (r - l).max(1e-4)).clamp(0.0, 1.0);
                let lab = oklab(col);
                let paint = |face: &[[f32; 3]; 2], span: [f32; 2]| {
                    let k = ((down - span[0]) / (span[1] - span[0])).clamp(0.0, 1.0);
                    let d = [0, 1, 2].map(|i| face[0][i] + (face[1][i] - face[0][i]) * k);
                    shift(lab, d[0], d[1], d[2])
                };
                let a2 = s.light.to_radians();
                let side = smooth(-0.45, 0.25, nw[0] * a2.cos() + nw[1] * a2.sin());
                // (the lid's paint runs over the upper half of its rounded edges, as the drawn lid's stroke covers them, and
                // over the rounding behind it)
                let up = smooth(-0.25, 0.0, nw[1]).max(smooth(0.45, 0.2, nw[2]) * smooth(0.0, 0.3, nw[1]));
                let lerp = |a: [f32; 3], b: [f32; 3], t: f32| [0, 1, 2].map(|i| a[i] + (b[i] - a[i]) * t);
                let mut c = from_oklab(lerp(lerp(paint(&SHADE, SIDE_SPAN), paint(&LIT, SIDE_SPAN), side), paint(&LID, LID_SPAN), up));
                // a gloss over the lid, from its far corner on the side away from the light
                let gx = if a2.cos() >= 0.0 { 0.35 } else { 0.65 };
                let gy = LID_SPAN[1] * 0.25;
                let reach = (((across - gx) / 0.6).powi(2) + ((down - gy) / (LID_SPAN[1] * 0.6)).powi(2)).sqrt();
                // (only on the flat of the lid, and short of its rim by a band, as the drawn gloss stops at the lid's outline)
                let inset = if s.form == super::Form::Cube {
                    let r = s.bevel.clamp(0.0, 1.0) * 0.45 * s.size.iter().fold(f32::MAX, |a, b| a.min(*b)) / 0.62;
                    smooth(0.0, r * 1.2, (s.size[0] - at[0].abs()).min(s.size[2] - at[2].abs()) - r)
                } else {
                    1.0
                };
                c = mix(c, white, 0.55 * (1.0 - reach).max(0.0) * smooth(0.97, 0.995, n[1]) * inset);
                // light along the rounded edges: the lid's front edges brightest, its back edge on the side of the light
                // less, the upright edge towards the viewer a warm line; none at the bottom
                let own_up = n[1];
                let front = smooth(EDGE[0], EDGE[1], nw[2]);
                let back = smooth(EDGE[2], EDGE[3], nw[2]) * smooth(-0.05, 0.2, nw[0] * a2.cos().signum());
                let lid_edge = smooth(0.15, 0.35, own_up) * (0.8 * front + 0.5 * back);
                let upright = (1.0 - smooth(0.12, 0.3, own_up.abs())) * smooth(EDGE[4], EDGE[5], nw[2]);
                c = mix(c, white, crease * lid_edge);
                mix(c, [1.0, 0.894, 0.722], crease * upright * 0.45)
            }
            Material::Metal => {
                // a drawn metal: bands of a bright sky, a dark horizon and a lighter floor in the reflection
                let r = sub(mul(nw, 2.0 * dot(eye, nw)), eye);
                let sky = mix(col, white, 0.55);
                let horizon = col.map(|c| c * 0.32);
                let floor = mix(col.map(|c| c * 0.85), white, 0.1);
                let soft = 0.06 + s.rough * 0.3;
                let up = smooth(0.05 - soft, 0.12 + soft, r[1]);
                let down = smooth(-0.02 + soft, -0.35 - soft, r[1]);
                let mut c = mix(mix(horizon, floor, down), sky, up);
                c = c.map(|v| v * (0.85 + 0.15 * tone));
                c = mix(c, white, gloss(2.5 + (1.0 - s.rough) * 3.0) * 0.8);
                c = mix(c, white, rim * 0.3);
                mix(c, white, line * 0.8)
            }
            Material::Glass | Material::Jelly => {
                let jelly = s.material == Material::Jelly;
                // what is behind, a little moved at the curves and frosted, as the flat glass shows it; the colours part a
                // little where it bends
                let frost = if jelly { 0.55 } else { 0.18 } + s.rough * 0.4;
                let bend = (s.ior - 1.0) * 0.9;
                let part = s.dispersion * 0.12;
                let seen = [0usize, 1, 2].map(|c| {
                    let k = bend * (1.0 + part * (1.0 - c as f32));
                    let through = unit(add(d, mul(n, -k * (1.0 - facing * 0.6))));
                    self.beyond(at, through, frost)[c]
                }).map(to_srgb);
                // the glass's own colour: it tints what is seen, and glows a little of itself
                let body = if jelly { 0.55 } else { 0.25 } + s.density * 0.4;
                let tinted = [0, 1, 2].map(|c| seen[c] * (1.0 - body + body * col[c]));
                // filled with its own colour as a flat glass layer is, so that it stays light on a dark plate: frosted milk
                // for clear glass, more of the colour for jelly
                let fill = if jelly { 0.62 } else { 0.34 } + s.density * 0.2;
                let mut c = mix(tinted, mix(col, white, 0.12), fill * (0.75 + 0.25 * tone));
                // lit from above as the flat glass is: a soft white sheen over the upper faces, deeper below
                c = mix(c, white, (smooth(0.55, 1.0, turn) * 0.16).max(0.0));
                c = c.map(|v| v * (0.86 + 0.14 * tone));
                // and a rainbow over its curve, as a hologram has
                let k = (s.dispersion * 0.35).min(0.35);
                if k > 0.0 {
                    let hue = (facing * 1.4 + nw[0] * 0.45 + nw[1] * 0.3 + 4.0).fract();
                    let h = [0.0, 2.0 / 3.0, 1.0 / 3.0].map(|shift: f32| (((hue + shift).fract() * 6.0 - 3.0).abs() - 1.0).clamp(0.0, 1.0));
                    c = mix(c, mix(c, h, 0.6), k * (0.4 + 0.6 * edge));
                }
                c = mix(c, white, gloss(1.6) * 0.5);
                c = mix(c, white, line * 0.7);
                mix(c, white, rim * 0.75)
            }
        };
        Some(srgb.map(|v| to_linear(v.clamp(0.0, 1.0))))
    }

    /// How much light from the studio reaches the ground at world point `g`, per colour (1 is all of it).
    fn ground_light(&self, g: V, salt: u32, rays: u32) -> [f32; 3] {
        let see_through = matches!(self.solid.material, Material::Glass | Material::Jelly);
        // light through glass is only a little dimmed, and takes its colour
        let pass = if see_through { self.colour.map(|c| 0.35 + 0.5 * c) } else { [0.0; 3] };
        let o = self.to_object(g);
        let mut through = [0.0f32; 3];
        let mut weight = 0.0;
        // the two big boxes, and the open sky over the plate (what makes a contact shadow)
        for (dir, spread, w) in [(self.studio.key, 0.38, 0.4), (self.studio.top, 0.5, 0.3), ([0.0, 0.0, 1.0], 0.9, 0.3)] {
            let side = unit(cross(dir, if dir[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] }));
            let up = cross(side, dir);
            for i in 0..rays {
                // (an even spread of rays, turned by another angle at every point: no steps, and the grain is blurred away)
                let r = ((i as f32 + noise(salt, 3, 5)) / rays as f32).sqrt() * spread;
                let a = i as f32 * 2.399_963 + noise(salt, 0, 9) * std::f32::consts::TAU;
                let d = unit(add(dir, add(mul(side, r * a.cos()), mul(up, r * a.sin()))));
                let hit = self.tree.hit(o, self.to_object(d)).is_some();
                let got = if hit { pass } else { [1.0; 3] };
                through = [through[0] + got[0] * w, through[1] + got[1] * w, through[2] + got[2] * w];
                weight += w;
            }
        }
        through.map(|v| v / weight)
    }
}

fn sample(img: &Image, x: f32, y: f32) -> [f32; 4] {
    let n = img.n;
    let (x, y) = (x.clamp(0.0, (n - 1) as f32), y.clamp(0.0, (n - 1) as f32));
    let (x0, y0, fx, fy) = (x as usize, y as usize, x.fract(), y.fract());
    let at = |dx: usize, dy: usize| img.pixels[(y0 + dy).min(n - 1) * n + (x0 + dx).min(n - 1)];
    let (a, b, c, d) = (at(0, 0), at(1, 0), at(0, 1), at(1, 1));
    std::array::from_fn(|i| {
        let top = a[i] + (b[i] - a[i]) * fx;
        top + (c[i] + (d[i] - c[i]) * fx - top) * fy
    })
}

/// The triangles of an object and the tree over them, kept for the objects drawn last (turning and lighting them does not
/// change their shape).
fn tree_of(s: &Solid) -> Arc<Tree> {
    static KEPT: Mutex<Vec<(u64, Arc<Tree>)>> = Mutex::new(Vec::new());
    let mut h = DefaultHasher::new();
    (s.form as u8, s.depth.to_bits(), s.bevel.to_bits(), s.count, s.merge.to_bits(), s.seed).hash(&mut h);
    s.size.map(f32::to_bits).hash(&mut h);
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
    if kept.len() >= 8 {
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

/// Work through rows `y0..y1` of an `n` wide picture on every thread, `step` rows at a time.
fn each_row<T: Send>(out: &mut [T], n: usize, y0: usize, y1: usize, step: usize, work: impl Fn(usize, &mut [T]) + Sync) {
    let rows: Mutex<Vec<(usize, &mut [T])>> = Mutex::new(out.chunks_mut(n * step).enumerate().map(|(i, r)| (i * step, r)).filter(|(y, _)| y + step > y0 && *y < y1).collect());
    let threads = std::thread::available_parallelism().map_or(4, |p| p.get());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let Some((y, row)) = rows.lock().unwrap().pop() else { break };
                work(y, row);
            });
        }
    });
}

/// The object alone (premultiplied, its alpha the part of each pixel it covers) as it looks in front of `ground`, and the
/// shadow it casts on that ground.
pub fn render(solid: &Solid, ground: &Ground, view: &View) -> Shot {
    let n = ground.sharp.n;
    let tree = tree_of(solid);
    let studio = studio_for(solid.light);
    let colour = solid.colour.map(to_linear);
    let mut scene = Scene { tree: &tree, solid, colour, ground, studio: &studio, view: *view, turn: rotation(solid), ext: [0.0; 4] };
    scene.ext = {
        let mut e = [f32::MAX, f32::MIN, f32::MAX, f32::MIN];
        for t in &tree.mesh.corners {
            for p in t {
                let w = scene.to_world(*p);
                e = [e[0].min(w[0]), e[1].max(w[0]), e[2].min(w[1]), e[3].max(w[1])];
            }
        }
        e
    };
    // the box the object can reach: its ball, seen with the eye's perspective
    let reach = view.unit * EYE / (EYE - 1.1) * 1.1;
    let span = |c: f32, r: f32| (((c - r).floor().max(0.0)) as usize, ((c + r).ceil().max(0.0) as usize).min(n));
    let ((x0, x1), (y0, y1)) = (span(view.centre[0], reach), span(view.centre[1], reach));
    let mut image = Image::new(n);
    let mut shadow = vec![[1.0f32; 3]; n * n];
    if x0 >= x1 || y0 >= y1 {
        return Shot { image, shadow };
    }
    let rough = view.samples == 0;
    let side = view.samples.clamp(1, 3);
    let step = if rough { 2 } else { 1 };
    let eye = [0.0, 0.0, EYE];
    let pixel = |x: usize, y: usize| -> [f32; 4] {
        let mut sum = [0.0f32; 4];
        for sy in 0..side {
            for sx in 0..side {
                let salt = (y * n + x) as u32 * 9 + sy * 3 + sx;
                // a jittered spot in each part of the pixel: smooth edges with no pattern
                let jitter = |k: u32, j: u32| (k as f32 + if rough { 0.5 } else { noise(salt, j, 11) }) / side as f32;
                let (px, py) = if rough { (x as f32 + 1.0, y as f32 + 1.0) } else { (x as f32 + jitter(sx, 1), y as f32 + jitter(sy, 2)) };
                let (wx, wy) = ((px - view.centre[0]) / view.unit, (view.centre[1] - py) / view.unit);
                let d = unit(sub([wx, wy, 0.0], eye));
                if let Some(c) = scene.shade(scene.to_object(eye), scene.to_object(d), salt) {
                    let c = c.map(to_srgb);
                    sum = [sum[0] + c[0].clamp(0.0, 1.0), sum[1] + c[1].clamp(0.0, 1.0), sum[2] + c[2].clamp(0.0, 1.0), sum[3] + 1.0];
                }
            }
        }
        sum.map(|v| v / (side * side) as f32)
    };
    each_row(&mut image.pixels, n, y0, y1, step, |y, row| {
        for x in (x0 / step * step..x1).step_by(step) {
            let p = pixel(x, y);
            for dy in 0..row.len() / n {
                for dx in 0..step.min(n - x) {
                    row[dy * n + x + dx] = p;
                }
            }
        }
    });
    // the shadow reaches further than the object, down and away from the light
    let far = reach * 1.45;
    let ((sx0, sx1), (sy0, sy1)) = (span(view.centre[0], far), span(view.centre[1], far));
    let rays = if rough { 3 } else { 32 };
    let k = (EYE - GROUND) / EYE;
    let sstep = if rough { 4 } else if n >= 256 { 4 } else { 2 };
    each_row(&mut shadow, n, sy0, sy1, sstep, |y, row| {
        for x in (sx0 / sstep * sstep..sx1).step_by(sstep) {
            let g = [(x as f32 + 0.5 - view.centre[0]) / view.unit * k, (view.centre[1] - y as f32 - 0.5) / view.unit * k, GROUND];
            let got = scene.ground_light(g, (y * n + x) as u32, rays);
            for dy in 0..row.len() / n {
                for dx in 0..sstep.min(n - x) {
                    row[dy * n + x + dx] = got;
                }
            }
        }
    });
    // (a few rays a pixel are grainy, and the shadow was worked out on a coarser grid: smoothed)
    let r = (n as f32 / 60.0).ceil().max(sstep as f32 * 1.5) as isize;
    for pass in 0..4 {
        let (along, across) = if pass % 2 == 0 { (1isize, n as isize) } else { (n as isize, 1isize) };
        let copy = shadow.clone();
        for y in sy0..sy1 {
            for x in sx0..sx1 {
                let i = (y * n + x) as isize;
                let mut sum = [0.0f32; 3];
                let mut count = 0.0;
                for k in -r..=r {
                    let (xx, yy) = if pass % 2 == 0 { (x as isize + k, y as isize) } else { (x as isize, y as isize + k) };
                    if xx < 0 || yy < 0 || xx >= n as isize || yy >= n as isize {
                        continue;
                    }
                    let p = copy[(i + k * along) as usize];
                    sum = [sum[0] + p[0], sum[1] + p[1], sum[2] + p[2]];
                    count += 1.0;
                }
                let _ = across;
                shadow[i as usize] = sum.map(|v| v / count);
            }
        }
    }
    if !rough {
        // (the edge is the glass's: matte and metal things get only a hint of it)
        let edge = if matches!(solid.material, Material::Glass | Material::Jelly) { 1.0 } else { 0.35 };
        fringe(&mut image, solid.fringe * edge, (x0, x1, y0, y1));
        // the shadow parts a little, red one way and blue the other, as the glass's shadows do
        let off = ((n as f32 / 110.0) * solid.fringe).round() as isize;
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
    Shot { image, shadow }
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
        for y in y0..y1 {
            for x in x0..x1 {
                let mut sum = 0.0;
                for k in -r..=r {
                    let (xx, yy) = if pass == 0 { (x as isize + k, y as isize) } else { (x as isize, y as isize + k) };
                    if xx >= 0 && yy >= 0 && (xx as usize) < n && (yy as usize) < n {
                        sum += copy[yy as usize * n + xx as usize];
                    }
                }
                soft[y * n + x] = sum / (2 * r + 1) as f32;
            }
        }
    }
    let band = |x: isize, y: isize| -> f32 {
        if x < 0 || y < 0 || x as usize >= n || y as usize >= n {
            return 0.0;
        }
        let i = y as usize * n + x as usize;
        ((alpha[i] - soft[i]) * 2.6).clamp(0.0, 1.0)
    };
    let off = (n as f32 / 128.0).max(1.0).round() as isize;
    for y in y0..y1 {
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
            let p = &mut img.pixels[i];
            for c in 0..3 {
                p[c] = (p[c] * (1.0 - 0.25 * amount * (red + blue).min(1.0)) + add[c] * amount * 1.1 * a).min(a);
            }
        }
    }
}
