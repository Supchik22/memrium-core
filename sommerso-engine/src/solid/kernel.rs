//! The tracer's two kernels, in plain Rust (Biformis): `pixel` draws the object (its faces, metal, the drawn glass and
//! clear glass traced through its bounces) and `light` its soft shadow on the ground. The processor runs them on all its
//! cores, and the dedicated graphics card runs the same code, translated to WGSL while the crate builds.
//!
//! The scene comes as flat lists: the boxes of every object's tree and its triangles one after another, the objects with
//! what the shading needs of them, the ground (sharp, then blurred), the studio's lamps and one `Setup`.

use biformis::Device;
use std::sync::OnceLock;

#[biformis::module]
pub mod kernel {
    use biformis::{v3, v4, V3, V4};

    /// the boxes the walk keeps for later: one a step down, so the tree is built no deeper (on the card the stack lies in
    /// each thread's own slow memory, and a smaller one is much quicker: 48 in place of 64 boxes and their distances
    /// made glass on the card ~1.6× as fast)
    pub const STACK: usize = 48;
    /// the eye's distance (far: next to no perspective, the parallel edges of an isometric drawing)
    pub const EYE: f32 = 200.0;
    /// the height of the ground in the world
    pub const GROUND: f32 = -1.25;
    /// how many surfaces a ray goes through in clear glass before what is left of it is taken from what lies beyond
    pub const BOUNCES: u32 = 10;
    /// how many clear objects a ray can be inside at once (a liquid in a jar in a jar)
    pub const NESTED: usize = 8;
    pub const LAMPS: usize = 5;

    /// the materials (`Material` in `mod.rs`)
    pub const GLASS: u32 = 0;
    pub const PLASTIC: u32 = 1;
    pub const METAL: u32 = 2;
    pub const JELLY: u32 = 3;
    pub const CRYSTAL: u32 = 4;

    /// The faces of a drawn object, as the icons paint a box: (lightness, chroma, hue) against the object's colour at the
    /// top and at the bottom of the face. The colour is the lit side's, at its top.
    const LID: [[f32; 3]; 2] = [[0.093, 0.745, 10.7], [0.012, 0.995, 5.0]];
    const LIT: [[f32; 3]; 2] = [[0.0, 1.0, 0.0], [-0.097, 1.088, -2.5]];
    const SHADE: [[f32; 3]; 2] = [[-0.108, 1.09, -3.5], [-0.249, 1.099, -8.8]];
    /// where the lines along the edges are, by how much the rounding faces the viewer: the lid's front edges, its back
    /// edge, the upright edge
    const EDGE: [f32; 6] = [0.62, 0.74, 0.62, 0.5, 0.55, 0.7];
    /// where on the object (from its top, as a part of its height) the lid's paint runs, and the sides'
    const LID_SPAN: [f32; 2] = [0.0, 0.51];
    const SIDE_SPAN: [f32; 2] = [0.255, 1.0];

    /// A box of the tree: a leaf holds `count` triangles from `at`; else `count` is 0, the first child is the next node
    /// and `at` is the second. Every index counts from the start of all the scene's nodes and triangles.
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    #[repr(C)]
    pub struct Node {
        pub lo: V3,
        pub hi: V3,
        pub at: u32,
        pub count: u32,
    }

    /// A triangle's corners: all that the walk through the tree reads, kept small.
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    #[repr(C)]
    pub struct Tri {
        pub a: V3,
        pub b: V3,
        pub c: V3,
    }

    /// What the shading needs of a triangle besides its corners: the smoothed normals there, and the colour of the part
    /// it belongs to (sRGB).
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    #[repr(C)]
    pub struct Shade {
        pub na: V3,
        pub nb: V3,
        pub nc: V3,
        pub colour: V3,
        /// 1 for a drop of water on the object; `colour` is then the way the surface under it faces
        pub wet: f32,
    }

    /// One object of the scene: the first node of its tree (`u32::MAX` when it has none), and what the shading needs.
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    #[repr(C)]
    pub struct Object {
        pub root: u32,
        pub material: u32,
        /// 1 for a cube (its lid's gloss stops short of the rounded edge)
        pub cube: u32,
        /// how much light gets through it, per colour (for the shadow)
        pub pass: V3,
        pub colour: V3,
        pub size: V3,
        /// how far it reaches on the screen (world x and y): left, right, bottom, top
        pub ext: V4,
        pub light: f32,
        pub bevel: f32,
        pub ior: f32,
        pub dispersion: f32,
        pub rough: f32,
        pub density: f32,
        pub haze: f32,
        /// 1 when there are drops of water on it (its surfaces then overlap, and all face outwards)
        pub wet: u32,
    }

    /// A soft box: a lit rectangle seen from the object, brightest in its middle. `w` and `h` are its half sides as
    /// tangents of the angle, `right` and `up` the way they lie; the light is linear.
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    #[repr(C)]
    pub struct Lamp {
        pub dir: V3,
        pub right: V3,
        pub up: V3,
        pub w: f32,
        pub h: f32,
        pub rgb: V3,
    }

    /// The scene and the grid of points worked out, the same for every point.
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    #[repr(C)]
    pub struct Setup {
        /// the rows of the matrix that takes the world to the object
        pub turn_x: V3,
        pub turn_y: V3,
        pub turn_z: V3,
        /// where the studio's key box and top box are
        pub key: V3,
        pub top: V3,
        /// the hue of the whole ground (what the room is lit with for clear glass)
        pub hue: V3,
        /// the pixel under the middle of the object, pixels to a unit of the world, and how much larger the ground is
        /// than the picture's plane (the eye's perspective)
        pub centre_x: f32,
        pub centre_y: f32,
        pub unit: f32,
        pub k: f32,
        /// nothing of the ground is taken from outside these pixels (the plate)
        pub plate_lo: f32,
        pub plate_hi: f32,
        /// the picture's side; where the blurred ground starts in `ground`
        pub n: u32,
        pub soft_at: u32,
        /// where the sharp ground starts in `ground`, and where `hue` is when it lies there too (else u32::MAX)
        pub sharp_at: u32,
        pub hue_at: u32,
        /// rays along each side of a pixel (0: a rough picture)
        pub samples: u32,
        /// the first point of the grid, its columns and the pixels between two points
        pub x0: u32,
        pub y0: u32,
        pub cols: u32,
        pub step: u32,
        /// rays toward each of the three lights of the shadow; how many objects
        pub rays: u32,
        pub objects: u32,
    }

    /// Where a ray meets an object: how far, which triangle and where in it, which object.
    #[derive(Clone, Copy)]
    pub struct Hit {
        pub t: f32,
        pub tri: u32,
        pub u: f32,
        pub v: f32,
        pub obj: u32,
    }

    // ---------------------------------------------------------------------------------------------------------- colour

    /// A number in 0 .. 1 that looks random, from a few others.
    pub fn noise(a: u32, b: u32, c: u32) -> f32 {
        let mut h = a.wrapping_mul(0x9E3779B1) ^ b.wrapping_mul(0x85EBCA77) ^ c.wrapping_mul(0xC2B2AE3D);
        h ^= h >> 15;
        h = h.wrapping_mul(0x2C1B3C6D);
        h ^= h >> 12;
        h = h.wrapping_mul(0x297A2D39);
        h ^= h >> 15;
        (h >> 8) as f32 / (1u32 << 24) as f32
    }

    pub fn to_linear(v: f32) -> f32 {
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    }

    pub fn to_srgb(v: f32) -> f32 {
        let v = v.max(0.0);
        if v <= 0.0031308 {
            v * 12.92
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        }
    }

    fn linear3(c: V3) -> V3 {
        v3(to_linear(c.x), to_linear(c.y), to_linear(c.z))
    }

    pub fn smooth(lo: f32, hi: f32, x: f32) -> f32 {
        let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    /// `a` toward `b` by `t`
    fn blend(a: V3, b: V3, t: f32) -> V3 {
        a + (b - a) * t
    }

    /// sRGB (0 .. 1) to OKLab, and back: the space the drawn faces are coloured in, where lighter and darker keep the hue.
    fn oklab(c: V3) -> V3 {
        let r = to_linear(c.x);
        let g = to_linear(c.y);
        let b = to_linear(c.z);
        let l = (0.412_221_47 * r + 0.536_332_54 * g + 0.051_445_99 * b).cbrt();
        let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
        let s = (0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b).cbrt();
        v3(
            0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
            1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
            0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
        )
    }

    fn from_oklab(c: V3) -> V3 {
        let l = (c.x + 0.396_337_78 * c.y + 0.215_803_76 * c.z).powi(3);
        let m = (c.x - 0.105_561_346 * c.y - 0.063_854_17 * c.z).powi(3);
        let s = (c.x - 0.089_484_18 * c.y - 1.291_485_5 * c.z).powi(3);
        let r = 4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_94 * s;
        let g = -1.268_438 * l + 2.609_757_4 * m - 0.341_319_38 * s;
        let b = -0.004_196_086_3 * l - 0.703_418_6 * m + 1.707_614_7 * s;
        v3(to_srgb(r.clamp(0.0, 1.0)), to_srgb(g.clamp(0.0, 1.0)), to_srgb(b.clamp(0.0, 1.0)))
    }

    /// A colour moved in lightness, chroma (times) and hue (degrees), in OKLab.
    fn shift(lab: V3, dl: f32, chroma: f32, hue: f32) -> V3 {
        let c = lab.y.hypot(lab.z) * chroma;
        let h = lab.z.atan2(lab.y) + hue.to_radians();
        v3(lab.x + dl, c * h.cos(), c * h.sin())
    }

    /// The paint of one face of a drawn box at `down` (0 at the object's top, 1 at its bottom).
    fn paint(lab: V3, face: [[f32; 3]; 2], span: [f32; 2], down: f32) -> V3 {
        let k = ((down - span[0]) / (span[1] - span[0])).clamp(0.0, 1.0);
        let top = v3(face[0][0], face[0][1], face[0][2]);
        let bottom = v3(face[1][0], face[1][1], face[1][2]);
        let d = top + (bottom - top) * k;
        shift(lab, d.x, d.y, d.z)
    }

    // ------------------------------------------------------------------------------------------------------- the rays

    fn unit(a: V3) -> V3 {
        a * (1.0 / a.dot(a).sqrt().max(1e-12))
    }

    impl Setup {
        /// A point or direction of the world in the object's own space.
        fn to_object(&self, v: V3) -> V3 {
            v3(self.turn_x.dot(v), self.turn_y.dot(v), self.turn_z.dot(v))
        }

        /// ... and back.
        fn to_world(&self, v: V3) -> V3 {
            self.turn_x * v.x + self.turn_y * v.y + self.turn_z * v.z
        }
    }

    /// `1 / v`, with a direction along an axis kept a (huge) number
    fn inverse(v: f32) -> f32 {
        1.0 / if v.abs() < 1e-9 { 1e-9 } else { v }
    }

    /// Where the ray enters the box, if it does nearer than `far` (else infinity).
    fn enter(n: Node, o: V3, inv: V3, far: f32) -> f32 {
        let a = (n.lo - o) * inv;
        let b = (n.hi - o) * inv;
        let near = a.min(b);
        let leave = a.max(b);
        let t0 = 0.0f32.max(near.x).max(near.y).max(near.z);
        let t1 = far.min(leave.x + 1e-5).min(leave.y + 1e-5).min(leave.z + 1e-5);
        if t0 <= t1 {
            t0
        } else {
            f32::INFINITY
        }
    }

    /// The nearest triangle of object `obj`'s tree along the ray, if it is nearer than `best`, goes into `best`. The
    /// nearer box of two is looked into first, and a box further than the nearest hit so far is not kept. (Only the
    /// boxes are kept, not their distances to test again when they are taken: on the card the stack is in slow memory,
    /// and half of it made the walk there nearly twice as quick.)
    fn walk(nodes: &[Node], tris: &[Tri], obj: u32, root: u32, o: V3, d: V3, inv: V3, best: &mut Hit) {
        let first = nodes[root as usize];
        if enter(first, o, inv, best.t) == f32::INFINITY {
            return;
        }
        let mut kept = [0u32; STACK];
        let mut top: u32 = 0;
        // the box looked into now (the nearer child is gone into at once, never through the stack nor read again)
        let mut i = root;
        let mut at = first.at;
        let mut count = first.count;
        loop {
            if count == 0 {
                let (a, b) = (i + 1, at);
                let (na, nb) = (nodes[a as usize], nodes[b as usize]);
                let ta = enter(na, o, inv, best.t);
                let tb = enter(nb, o, inv, best.t);
                let (ha, hb) = (ta != f32::INFINITY, tb != f32::INFINITY);
                if ha || hb {
                    let to_a = ha && (!hb || ta <= tb);
                    if ha && hb {
                        kept[top as usize] = if to_a { b } else { a };
                        top += 1;
                    }
                    i = if to_a { a } else { b };
                    at = if to_a { na.at } else { nb.at };
                    count = if to_a { na.count } else { nb.count };
                    continue;
                }
            }
            for k in at..at + count {
                let tri = tris[k as usize];
                let e1 = tri.b - tri.a;
                let e2 = tri.c - tri.a;
                let p = d.cross(e2);
                let det = e1.dot(p);
                if det.abs() < 1e-10 {
                    continue;
                }
                let s = o - tri.a;
                let u = s.dot(p) / det;
                if !(u >= -1e-5 && u <= 1.00001) {
                    continue;
                }
                let q = s.cross(e1);
                let v = d.dot(q) / det;
                if v < -1e-5 || u + v > 1.00001 {
                    continue;
                }
                let t = e2.dot(q) / det;
                if t > 2e-4 && t < best.t {
                    best.t = t;
                    best.tri = k;
                    best.u = u;
                    best.v = v;
                    best.obj = obj;
                }
            }
            if top == 0 {
                break;
            }
            top -= 1;
            i = kept[top as usize];
            let node = nodes[i as usize];
            at = node.at;
            count = node.count;
        }
    }

    /// The nearest object along a ray (in the object's space). Each object is looked into only nearer than the nearest
    /// hit on the others so far.
    pub fn nearest(nodes: &[Node], tris: &[Tri], objects: &[Object], count: u32, o: V3, d: V3) -> Option<Hit> {
        let inv = v3(inverse(d.x), inverse(d.y), inverse(d.z));
        let mut best = Hit { t: f32::MAX, tri: 0, u: 0.0, v: 0.0, obj: u32::MAX };
        for k in 0..count {
            let root = objects[k as usize].root;
            if root != u32::MAX {
                walk(nodes, tris, k, root, o, d, inv, &mut best);
            }
        }
        if best.obj == u32::MAX { None } else { Some(best) }
    }

    impl Tri {
        /// The smoothed normal at a hit, turned to face the ray.
        fn normal(&self, m: Shade, u: f32, v: f32, d: V3) -> V3 {
            let n = unit(m.na * (1.0 - u - v) + m.nb * u + m.nc * v);
            let flat = unit((self.b - self.a).cross(self.c - self.a));
            let flat = if flat.dot(d) > 0.0 { flat * -1.0 } else { flat };
            let n = if n.dot(flat) < 0.0 { n * -1.0 } else { n };
            // (a smoothed normal must not look away from the ray where the surface itself does not)
            if n.dot(d) < -0.02 {
                n
            } else {
                flat
            }
        }
    }

    // ------------------------------------------------------------------------------------------------ the room around

    /// What is seen along `d` (in the world). A rough surface sees the boxes larger and dimmer.
    fn radiance(lamps: &[Lamp], d: V3, rough: f32) -> V3 {
        let y = d.y;
        let ceiling = v3(0.62, 0.65, 0.71);
        let horizon = v3(0.33, 0.33, 0.35);
        let floor = v3(0.07, 0.07, 0.08);
        let mut c: V3;
        if y >= 0.0 {
            let t = y.powf(0.6);
            c = horizon + (ceiling - horizon) * t;
        } else {
            let t = (-y).powf(0.45);
            c = horizon + (floor - horizon) * t;
        }
        let soft = 0.03 + rough * rough * 0.9;
        for j in 0..LAMPS {
            let l = lamps[j];
            let a = d.dot(l.dir);
            if a <= 0.05 {
                continue;
            }
            let u = d.dot(l.right) / a;
            let v = d.dot(l.up) / a;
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
            c = c + l.rgb * k;
        }
        c
    }

    /// The room as clear glass sees it: lit by the plate it stands on, so a glass on a pink plate shows a pink room
    /// through its sides, not the studio's grey walls (the lamps keep most of their white).
    fn room_for_glass(lamps: &[Lamp], s: Setup, d_world: V3, rough: f32) -> V3 {
        let r = radiance(lamps, d_world, rough);
        let lum = 0.2126 * r.x + 0.7152 * r.y + 0.0722 * r.z;
        // (how much of it is wall: the walls are under 0.7, the lamps far over it)
        let wall = 1.0 - smooth(0.7, 2.0, lum);
        let k = 0.75 * wall + 0.2;
        r * (V3::splat(1.0) + (s.hue - V3::splat(1.0)) * k)
    }

    /// The ground's pixel at (x, y), between the four nearest; `at` is where the picture starts in `ground`.
    fn sample(ground: &[V4], at: u32, n: u32, x: f32, y: f32) -> V4 {
        let last = (n - 1) as f32;
        let x = x.clamp(0.0, last);
        let y = y.clamp(0.0, last);
        let (x0, y0) = (x as u32, y as u32);
        let (fx, fy) = (x.fract(), y.fract());
        let (x1, y1) = ((x0 + 1).min(n - 1), (y0 + 1).min(n - 1));
        let a = ground[(at + y0 * n + x0) as usize];
        let b = ground[(at + y0 * n + x1) as usize];
        let c = ground[(at + y1 * n + x0) as usize];
        let d = ground[(at + y1 * n + x1) as usize];
        let top = a + (b - a) * fx;
        top + (c + (d - c) * fx - top) * fy
    }

    /// What lies at `o` along `d` (both in the object's space) once the ray is out of the object: the room, and the
    /// plate where the ray goes down to it. `glass`: the room tinted by the plate, as clear glass sees it.
    fn beyond(ground: &[V4], lamps: &[Lamp], s: Setup, o: V3, d: V3, rough: f32, glass: bool) -> V3 {
        let o = s.to_world(o);
        let d = s.to_world(d);
        let room: V3;
        if glass {
            room = room_for_glass(lamps, s, d, rough);
        } else {
            room = radiance(lamps, d, rough);
        }
        if d.z > -0.05 {
            return room;
        }
        let t = (GROUND - o.z) / d.z;
        let (x, y) = (o.x + d.x * t, o.y + d.y * t);
        // (the same pixel as the eye sees there: a ray that goes straight through lands where it started)
        let k = s.unit * EYE / (EYE - GROUND);
        let px = (s.centre_x + x * k).clamp(s.plate_lo, s.plate_hi - 1.0);
        let py = (s.centre_y - y * k).clamp(s.plate_lo, s.plate_hi - 1.0);
        let at = if rough > 0.02 { s.soft_at } else { s.sharp_at };
        let mut p = sample(ground, at, s.n, px, py);
        if rough > 0.02 && rough < 0.5 {
            let sharp = sample(ground, s.sharp_at, s.n, px, py);
            let m = (rough / 0.5).sqrt();
            p = sharp + (p - sharp) * m;
        }
        // (grazing rays fade into the room, so that there is no hard line between the two)
        let w = (-d.z / 0.45).clamp(0.0, 1.0);
        room + (v3(p.x, p.y, p.z) + room * (1.0 - p.w) - room) * w
    }

    // ------------------------------------------------------------------------------------------------------- shading

    /// a soft gloss: the light mirrored toward the eye
    fn gloss(sharp: f32, nw: V3, half: V3) -> f32 {
        smooth(1.0 - 0.14 / sharp, 1.0 - 0.02 / sharp, nw.dot(half))
    }

    /// how sharply the surface turns along one side of a triangle
    fn bend(ma: V3, mb: V3, ca: V3, cb: V3) -> f32 {
        let far = ca - cb;
        ma.dot(mb).clamp(-1.0, 1.0).acos() / far.dot(far).sqrt().max(1e-4)
    }

    /// The drawn glass: what is behind it in one colour (`c` 0, 1, 2: red, green, blue), a little moved at the curves.
    fn seen_through(ground: &[V4], lamps: &[Lamp], s: Setup, at: V3, d: V3, n: V3, facing: f32, bend: f32, part: f32, frost: f32, c: f32) -> V3 {
        let k = bend * (1.0 + part * (1.0 - c));
        let through = unit(d + n * (-k * (1.0 - facing * 0.6)));
        beyond(ground, lamps, s, at, through, frost, false)
    }

    /// The colour of an object that is not clear glass where the ray meets it, linear. Drawn as the desktop's flat icons
    /// are, not as a photograph: clean faces in the object's colour, lighter towards the light and deeper away from it,
    /// one soft gloss, a light rim along the edge; the drawn glass is a frosted, tinted window onto the plate.
    fn face(tris: &[Tri], shades: &[Shade], objects: &[Object], ground: &[V4], lamps: &[Lamp], s: Setup, h: Hit, o: V3, d: V3) -> V3 {
        let ob = objects[h.obj as usize];
        let tri = tris[h.tri as usize];
        let m = shades[h.tri as usize];
        // (a drop is drawn as the surface under it, with the light in the drop put on at the end)
        let wet = m.wet > 0.5;
        let dome = tri.normal(m, h.u, h.v, d);
        let n = if wet { m.colour } else { dome };
        let at = o + d * h.t;
        let facing = (-n.dot(d)).clamp(0.0, 1.0);
        // the light, the normal and the eye in the world, where "up" and "towards the light" mean what they look like
        let nw = s.to_world(n);
        // (the light of the drawing: from the side and above more than from the front, so that the sides differ)
        let la = ob.light.to_radians();
        let key = unit(v3(la.cos(), la.sin() * 0.55 + 0.15, 0.4));
        let eye = s.to_world(d * -1.0);
        let half = unit(key + eye);
        let col = if wet { ob.colour } else { m.colour };
        let white = V3::splat(1.0);
        // how a face turns to the light, wrapped round so that the side away from it is shaded, not black; faces
        // looking up are a little lighter, as the boxes and records of the icons have their tops lit
        let turn = (nw.dot(key) * 0.5 + 0.5 + nw.y.max(0.0) * 0.22).clamp(0.0, 1.0);
        // and every face deepens towards the bottom, as a drawn one does
        let low = smooth(0.75, -0.75, s.to_world(at).y);
        let raw = smooth(0.05, 0.92, turn);
        // (mostly on the shaded side: the lit one stays clean)
        let low = low * (1.0 - raw * 0.75);
        let tone = (raw + 0.15 - 0.45 * low).clamp(0.0, 1.0);
        // a tightly rounded edge catches the light as a bright line, as the edges of the drawn boxes do: how sharply the
        // surface turns across the triangle hit (a narrow bevel turns fast, a ball slowly)
        let mut kc = 0.0f32;
        kc = kc.max(bend(m.na, m.nb, tri.a, tri.b));
        kc = kc.max(bend(m.nb, m.nc, tri.b, tri.c));
        kc = kc.max(bend(m.nc, m.na, tri.c, tri.a));
        if wet {
            kc = 0.0;
        }
        let crease = smooth(5.0, 14.0, kc);
        let line = crease * smooth(-0.1, 0.6, nw.dot(unit(key + v3(0.0, 1.2, 0.6))));
        let edge = smooth(0.45, 0.97, 1.0 - facing);
        // the rim catches the light on the side facing it
        let rim = edge * (0.45 + 0.55 * (nw.x * key.x + nw.y * key.y).max(0.0) / (key.x.hypot(key.y) + 1e-3));
        let srgb: V3 = match ob.material {
            PLASTIC => {
                // painted as the icons paint: three faces (the lid, the side in the light, the side away from it), each
                // with its own run of colour from its top to its bottom, blended by the way the surface faces
                let w = s.to_world(at);
                let down = ((ob.ext.w - w.y) / (ob.ext.w - ob.ext.z).max(1e-4)).clamp(0.0, 1.0);
                let across = ((w.x - ob.ext.x) / (ob.ext.y - ob.ext.x).max(1e-4)).clamp(0.0, 1.0);
                let lab = oklab(col);
                let a2 = ob.light.to_radians();
                let side = smooth(-0.45, 0.25, nw.x * a2.cos() + nw.y * a2.sin());
                // (the lid's paint runs over the upper half of its rounded edges, as the drawn lid's stroke covers them,
                // and over the rounding behind it)
                let up = smooth(-0.25, 0.0, nw.y).max(smooth(0.45, 0.2, nw.z) * smooth(0.0, 0.3, nw.y));
                let sides = blend(paint(lab, SHADE, SIDE_SPAN, down), paint(lab, LIT, SIDE_SPAN, down), side);
                let mut c = from_oklab(blend(sides, paint(lab, LID, LID_SPAN, down), up));
                // a gloss over the lid, from its far corner on the side away from the light
                let gx = if a2.cos() >= 0.0 { 0.35 } else { 0.65 };
                let gy = LID_SPAN[1] * 0.25;
                let reach = (((across - gx) / 0.6).powi(2) + ((down - gy) / (LID_SPAN[1] * 0.6)).powi(2)).sqrt();
                // (only on the flat of the lid, and short of its rim by a band, as the drawn gloss stops at the lid's
                // outline)
                let mut inset: f32 = 1.0;
                if ob.cube != 0 {
                    let r = ob.bevel.clamp(0.0, 1.0) * 0.45 * ob.size.x.min(ob.size.y).min(ob.size.z) / 0.62;
                    inset = smooth(0.0, r * 1.2, (ob.size.x - at.x.abs()).min(ob.size.z - at.z.abs()) - r);
                }
                c = blend(c, white, 0.55 * (1.0 - reach).max(0.0) * smooth(0.97, 0.995, n.y) * inset);
                // light along the rounded edges: the lid's front edges brightest, its back edge on the side of the light
                // less, the upright edge towards the viewer a warm line; none at the bottom
                let own_up = n.y;
                let front = smooth(EDGE[0], EDGE[1], nw.z);
                let back = smooth(EDGE[2], EDGE[3], nw.z) * smooth(-0.05, 0.2, nw.x * a2.cos().signum());
                let lid_edge = smooth(0.15, 0.35, own_up) * (0.8 * front + 0.5 * back);
                let upright = (1.0 - smooth(0.12, 0.3, own_up.abs())) * smooth(EDGE[4], EDGE[5], nw.z);
                c = blend(c, white, crease * lid_edge);
                blend(c, v3(1.0, 0.894, 0.722), crease * upright * 0.45)
            }
            METAL => {
                // a drawn metal: bands of a bright sky, a dark horizon and a lighter floor in the reflection
                let r = nw * (2.0 * eye.dot(nw)) - eye;
                let sky = blend(col, white, 0.55);
                let horizon = col * 0.32;
                let floor = blend(col * 0.85, white, 0.1);
                let soft = 0.06 + ob.rough * 0.3;
                let up = smooth(0.05 - soft, 0.12 + soft, r.y);
                let down = smooth(-0.02 + soft, -0.35 - soft, r.y);
                let mut c = blend(blend(horizon, floor, down), sky, up);
                c = c * (0.85 + 0.15 * tone);
                c = blend(c, white, gloss(2.5 + (1.0 - ob.rough) * 3.0, nw, half) * 0.8);
                c = blend(c, white, rim * 0.3);
                blend(c, white, line * 0.8)
            }
            _ => {
                let jelly = ob.material == JELLY;
                // what is behind, a little moved at the curves and frosted, as the flat glass shows it; the colours part
                // a little where it bends
                let frost = if jelly { 0.55 } else { 0.18 } + ob.rough * 0.4;
                let bend = (ob.ior - 1.0) * 0.9;
                let part = ob.dispersion * 0.12;
                let sr = seen_through(ground, lamps, s, at, d, n, facing, bend, part, frost, 0.0).x;
                let sg = seen_through(ground, lamps, s, at, d, n, facing, bend, part, frost, 1.0).y;
                let sb = seen_through(ground, lamps, s, at, d, n, facing, bend, part, frost, 2.0).z;
                let seen = v3(to_srgb(sr), to_srgb(sg), to_srgb(sb));
                // the glass's own colour: it tints what is seen, and glows a little of itself
                let body = if jelly { 0.55 } else { 0.25 } + ob.density * 0.4;
                let tinted = seen * (V3::splat(1.0 - body) + col * body);
                // filled with its own colour as a flat glass layer is, so that it stays light on a dark plate: frosted
                // milk for clear glass, more of the colour for jelly
                let fill = if jelly { 0.62 } else { 0.34 } + ob.density * 0.2;
                let mut c = blend(tinted, blend(col, white, 0.12), fill * (0.75 + 0.25 * tone));
                // lit from above as the flat glass is: a soft white sheen over the upper faces, deeper below
                c = blend(c, white, (smooth(0.55, 1.0, turn) * 0.16).max(0.0));
                c = c * (0.86 + 0.14 * tone);
                // and a rainbow over its curve, as a hologram has
                let kr = (ob.dispersion * 0.35).min(0.35);
                if kr > 0.0 {
                    let hue = (facing * 1.4 + nw.x * 0.45 + nw.y * 0.3 + 4.0).fract();
                    let hr = (((hue + 0.0).fract() * 6.0 - 3.0).abs() - 1.0).clamp(0.0, 1.0);
                    let hg = (((hue + 2.0 / 3.0).fract() * 6.0 - 3.0).abs() - 1.0).clamp(0.0, 1.0);
                    let hb = (((hue + 1.0 / 3.0).fract() * 6.0 - 3.0).abs() - 1.0).clamp(0.0, 1.0);
                    c = blend(c, blend(c, v3(hr, hg, hb), 0.6), kr * (0.4 + 0.6 * edge));
                }
                c = blend(c, white, gloss(1.6, nw, half) * 0.5);
                c = blend(c, white, line * 0.7);
                blend(c, white, rim * 0.75)
            }
        };
        if wet {
            // water on what is not clear: a small lens. The light it gathers falls on its far side, the near side is
            // deeper, its rim is dark, and the lamp is a small bright spot in it
            let dw = s.to_world(dome);
            let lean = (dw - nw).dot(key);
            let rim = smooth(0.12, 0.45, 1.0 - dome.dot(n));
            let c = srgb * (1.0 - 0.38 * smooth(0.0, 0.7, lean) - 0.12 * rim);
            let c = blend(c, white, 0.42 * smooth(0.05, 0.8, -lean));
            let c = blend(c, white, smooth(0.93, 0.975, dw.dot(unit(key + nw * 0.8))) * 0.95);
            return linear3(c.clamp(V3::splat(0.0), V3::splat(1.0)));
        }
        linear3(srgb.clamp(V3::splat(0.0), V3::splat(1.0)))
    }

    /// Whether clear object `k` is among the `count` the ray is inside.
    fn holds(within: [u32; NESTED], count: u32, k: u32) -> bool {
        for i in 0..count {
            if within[i as usize] == k {
                return true;
            }
        }
        false
    }

    /// an ice glass's face, melted in slow waves
    fn wave(at: V3, a: f32, b: f32, c: f32, ph: f32) -> f32 {
        (at.x * a + at.y * b + at.z * c + ph).sin()
    }

    /// Clear glass, traced: at every surface part of the light is mirrored (Schlick's Fresnel, all of it past the
    /// critical angle) and the rest bent through (Snell); inside, the glass takes its colour by the way travelled (Beer).
    /// What the ray meets that is not clear glass is drawn as it is drawn anywhere; what is left at the end is the plate
    /// behind. A rough clear glass (frosted, ice) tips its surface a little every way at random, a different way for
    /// every ray of a pixel, so that what is seen through it is blurred; a hazy one fills with a cold white inside.
    fn crystal_ray(nodes: &[Node], tris: &[Tri], shades: &[Shade], objects: &[Object], ground: &[V4], lamps: &[Lamp], s: Setup, first: Hit, o: V3, d: V3, ior: f32, salt: u32) -> V3 {
        let mut acc = V3::splat(0.0);
        let mut thr = V3::splat(1.0);
        let mut o = o;
        let mut d = d;
        let mut cur = Some(first);
        // the clear objects the ray is in now (a ray goes in and out of a closed surface by turns)
        let mut within = [0u32; NESTED];
        let mut inside: u32 = 0;
        let mut rough: f32 = 0.0;
        // how much light the haze takes up inside: by the face the ray went in through (a lit top, a shaded side)
        let mut haze_lit: f32 = 1.0;
        // how many times the ray was mirrored whole inside (in a corner of a cube it goes round three faces and brings
        // back the held thing in many small broken copies, a kaleidoscope: true, and ugly in an icon)
        let mut mirrored: u32 = 0;
        // (a drop is gone into and out of on top of the glass under it)
        let bounces = if s.samples == 0 { BOUNCES / 2 } else { BOUNCES } + objects[first.obj as usize].wet * 8;
        for bounce in 0..bounces {
            let Some(h) = cur else {
                let g = beyond(ground, lamps, s, o, d, rough, true);
                return acc + thr * g;
            };
            // what the glass the ray is in took of the light on the way since the last surface (the innermost one: a
            // liquid in a jar), whatever the ray has come to now: the glass's own other side, or a thing held in it
            if inside > 0 {
                let ms = objects[within[(inside - 1) as usize] as usize];
                let col = linear3(ms.colour);
                // (by the square: a hint of colour stays nearly clear, a full one is deep even in a thin rod)
                let depth = ms.density.clamp(0.0, 1.0).powi(2) * 30.0;
                thr = v3(thr.x * (-(1.0 - col.x) * depth * h.t).exp(), thr.y * (-(1.0 - col.y) * depth * h.t).exp(), thr.z * (-(1.0 - col.z) * depth * h.t).exp());
                // the haze: on the way, part of what goes on is replaced by the glass's own cold, lit white
                let haze = ms.haze.clamp(0.0, 1.0);
                if haze > 0.0 {
                    let f = 1.0 - (-haze * haze * 14.0 * h.t).exp();
                    let white = v3(0.80, 0.88, 0.97) * 0.9 * haze_lit;
                    acc = acc + thr * f * white * (V3::splat(0.35) + col * 0.65);
                    thr = thr * (1.0 - f);
                }
            }
            let ob = objects[h.obj as usize];
            if ob.material != CRYSTAL {
                let c = face(tris, shades, objects, ground, lamps, s, h, o, d);
                return acc + thr * c;
            }
            let at = o + d * h.t;
            let shade = shades[h.tri as usize];
            let tri = tris[h.tri as usize];
            let mut going_in = !holds(within, inside, h.obj);
            if ob.wet != 0 {
                // a drop and the glass it lies on are one body: only the outermost surface of the two bends the light, and
                // where one lies in the other the ray goes straight on
                let flat = (tri.b - tri.a).cross(tri.c - tri.a);
                let out = if flat.dot(shade.na + shade.nb + shade.nc) < 0.0 { -1.0 } else { 1.0 };
                going_in = flat.dot(d) * out < 0.0;
                let mut deep: u32 = 0;
                let mut last: u32 = 0;
                for j in 0..inside {
                    if within[j as usize] == h.obj {
                        deep += 1;
                        last = j;
                    }
                }
                let skip = if going_in { deep > 0 } else { deep != 1 };
                if skip {
                    if going_in {
                        if inside < NESTED as u32 {
                            within[inside as usize] = h.obj;
                            inside += 1;
                        }
                    } else if deep > 1 {
                        for j in last + 1..inside {
                            within[(j - 1) as usize] = within[j as usize];
                        }
                        inside -= 1;
                    }
                    o = at;
                    cur = nearest(nodes, tris, objects, s.objects, o, d);
                    continue;
                }
            }
            // (water is smooth, whatever it lies on: a clear window in frosted ice)
            let grain = if shade.wet > 0.5 { 0.0 } else { ob.rough };
            rough = rough.max(grain);
            let mut n0 = tri.normal(shade, h.u, h.v, d);
            if ob.haze > 0.0 && shade.wet < 0.5 {
                // a cloudy glass is ice: its faces are not flat but a little melted, in slow waves, so the lamps run
                // over them in long soft streaks instead of lighting a whole face at once
                let bump = v3(
                    wave(at, 2.1, 4.3, 1.7, 0.4) + 0.6 * wave(at, 5.3, -2.2, 3.9, 2.1),
                    wave(at, -3.7, 1.9, 4.1, 1.3) + 0.6 * wave(at, 2.8, 5.6, -1.4, 0.2),
                    wave(at, 4.6, -1.3, 2.4, 2.7) + 0.6 * wave(at, -1.9, 3.2, 5.1, 1.8),
                );
                let tipped = unit(n0 + bump * 0.11);
                if tipped.dot(d) < -0.05 {
                    n0 = tipped;
                }
            }
            let mut n = n0;
            if grain > 0.01 {
                let jitter = v3(noise(salt, bounce, 21) - 0.5, noise(salt, bounce, 22) - 0.5, noise(salt, bounce, 23) - 0.5);
                let tipped = unit(n + jitter * (grain.min(1.0) * 1.2));
                if tipped.dot(d) < -0.05 {
                    n = tipped;
                }
            }
            let cosi = (-n.dot(d)).clamp(0.0, 1.0);
            let eta = if going_in { 1.0 / ior.max(1.0) } else { ior.max(1.0) };
            let f0 = ((ior - 1.0) / (ior + 1.0)).powi(2);
            let fresnel = f0 + (1.0 - f0) * (1.0 - cosi).powi(5);
            let mirror = d + n * (2.0 * cosi);
            let k2 = 1.0 - eta * eta * (1.0 - cosi * cosi);
            if going_in {
                // the room mirrored on the outside of the glass (the soft boxes as bright windows on it): on the smooth
                // surface, not the tipped one (ice is frosted inside and wet outside), and never weaker than glass's own
                // reflection, however little the glass is made to bend; a cloudy glass, seen as a lit body, more
                let c0 = (-n0.dot(d)).clamp(0.0, 1.0);
                let f0c = f0.max(0.04);
                let coat = ((f0c + (1.0 - f0c) * (1.0 - c0).powi(5)) * (1.0 + 2.5 * ob.haze.clamp(0.0, 1.0))).min(1.0);
                let room = room_for_glass(lamps, s, s.to_world(d + n0 * (2.0 * c0)), grain * 0.3);
                acc = acc + thr * coat * room;
                if shade.wet > 0.5 {
                    // a drop is told by its dark rim, where it bends the light away, and by the lamp in it, small and sharp
                    let nw = s.to_world(n0);
                    let spot = smooth(0.955, 0.985, nw.dot(unit(s.key + v3(0.0, 0.0, 0.9))));
                    acc = acc + thr * (spot * 0.9);
                    thr = thr * (1.0 - 0.42 * smooth(0.45, 0.85, 1.0 - c0) - 0.1 * smooth(0.3, -0.4, nw.dot(s.key)));
                }
                if ob.haze > 0.0 {
                    // a cloudy glass is lit as a drawn face is: lighter where it faces the light and above, deeper away
                    let nw = s.to_world(n);
                    let lit = (nw.dot(s.key) * 0.5 + 0.5 + nw.y.max(0.0) * 0.35).clamp(0.0, 1.3);
                    haze_lit = 0.5 + 0.55 * lit;
                    // and a light rim along its rounded edges
                    let rim = smooth(0.55, 0.98, 1.0 - cosi) * 0.45 * ob.haze.min(1.0);
                    acc = acc + thr * rim;
                }
            }
            if k2 < 0.0 {
                // all of it mirrored back inside; the second time round it is let out to the room as a plain glint
                d = unit(mirror);
                mirrored += 1;
                if mirrored >= 2 {
                    let g = beyond(ground, lamps, s, at, d, rough.max(0.2), true);
                    return acc + thr * g;
                }
            } else {
                thr = thr * (1.0 - fresnel);
                d = unit(d * eta + n * (eta * cosi - k2.sqrt()));
                if going_in {
                    if inside < NESTED as u32 {
                        within[inside as usize] = h.obj;
                        inside += 1;
                    }
                } else {
                    let mut kept: u32 = 0;
                    for j in 0..inside {
                        let w = within[j as usize];
                        if w != h.obj {
                            within[kept as usize] = w;
                            kept += 1;
                        }
                    }
                    inside = kept;
                }
            }
            o = at;
            cur = nearest(nodes, tris, objects, s.objects, o, d);
            if thr.x < 0.01 && thr.y < 0.01 && thr.z < 0.01 {
                break;
            }
        }
        // (a ray still caught in the glass after all its turns: the plate behind it, as near as can be said)
        let g = beyond(ground, lamps, s, o, d, rough.max(0.3), true);
        acc + thr * g
    }

    /// The colour of the object the ray meets (in the object's space, linear light). Clear glass is traced, with the
    /// rainbow as three rays of three indices (not in a rough picture, nor when it is too faint to be seen, under a tenth).
    fn surface(nodes: &[Node], tris: &[Tri], shades: &[Shade], objects: &[Object], ground: &[V4], lamps: &[Lamp], s: Setup, h: Hit, o: V3, d: V3, salt: u32) -> V3 {
        let ob = objects[h.obj as usize];
        if ob.material != CRYSTAL {
            return face(tris, shades, objects, ground, lamps, s, h, o, d);
        }
        if ob.dispersion < 0.1 || s.samples == 0 {
            return crystal_ray(nodes, tris, shades, objects, ground, lamps, s, h, o, d, ob.ior, salt);
        }
        let part = ob.dispersion.clamp(0.0, 1.0) * 0.035;
        let r = crystal_ray(nodes, tris, shades, objects, ground, lamps, s, h, o, d, ob.ior * (1.0 - part), salt).x;
        let g = crystal_ray(nodes, tris, shades, objects, ground, lamps, s, h, o, d, ob.ior, salt).y;
        let b = crystal_ray(nodes, tris, shades, objects, ground, lamps, s, h, o, d, ob.ior * (1.0 + part), salt).z;
        v3(r, g, b)
    }

    /// Point `i` of the grid: the object over it (premultiplied sRGB, its alpha how much of the pixel it covers), from
    /// `samples` by `samples` rays at jittered spots in the pixel (one ray at its corner in a rough picture).
    #[kernel]
    pub fn pixel(i: u32, nodes: &[Node], tris: &[Tri], shades: &[Shade], objects: &[Object], ground: &[V4], lamps: &[Lamp], setup: &[Setup]) -> [f32; 4] {
        let mut s = setup[0];
        if s.hue_at != u32::MAX {
            let h = ground[s.hue_at as usize];
            s.hue = v3(h.x, h.y, h.z);
        }
        let x = s.x0 + (i % s.cols) * s.step;
        let y = s.y0 + (i / s.cols) * s.step;
        let rough = s.samples == 0;
        let side = s.samples.clamp(1, 3);
        let eye = v3(0.0, 0.0, EYE);
        let mut sum = v4(0.0, 0.0, 0.0, 0.0);
        for sy in 0..side {
            for sx in 0..side {
                let salt = (y * s.n + x) * 9 + sy * 3 + sx;
                // a jittered spot in each part of the pixel: smooth edges with no pattern
                let mut px = x as f32 + 1.0;
                let mut py = y as f32 + 1.0;
                if !rough {
                    px = x as f32 + (sx as f32 + noise(salt, 1, 11)) / side as f32;
                    py = y as f32 + (sy as f32 + noise(salt, 2, 11)) / side as f32;
                }
                let wx = (px - s.centre_x) / s.unit;
                let wy = (s.centre_y - py) / s.unit;
                let d = unit(v3(wx, wy, 0.0) - eye);
                let o = s.to_object(eye);
                let od = s.to_object(d);
                if let Some(h) = nearest(nodes, tris, objects, s.objects, o, od) {
                    let c = surface(nodes, tris, shades, objects, ground, lamps, s, h, o, od, salt);
                    sum = sum + v4(to_srgb(c.x).clamp(0.0, 1.0), to_srgb(c.y).clamp(0.0, 1.0), to_srgb(c.z).clamp(0.0, 1.0), 1.0);
                }
            }
        }
        let t = sum / (side * side) as f32;
        [t.x, t.y, t.z, t.w]
    }

    /// How much light from the studio reaches ground point `i` of the grid, per colour (1 is all of it): rays toward the
    /// two big boxes and the open sky over the plate (what makes a contact shadow). Light through glass is only a little
    /// dimmed, and takes its colour; past anything else none gets through.
    #[kernel]
    pub fn light(i: u32, nodes: &[Node], tris: &[Tri], objects: &[Object], setup: &[Setup]) -> [f32; 3] {
        let s = setup[0];
        let x = s.x0 + (i % s.cols) * s.step;
        let y = s.y0 + (i / s.cols) * s.step;
        let g = v3((x as f32 + 0.5 - s.centre_x) / s.unit * s.k, (s.centre_y - y as f32 - 0.5) / s.unit * s.k, GROUND);
        let salt = y * s.n + x;
        let o = s.to_object(g);
        let mut through = V3::splat(0.0);
        let mut weight: f32 = 0.0;
        for j in 0..3u32 {
            let dir = if j == 0 { s.key } else if j == 1 { s.top } else { v3(0.0, 0.0, 1.0) };
            let spread = if j == 0 { 0.38 } else if j == 1 { 0.5 } else { 0.9 };
            let w = if j == 0 { 0.4 } else { 0.3 };
            let side = unit(dir.cross(if dir.y.abs() < 0.9 { v3(0.0, 1.0, 0.0) } else { v3(1.0, 0.0, 0.0) }));
            let up = side.cross(dir);
            for ray in 0..s.rays {
                // (an even spread of rays, turned by another angle at every point: no steps, and the grain is blurred away)
                let r = ((ray as f32 + noise(salt, 3, 5)) / s.rays as f32).sqrt() * spread;
                let a = ray as f32 * 2.399_963 + noise(salt, 0, 9) * std::f32::consts::TAU;
                let d = unit(dir + (side * (r * a.cos()) + up * (r * a.sin())));
                let got = match nearest(nodes, tris, objects, s.objects, o, s.to_object(d)) {
                    Some(h) => objects[h.obj as usize].pass,
                    None => V3::splat(1.0),
                };
                through += got * w;
                weight += w;
            }
        }
        let t = through / weight;
        [t.x, t.y, t.z]
    }
}

/// Whether 3D objects are traced on the dedicated card (once one big enough has been: false before).
pub fn on_card() -> bool {
    ON_CARD.load(std::sync::atomic::Ordering::Relaxed)
}

static ON_CARD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Fewer rays than this are quicker on the processor than the trip to the card and back.
const CARD_FROM: u64 = 150_000;
/// ... and once the card is open.
const CARD_OPEN_FROM: u64 = 30_000;

/// Where `rays` rays in all are traced: the dedicated card when `card` allows it, the preset keeps the card on now and the
/// work is worth the trip (the same rules as the icons drawn on the card), else the processor.
pub fn device(card: bool, rays: u64) -> &'static Device {
    static CPU: OnceLock<Device> = OnceLock::new();
    static CARD: OnceLock<Option<&'static Device>> = OnceLock::new();
    let cpu = || CPU.get_or_init(Device::cpu);
    // (once the card is open a trip to it costs a millisecond or two, and a smaller call is worth it too: the rough
    // pictures of an object being turned, which would otherwise go to the processor just as it is busiest)
    let from = if matches!(CARD.get(), Some(Some(_))) { CARD_OPEN_FROM } else { CARD_FROM };
    if !card || rays < from {
        return cpu();
    }
    // (the card the icons are put together on, so that an icon with an object in it never leaves it)
    let got = CARD.get_or_init(crate::iconrender::tracer);
    // (the first time, the driver compiles the kernels for a few seconds: on the side, from now)
    if let Some(d) = got {
        ready_on(d);
    }
    ON_CARD.store(got.is_some(), std::sync::atomic::Ordering::Relaxed);
    static TOLD: std::sync::Once = std::sync::Once::new();
    TOLD.call_once(|| eprintln!("[icons] 3D objects traced on {}", got.as_ref().map_or("the processor".to_string(), |d| d.name())));
    got.unwrap_or_else(cpu)
}

/// Whether the card `d` has both kernels compiled; if not, it does so on the side from now on.
pub fn ready_on(d: &Device) -> bool {
    let Device::Gpu(g) = d else { return false };
    static WARM: std::sync::Once = std::sync::Once::new();
    WARM.call_once(|| {
        g.warm(&kernel::pixel::KERNEL);
        g.warm(&kernel::light::KERNEL);
    });
    let ready = g.ready(&kernel::pixel::KERNEL) && g.ready(&kernel::light::KERNEL);
    ON_CARD.fetch_or(ready, std::sync::atomic::Ordering::Relaxed);
    ready
}
