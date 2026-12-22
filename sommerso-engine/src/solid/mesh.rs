//! The triangles of an object: the built-in forms, an outline given thickness, soft blobs and models read from files.

use crate::error::{damaged, Error};
use super::{Form, Solid};
use resvg::tiny_skia::PathSegment;
use resvg::usvg;
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};
use std::path::Path;

pub type V = [f32; 3];
type P = [f32; 2];

pub fn add(a: V, b: V) -> V {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
pub fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub fn mul(a: V, k: f32) -> V {
    [a[0] * k, a[1] * k, a[2] * k]
}
pub fn dot(a: V, b: V) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn cross(a: V, b: V) -> V {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
pub fn unit(a: V) -> V {
    mul(a, 1.0 / dot(a, a).sqrt().max(1e-12))
}

/// Triangles, each with the normal at each of its corners.
#[derive(Default)]
pub struct Mesh {
    pub corners: Vec<[V; 3]>,
    pub normals: Vec<[V; 3]>,
    /// which piece each triangle is of: 0 the object, 1 its first part, and so on (empty: all the object)
    pub part: Vec<u8>,
    /// drops only: which way the surface under each triangle's drop faces
    pub under: Vec<V>,
}

/// Triangles as they are built, before the normals are made.
#[derive(Default)]
struct Soup(Vec<[V; 3]>);

impl Soup {
    fn tri(&mut self, a: V, b: V, c: V) {
        let n = cross(sub(b, a), sub(c, a));
        if dot(n, n) > 1e-14 {
            self.0.push([a, b, c]);
        }
    }
    fn quad(&mut self, a: V, b: V, c: V, d: V) {
        self.tri(a, b, c);
        self.tri(a, c, d);
    }

    /// The normals: a corner shared by faces that meet at less than 40 degrees is smooth, a sharper one stays an edge.
    fn finish(self) -> Mesh {
        let key = |p: V| p.map(|v| (v * 4096.0).round() as i32);
        let face: Vec<V> = self.0.iter().map(|t| cross(sub(t[1], t[0]), sub(t[2], t[0]))).collect();
        let mut at: HashMap<[i32; 3], Vec<u32>> = HashMap::new();
        for (i, t) in self.0.iter().enumerate() {
            for p in t {
                at.entry(key(*p)).or_default().push(i as u32);
            }
        }
        let normals = self.0.iter().enumerate().map(|(i, t)| {
            let own = unit(face[i]);
            t.map(|p| {
                let mut sum = [0.0; 3];
                for &j in &at[&key(p)] {
                    let other = unit(face[j as usize]);
                    let d = dot(own, other);
                    // (a model may wind its faces either way)
                    if d.abs() > 0.766 {
                        sum = add(sum, mul(face[j as usize], d.signum()));
                    }
                }
                unit(sum)
            })
        }).collect();
        Mesh { corners: self.0, normals, part: Vec::new(), under: Vec::new() }
    }
}

pub fn build(s: &Solid) -> Mesh {
    let mut mesh = build_pieces(s);
    // (moved and made bigger as a whole: the normals stay as they are, the scale being the same every way)
    let k = if s.scale.is_finite() && s.scale > 0.01 { s.scale } else { 1.0 };
    // (turned about its middle first, by the same roll, turn and tip as an object is turned in the world)
    if s.spin != [0.0; 3] {
        let [t, p, r] = s.spin.map(f32::to_radians);
        let turn = |v: V| {
            let v = [v[0] * r.cos() - v[1] * r.sin(), v[0] * r.sin() + v[1] * r.cos(), v[2]];
            let v = [v[0] * t.cos() + v[2] * t.sin(), v[1], -v[0] * t.sin() + v[2] * t.cos()];
            [v[0], v[1] * p.cos() - v[2] * p.sin(), v[1] * p.sin() + v[2] * p.cos()]
        };
        for t in &mut mesh.corners {
            *t = t.map(turn);
        }
        for n in &mut mesh.normals {
            *n = n.map(turn);
        }
    }
    if k != 1.0 || s.at != [0.0; 3] {
        for t in &mut mesh.corners {
            *t = t.map(|p| add(mul(p, k), s.at));
        }
    }
    mesh
}

/// The mark of a drop of water in `Mesh::part`.
pub const WET: u8 = 255;

/// The drops of water on an object: each a low dome a little out of round, closed underneath and sunk into the surface it
/// lies on. All face outwards.
pub fn drops(list: &[[f32; 7]]) -> Mesh {
    let mut mesh = Mesh::default();
    for d in list {
        let (at, up, r) = ([d[0], d[1], d[2]], unit([d[3], d[4], d[5]]), d[6]);
        // (one that is not a number goes too)
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(r > 1e-4) {
            continue;
        }
        let (around, rings) = if r > 0.04 { (18, 6) } else if r > 0.018 { (12, 4) } else { (8, 3) };
        let side = unit(cross(if up[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] }, up));
        let fore = cross(up, side);
        // (each its own shape, always the same for the same place)
        let odd = ((d[0] * 91.7 + d[1] * 57.3 + d[2] * 33.1).sin() * 43758.547).fract().abs() * TAU;
        const STEEP: f32 = 1.02;
        // a point `out` of the way to the rim and `h` high, and the way the dome faces there
        let point = |k: usize, out: f32, h: f32| {
            let a = TAU * (k % around) as f32 / around as f32;
            let w = r * out * (1.0 + 0.11 * (2.0 * a + odd).sin() + 0.07 * (3.0 * a + odd * 1.7).sin());
            add(at, add(add(mul(side, w * a.cos()), mul(fore, w * a.sin())), mul(up, h * r)))
        };
        let faces = |k: usize, t: f32| {
            let a = TAU * (k % around) as f32 / around as f32;
            unit(add(mul(up, t.cos()), mul(add(mul(side, a.cos()), mul(fore, a.sin())), t.sin())))
        };
        let mut tri = |c: [V; 3], n: [V; 3]| {
            mesh.corners.push(c);
            mesh.normals.push(n);
            mesh.part.push(WET);
            mesh.under.push(up);
        };
        let dome = |i: usize| {
            let t = STEEP * i as f32 / rings as f32;
            (t, t.sin() / STEEP.sin(), (t.cos() - STEEP.cos()) / STEEP.sin())
        };
        for i in 0..rings {
            let ((t0, o0, h0), (t1, o1, h1)) = (dome(i), dome(i + 1));
            for k in 0..around {
                let (a, b, c, e) = (point(k, o0, h0), point(k, o1, h1), point(k + 1, o1, h1), point(k + 1, o0, h0));
                tri([a, b, c], [faces(k, t0), faces(k, t1), faces(k + 1, t1)]);
                if i > 0 {
                    tri([a, c, e], [faces(k, t0), faces(k + 1, t1), faces(k + 1, t0)]);
                }
            }
        }
        // (under the surface: down from the rim to a point)
        let (low, down) = (point(0, 0.0, -0.45), mul(up, -1.0));
        for k in 0..around {
            tri([point(k, 1.0, 0.0), low, point(k + 1, 1.0, 0.0)], [down; 3]);
        }
    }
    mesh
}

fn build_pieces(s: &Solid) -> Mesh {
    let mut mesh = build_main(s);
    if s.parts.is_empty() {
        return mesh;
    }
    mesh.part = vec![0; mesh.corners.len()];
    for (i, p) in s.parts.iter().enumerate().take(250) {
        let small = p.size[0].min(p.size[1]).min(p.size[2]);
        let soup = match p.form {
            Form::Sphere => revolve(&(0..=24).map(|k| { let a = PI * k as f32 / 24.0 - PI / 2.0; [a.cos(), a.sin()] }).collect::<Vec<_>>(), 40, false),
            Form::Cylinder => {
                let round = p.bevel.clamp(0.0, 1.0) * 0.45;
                let mut line = vec![[0.0, -1.0]];
                for (cx, cy, from) in [(1.0 - round, -1.0 + round, -PI / 2.0), (1.0 - round, 1.0 - round, 0.0)] {
                    line.extend((0..=5).map(|k| { let a = from + PI / 2.0 * k as f32 / 5.0; [cx + round * a.cos(), cy + round * a.sin()] }));
                }
                line.push([0.0, 1.0]);
                revolve(&line, 48, false)
            }
            _ => rounded_box(p.size, p.bevel.clamp(0.0, 1.0) * small),
        };
        // (the round ones are made at size one and stretched; a stretched normal is put right by the inverse)
        let stretch = !matches!(p.form, Form::Sphere | Form::Cylinder);
        let m = soup.finish();
        let place = |v: V| if stretch { add(v, p.at) } else { add([v[0] * p.size[0], v[1] * p.size[1], v[2] * p.size[2]], p.at) };
        let turn = |v: V| if stretch { v } else { unit([v[0] / p.size[0].max(1e-3), v[1] / p.size[1].max(1e-3), v[2] / p.size[2].max(1e-3)]) };
        for (c, nn) in m.corners.iter().zip(&m.normals) {
            mesh.corners.push(c.map(place));
            mesh.normals.push(nn.map(turn));
            mesh.part.push(i as u8 + 1);
        }
    }
    mesh
}

fn build_main(s: &Solid) -> Mesh {
    let soup = match s.form {
        Form::Cube => rounded_box(s.size.map(|v| v.clamp(0.05, 1.2)), s.bevel.clamp(0.0, 1.0) * 0.45 * s.size.iter().fold(f32::MAX, |a, b| a.min(*b)).clamp(0.05, 1.2) / 0.62),
        Form::Sphere => revolve(&(0..=40).map(|i| { let a = PI * i as f32 / 40.0 - PI / 2.0; [0.88 * a.cos(), 0.88 * a.sin()] }).collect::<Vec<_>>(), 64, false),
        Form::Torus => revolve(&(0..=32).map(|i| { let a = TAU * i as f32 / 32.0; [0.62 + 0.28 * a.cos(), 0.28 * a.sin()] }).collect::<Vec<_>>(), 64, false),
        Form::Cylinder => {
            let (r, h) = (0.62, 0.7);
            let round = s.bevel.clamp(0.0, 1.0) * 0.3;
            let mut line = vec![[0.0, -h]];
            for (cx, cy, from) in [(r - round, -h + round, -PI / 2.0), (r - round, h - round, 0.0)] {
                line.extend((0..=6).map(|i| { let a = from + PI / 2.0 * i as f32 / 6.0; [cx + round * a.cos(), cy + round * a.sin()] }));
            }
            line.push([0.0, h]);
            revolve(&line, 64, false)
        }
        // crown, girdle and pavilion, each facet flat
        Form::Gem => revolve(&[[0.0, -0.82], [0.9, 0.1], [0.9, 0.18], [0.55, 0.5], [0.0, 0.5]], 10, true),
        Form::Star => return puffy_star(s.depth.clamp(0.05, 1.0), s.bevel.clamp(0.0, 1.0)),
        Form::Slab => extrude(&[squircle(0.9)], s.depth.clamp(0.05, 1.0), s.bevel),
        Form::Blobs => return blobs(s),
        Form::Extrude => extrude(&s.rings, s.depth.clamp(0.05, 1.0), s.bevel),
        Form::Model => {
            let mut m = Soup::default();
            for f in &s.faces {
                if let [Some(&a), Some(&b), Some(&c)] = f.map(|i| s.points.get(i as usize)) {
                    m.tri(a, b, c);
                }
            }
            m
        }
    };
    soup.finish()
}

/// The line of (radius, height) points turned about the upright axis.
fn revolve(line: &[P], around: usize, _faceted: bool) -> Soup {
    let mut m = Soup::default();
    let at = |p: P, i: usize| { let a = TAU * i as f32 / around as f32; [p[0] * a.cos(), p[1], p[0] * a.sin()] };
    for w in line.windows(2) {
        for i in 0..around {
            m.quad(at(w[0], i), at(w[1], i), at(w[1], i + 1), at(w[0], i + 1));
        }
    }
    m
}

fn rounded_box(half: V, round: f32) -> Soup {
    // each face a grid, its points pulled onto the rounded box: dense in the rounded band, two points across the flat
    let mut m = Soup::default();
    let steps = 7;
    let line = |h: f32| -> Vec<f32> {
        let inner = h - round;
        if round < 1e-3 {
            return vec![-h, h];
        }
        let band: Vec<f32> = (0..=steps).map(|i| { let a = PI / 4.0 * i as f32 / steps as f32; inner + round * a.tan() }).collect();
        band.iter().rev().map(|v| -v).chain(band.iter().copied()).collect()
    };
    for axis in 0..3 {
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        for side in [-1.0f32, 1.0] {
            let point = |a: f32, b: f32| {
                let mut p = [0.0; 3];
                p[axis] = side * half[axis];
                p[u] = a;
                p[v] = b;
                let core = [0, 1, 2].map(|i| p[i].clamp(-(half[i] - round), half[i] - round));
                if round < 1e-3 { p } else { add(core, mul(unit(sub(p, core)), round)) }
            };
            let (a, b) = (line(half[u]), line(half[v]));
            for i in 0..a.len() - 1 {
                for j in 0..b.len() - 1 {
                    m.quad(point(a[i], b[j]), point(a[i + 1], b[j]), point(a[i + 1], b[j + 1]), point(a[i], b[j + 1]));
                }
            }
        }
    }
    m
}

/// Signed distance from `p` to the outline `ring` (below zero inside).
fn ring_distance(p: P, ring: &[P]) -> f32 {
    let mut best = f32::MAX;
    for i in 0..ring.len() {
        let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
        let (ab, ap) = ([b[0] - a[0], b[1] - a[1]], [p[0] - a[0], p[1] - a[1]]);
        let t = ((ap[0] * ab[0] + ap[1] * ab[1]) / (ab[0] * ab[0] + ab[1] * ab[1]).max(1e-12)).clamp(0.0, 1.0);
        best = best.min((ap[0] - ab[0] * t).hypot(ap[1] - ab[1] * t));
    }
    if inside(p, ring) { -best } else { best }
}

/// A five-pointed star blown up like a cushion: round tips, round edges all round, thickest in the middle.
fn puffy_star(depth: f32, round: f32) -> Mesh {
    let tip = 0.05 + round * 0.12;
    let ring: Vec<P> = (0..10).map(|i| {
        let a = PI / 2.0 + TAU * i as f32 / 10.0;
        let r = if i % 2 == 0 { 0.97 - tip } else { 0.44 - tip * 0.4 };
        [r * a.cos(), r * a.sin()]
    }).collect();
    let half = depth * 0.5;
    surface(|p: V| {
        let flat = ring_distance([p[0], p[1]], &ring) - tip;
        // thicker towards the middle, as a cushion is
        let h = half * (0.45 + 0.55 * (-flat / 0.3).clamp(0.0, 1.0).sqrt());
        let edge = h * (0.55 + 0.4 * round);
        let w = [flat + edge, p[2].abs() - h + edge];
        w[0].max(0.0).hypot(w[1].max(0.0)) + w[0].max(w[1]).min(0.0) - edge
    }, 116, 1.05)
}

#[allow(dead_code)]
fn star(out: f32, inner: f32, depth: f32) -> Soup {
    let ring: Vec<V> = (0..10).map(|i| {
        let a = PI / 2.0 + TAU * i as f32 / 10.0;
        let r = if i % 2 == 0 { out } else { inner };
        [r * a.cos(), r * a.sin(), 0.0]
    }).collect();
    let mut m = Soup::default();
    for i in 0..10 {
        let (a, b) = (ring[i], ring[(i + 1) % 10]);
        m.tri([0.0, 0.0, depth * 0.6], a, b);
        m.tri([0.0, 0.0, -depth * 0.6], b, a);
    }
    m
}

fn squircle(r: f32) -> Vec<P> {
    (0..96).map(|i| {
        let a = TAU * i as f32 / 96.0;
        let f = |v: f32| v.signum() * v.abs().powf(0.45) * r * 0.82;
        [f(a.cos()), f(a.sin())]
    }).collect()
}

fn area(p: &[P]) -> f32 {
    (0..p.len()).map(|i| { let (a, b) = (p[i], p[(i + 1) % p.len()]); a[0] * b[1] - b[0] * a[1] }).sum::<f32>() / 2.0
}

fn inside(p: P, ring: &[P]) -> bool {
    let mut odd = false;
    for i in 0..ring.len() {
        let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
        if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < a[0] + (p[1] - a[1]) / (b[1] - a[1]) * (b[0] - a[0]) {
            odd = !odd;
        }
    }
    odd
}

/// The rings moved `by` into the shape (each ring wound so that the shape is to its left).
fn inset(ring: &[P], by: f32) -> Vec<P> {
    let n = ring.len();
    (0..n).map(|i| {
        let (a, b, c) = (ring[(i + n - 1) % n], ring[i], ring[(i + 1) % n]);
        let side = |p: P, q: P| { let (x, y) = (q[0] - p[0], q[1] - p[1]); let l = (x * x + y * y).sqrt().max(1e-9); [-y / l, x / l] };
        let (u, v) = (side(a, b), side(b, c));
        let sum = [u[0] + v[0], u[1] + v[1]];
        // (a sharp tip would shoot off: the reach is held to twice the step)
        let k = by / (1.0 + u[0] * v[0] + u[1] * v[1]).max(0.5);
        [b[0] + sum[0] * k, b[1] + sum[1] * k]
    }).collect()
}

/// Ear clipping of one ring (anticlockwise), holes already cut into it.
fn ears(p: &[P]) -> Vec<[usize; 3]> {
    let mut left: Vec<usize> = (0..p.len()).collect();
    let mut out = Vec::new();
    let turn = |a: P, b: P, c: P| (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    let mut misses = 0;
    let mut i = 0;
    while left.len() > 3 {
        let n = left.len();
        let (a, b, c) = (left[(i + n - 1) % n], left[i % n], left[(i + 1) % n]);
        let bend = turn(p[a], p[b], p[c]);
        let clear = bend > 0.0 && !left.iter().any(|&k| {
            let q = p[k];
            q != p[a] && q != p[b] && q != p[c] && turn(p[a], p[b], q) >= 0.0 && turn(p[b], p[c], q) >= 0.0 && turn(p[c], p[a], q) >= 0.0
        });
        // (a drawing that crosses itself has no ear left: then any corner goes, rather than looping for ever)
        if clear || misses > 2 * n {
            out.push([a, b, c]);
            left.remove(i % n);
            misses = 0;
        } else {
            i += 1;
            misses += 1;
        }
        i %= left.len();
    }
    if left.len() == 3 {
        out.push([left[0], left[1], left[2]]);
    }
    out
}

/// The flat face of a shape with its holes, as triangles.
fn cap(outer: &[P], holes: &[&Vec<P>]) -> Vec<[P; 3]> {
    let mut ring: Vec<P> = outer.to_vec();
    let mut holes: Vec<&Vec<P>> = holes.to_vec();
    // each hole is joined to the outline by a cut from its rightmost corner, the rightmost hole first
    let right = |h: &Vec<P>| h.iter().fold(f32::MIN, |m, p| m.max(p[0]));
    holes.sort_by(|a, b| right(b).total_cmp(&right(a)));
    for h in holes {
        let from = (0..h.len()).max_by(|&i, &j| h[i][0].total_cmp(&h[j][0])).unwrap_or(0);
        let m = h[from];
        let crosses = |a: P, b: P, c: P, d: P| {
            let side = |p: P, q: P, r: P| (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
            side(a, b, c) * side(a, b, d) < 0.0 && side(c, d, a) * side(c, d, b) < 0.0
        };
        let free = |to: P| (0..ring.len()).all(|i| !crosses(m, to, ring[i], ring[(i + 1) % ring.len()])) && (0..h.len()).all(|i| !crosses(m, to, h[i], h[(i + 1) % h.len()]));
        let dist = |p: P| (p[0] - m[0]).powi(2) + (p[1] - m[1]).powi(2);
        let to = (0..ring.len()).filter(|&i| free(ring[i])).min_by(|&i, &j| dist(ring[i]).total_cmp(&dist(ring[j]))).unwrap_or(0);
        let mut joined = ring[..=to].to_vec();
        joined.extend((0..=h.len()).map(|k| h[(from + k) % h.len()]));
        joined.extend_from_slice(&ring[to..]);
        ring = joined;
    }
    ears(&ring).iter().map(|t| t.map(|i| ring[i])).collect()
}

/// The outlines given thickness along z, their edges rounded.
fn extrude(rings: &[Vec<P>], depth: f32, bevel: f32) -> Soup {
    // a ring inside an odd number of others is a hole; outlines are wound one way and holes the other, so that the shape
    // is on the left of every ring
    let rings: Vec<(Vec<P>, bool)> = rings.iter().enumerate().filter(|(_, r)| r.len() > 2 && area(r).abs() > 1e-5).map(|(i, r)| {
        let hole = rings.iter().enumerate().filter(|(j, o)| *j != i && o.len() > 2 && inside(r[0], o)).count() % 2 == 1;
        let mut r = r.clone();
        if (area(&r) < 0.0) != hole {
            r.reverse();
        }
        (r, hole)
    }).collect();
    let half = depth * 0.5;
    // (a narrow wall between two outlines, as of a ring, takes only a rounding it has room for: the two insets must not
    // cross)
    let mut gap = f32::MAX;
    for (i, (a, _)) in rings.iter().enumerate() {
        for (b, _) in rings.iter().skip(i + 1) {
            for p in a.iter().step_by((a.len() / 64).max(1)) {
                gap = gap.min(ring_distance(*p, b).abs());
            }
        }
    }
    let round = (bevel.clamp(0.0, 1.0) * 0.16).min(half * 0.95).min(gap * 0.45);
    // the profile of the edge: (how far in, how high), from the back face to the front one
    let steps = if round > 1e-3 { 5 } else { 0 };
    let mut profile: Vec<(f32, f32)> = Vec::new();
    for i in 0..=steps {
        let a = if steps == 0 { 0.0 } else { PI / 2.0 * (1.0 - i as f32 / steps as f32) };
        profile.push((round * (1.0 - a.cos()), -half + round * (1.0 - a.sin())));
    }
    for i in 0..=steps {
        let a = if steps == 0 { 0.0 } else { PI / 2.0 * i as f32 / steps as f32 };
        profile.push((round * (1.0 - a.cos()), half - round * (1.0 - a.sin())));
    }
    if steps == 0 {
        profile = vec![(0.0, -half), (0.0, half)];
    }
    let mut m = Soup::default();
    let shifted: Vec<Vec<Vec<P>>> = rings.iter().map(|(r, _)| profile.iter().map(|&(d, _)| inset(r, d)).collect()).collect();
    for lines in &shifted {
        for k in 0..profile.len() - 1 {
            let n = lines[0].len();
            for i in 0..n {
                let j = (i + 1) % n;
                let at = |k: usize, i: usize| [lines[k][i][0], lines[k][i][1], profile[k].1];
                m.quad(at(k, i), at(k, j), at(k + 1, j), at(k + 1, i));
            }
        }
    }
    let face: Vec<&Vec<P>> = shifted.iter().map(|l| &l[l.len() - 1]).collect();
    for (i, (ring, hole)) in rings.iter().enumerate() {
        if *hole {
            continue;
        }
        // (its holes: those inside it and inside no smaller outline within it)
        let holes: Vec<&Vec<P>> = rings.iter().enumerate().filter(|(_, (h, is))| {
            *is && inside(h[0], ring) && !rings.iter().enumerate().any(|(k, (o, ho))| !*ho && k != i && inside(h[0], o) && inside(o[0], ring))
        }).map(|(k, _)| face[k]).collect();
        for t in cap(face[i], &holes) {
            m.tri([t[0][0], t[0][1], half], [t[1][0], t[1][1], half], [t[2][0], t[2][1], half]);
            m.tri([t[0][0], t[0][1], -half], [t[2][0], t[2][1], -half], [t[1][0], t[1][1], -half]);
        }
    }
    m
}

/// Balls that run into each other: the surface of their smooth union, found cell by cell.
fn blobs(s: &Solid) -> Mesh {
    let mut state = s.seed.wrapping_mul(2654435761).wrapping_add(12345);
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state as f32 / u32::MAX as f32
    };
    let count = s.count.clamp(1, 9);
    let balls: Vec<(V, f32)> = (0..count).map(|i| {
        if i == 0 {
            return ([0.0, 0.0, 0.0], if count == 1 { 0.85 } else { 0.48 });
        }
        let a = TAU * (i as f32 / (count - 1) as f32) + next() * 1.2;
        let r = 0.18 + next() * 0.14;
        let d = (0.92 - r) * (0.7 + 0.3 * next());
        ([d * a.cos(), d * a.sin(), (next() - 0.5) * 0.3], r)
    }).collect();
    let k = 0.02 + s.merge.clamp(0.0, 1.0) * 0.4;
    let field = |p: V| {
        balls.iter().fold(f32::MAX, |d, (c, r)| {
            let e = dot(sub(p, *c), sub(p, *c)).sqrt() - r;
            let h = (k - (d - e).abs()).max(0.0) / k;
            d.min(e) - h * h * k * 0.25
        })
    };
    surface(field, 80, 1.25)
}

/// The surface where `field` is zero, by marching through tetrahedra of a grid of `n` cells reaching `half` each way.
/// (the normals are the slope of the field, not of the triangles: the surface is smooth however coarse the grid)
fn surface(field: impl Fn(V) -> f32, n: usize, half: f32) -> Mesh {
    let step = 2.0 * half / n as f32;
    let pos = |i: usize, j: usize, k: usize| [i, j, k].map(|v| -half + v as f32 * step);
    let m = n + 1;
    let values: Vec<f32> = (0..m * m * m).map(|i| field(pos(i % m, i / m % m, i / m / m))).collect();
    let mut out = Soup::default();
    // the six tetrahedra of a cube, round its long diagonal
    const TETS: [[usize; 4]; 6] = [[0, 5, 1, 6], [0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6]];
    const CORNERS: [[usize; 3]; 8] = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]];
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let c = CORNERS.map(|o| (pos(x + o[0], y + o[1], z + o[2]), values[x + o[0] + m * (y + o[1] + m * (z + o[2]))]));
                if c.iter().all(|v| v.1 < 0.0) || c.iter().all(|v| v.1 >= 0.0) {
                    continue;
                }
                for t in TETS {
                    let (neg, pos): (Vec<usize>, Vec<usize>) = t.iter().partition(|&&i| c[i].1 < 0.0);
                    let cut = |a: usize, b: usize| add(c[a].0, mul(sub(c[b].0, c[a].0), c[a].1 / (c[a].1 - c[b].1)));
                    match (neg.len(), pos.len()) {
                        (1, 3) => out.tri(cut(neg[0], pos[0]), cut(neg[0], pos[1]), cut(neg[0], pos[2])),
                        (3, 1) => out.tri(cut(neg[0], pos[0]), cut(neg[1], pos[0]), cut(neg[2], pos[0])),
                        (2, 2) => out.quad(cut(neg[0], pos[0]), cut(neg[0], pos[1]), cut(neg[1], pos[1]), cut(neg[1], pos[0])),
                        _ => {}
                    }
                }
            }
        }
    }
    // wound outwards, so that the smoothing does not fight itself
    for t in &mut out.0 {
        let n = cross(sub(t[1], t[0]), sub(t[2], t[0]));
        let middle = mul(add(add(t[0], t[1]), t[2]), 1.0 / 3.0);
        if field(add(middle, mul(unit(n), step * 0.2))) < field(middle) {
            t.swap(1, 2);
        }
    }
    let e = step * 0.3;
    let slope = |p: V| unit([0, 1, 2].map(|k| {
        let mut a = p;
        let mut b = p;
        a[k] += e;
        b[k] -= e;
        field(a) - field(b)
    }));
    let normals = out.0.iter().map(|t| t.map(slope)).collect();
    Mesh { corners: out.0, normals, part: Vec::new(), under: Vec::new() }
}

/// The closed outlines of a drawing (for an extrusion), fitted into -0.9 .. 0.9 with y up; with where their middle is and
/// how wide they are, as fractions of the drawing (the middle from its centre).
pub fn outlines(svg: &str) -> Option<(Vec<Vec<P>>, P, f32)> {
    let tree = crate::svgedit::parse_tree(svg)?;
    let mut rings = Vec::new();
    walk(tree.root(), &mut rings);
    let (lo, hi) = rings.iter().flatten().fold(([f32::MAX; 2], [f32::MIN; 2]), |(lo, hi), p: &P| ([lo[0].min(p[0]), lo[1].min(p[1])], [hi[0].max(p[0]), hi[1].max(p[1])]));
    let wide = (hi[0] - lo[0]).max(hi[1] - lo[1]);
    if rings.is_empty() || wide <= 0.0 {
        return None;
    }
    let k = 1.8 / wide;
    let middle = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0];
    let (w, h) = (tree.size().width(), tree.size().height());
    let side = w.max(h);
    let place = [(middle[0] - w / 2.0) / side, (middle[1] - h / 2.0) / side];
    for ring in &mut rings {
        for p in ring.iter_mut() {
            *p = [(p[0] - middle[0]) * k, (middle[1] - p[1]) * k];
        }
        // (corners closer than the eye tells apart make thin slivers)
        ring.dedup_by(|a, b| (a[0] - b[0]).hypot(a[1] - b[1]) < 0.012);
        if ring.len() > 1 && (ring[0][0] - ring[ring.len() - 1][0]).hypot(ring[0][1] - ring[ring.len() - 1][1]) < 0.012 {
            ring.pop();
        }
    }
    rings.retain(|r| r.len() > 2);
    (!rings.is_empty()).then_some((rings, place, wide / side))
}

fn walk(g: &usvg::Group, out: &mut Vec<Vec<P>>) {
    for node in g.children() {
        match node {
            usvg::Node::Group(g) => walk(g, out),
            usvg::Node::Path(path) => {
                let t = path.abs_transform();
                let map = |x: f32, y: f32| [t.sx * x + t.kx * y + t.tx, t.ky * x + t.sy * y + t.ty];
                let mut now: Vec<P> = Vec::new();
                let mut keep = |ring: &mut Vec<P>| {
                    if ring.len() > 2 {
                        out.push(std::mem::take(ring));
                    }
                    ring.clear();
                };
                for s in path.data().segments() {
                    let from = now.last().copied().unwrap_or([0.0, 0.0]);
                    match s {
                        PathSegment::MoveTo(p) => {
                            keep(&mut now);
                            now.push(map(p.x, p.y));
                        }
                        PathSegment::LineTo(p) => now.push(map(p.x, p.y)),
                        PathSegment::QuadTo(c, p) => {
                            let (c, p) = (map(c.x, c.y), map(p.x, p.y));
                            for k in 1..=10 {
                                let (t, u) = (k as f32 / 10.0, 1.0 - k as f32 / 10.0);
                                now.push([0, 1].map(|i| u * u * from[i] + 2.0 * u * t * c[i] + t * t * p[i]));
                            }
                        }
                        PathSegment::CubicTo(c, d, p) => {
                            let (c, d, p) = (map(c.x, c.y), map(d.x, d.y), map(p.x, p.y));
                            for k in 1..=12 {
                                let (t, u) = (k as f32 / 12.0, 1.0 - k as f32 / 12.0);
                                now.push([0, 1].map(|i| u * u * u * from[i] + 3.0 * u * u * t * c[i] + 3.0 * u * t * t * d[i] + t * t * t * p[i]));
                            }
                        }
                        PathSegment::Close => {}
                    }
                }
                keep(&mut now);
            }
            _ => {}
        }
    }
}

// ------------------------------------------------------------------------------------------------------- models from files

const MOST_FACES: usize = 40_000;

/// The corners and triangles of an OBJ, STL, GLB or glTF file, centred and fitted into the ball of radius 1.
pub fn import(path: &Path) -> Result<(Vec<V>, Vec<[u32; 3]>), Error> {
    let data = std::fs::read(path)?;
    if data.len() > 80 << 20 {
        return Err(Error::TooBig("The model file is larger than 80 MB.".into()));
    }
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    let (points, faces) = match ext.as_str() {
        "obj" => obj(&String::from_utf8_lossy(&data)),
        "stl" => stl(&data),
        "glb" | "gltf" => gltf(&data, path.parent())?,
        _ => return Err(Error::Unsupported("Only OBJ, STL, GLB and glTF models are read.".into())),
    };
    fit(points, faces)
}

fn fit(mut points: Vec<V>, mut faces: Vec<[u32; 3]>) -> Result<(Vec<V>, Vec<[u32; 3]>), Error> {
    faces.retain(|f| f.iter().all(|&i| (i as usize) < points.len() && points[i as usize].iter().all(|v| v.is_finite())));
    if faces.is_empty() {
        return Err(Error::Unsupported("No triangles were found in the model.".into()));
    }
    let used = faces.iter().flatten().map(|&i| points[i as usize]);
    let (lo, hi) = used.fold(([f32::MAX; 3], [f32::MIN; 3]), |(lo, hi), p| ([0, 1, 2].map(|i| lo[i].min(p[i])), [0, 1, 2].map(|i| hi[i].max(p[i]))));
    let middle = mul(add(lo, hi), 0.5);
    let r = faces.iter().flatten().map(|&i| { let d = sub(points[i as usize], middle); dot(d, d) }).fold(0.0f32, f32::max).sqrt().max(1e-9);
    for p in &mut points {
        *p = mul(sub(*p, middle), 1.0 / r);
    }
    // corners that fall into one cell of a grid become one; the grid is coarser until the model is small enough
    let mut cells = 2048.0f32;
    loop {
        let mut seen: HashMap<[i32; 3], u32> = HashMap::new();
        let (mut out, mut sums): (Vec<[u32; 3]>, Vec<V>) = (Vec::new(), Vec::new());
        let mut counts: Vec<f32> = Vec::new();
        for f in &faces {
            let t = f.map(|i| {
                let p = points[i as usize];
                let id = *seen.entry(p.map(|v| (v * cells).round() as i32)).or_insert_with(|| {
                    sums.push([0.0; 3]);
                    counts.push(0.0);
                    sums.len() as u32 - 1
                });
                sums[id as usize] = add(sums[id as usize], p);
                counts[id as usize] += 1.0;
                id
            });
            if t[0] != t[1] && t[1] != t[2] && t[0] != t[2] {
                out.push(t);
            }
        }
        if out.len() <= MOST_FACES || cells < 12.0 {
            let round = |v: f32| (v * 10000.0).round() / 10000.0;
            return Ok((sums.iter().zip(&counts).map(|(s, c)| mul(*s, 1.0 / c).map(round)).collect(), out));
        }
        cells *= 0.75;
    }
}

fn obj(text: &str) -> (Vec<V>, Vec<[u32; 3]>) {
    let (mut points, mut faces) = (Vec::new(), Vec::new());
    for line in text.lines() {
        let mut words = line.split_whitespace();
        match words.next() {
            Some("v") => {
                let v: Vec<f32> = words.take(3).filter_map(|w| w.parse().ok()).collect();
                if let [x, y, z] = v[..] {
                    points.push([x, y, z]);
                }
            }
            Some("f") => {
                let n = points.len() as i64;
                let f: Vec<u32> = words.filter_map(|w| w.split('/').next()?.parse::<i64>().ok()).map(|i| if i < 0 { n + i } else { i - 1 } as u32).collect();
                faces.extend((1..f.len().saturating_sub(1)).map(|i| [f[0], f[i], f[i + 1]]));
            }
            _ => {}
        }
    }
    (points, faces)
}

fn stl(data: &[u8]) -> (Vec<V>, Vec<[u32; 3]>) {
    let count = data.get(80..84).map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize);
    let points: Vec<V> = if data.len() == 84 + count.saturating_mul(50) {
        data[84..].chunks_exact(50).flat_map(|t| (0..3).map(move |c| [0, 1, 2].map(|i| { let at = 12 + c * 12 + i * 4; f32::from_le_bytes([t[at], t[at + 1], t[at + 2], t[at + 3]]) }))).collect()
    } else {
        String::from_utf8_lossy(data).lines().filter_map(|l| {
            let v: Vec<f32> = l.trim().strip_prefix("vertex")?.split_whitespace().filter_map(|w| w.parse().ok()).collect();
            (v.len() == 3).then(|| [v[0], v[1], v[2]])
        }).collect()
    };
    // (STL files have z up)
    let points: Vec<V> = points.iter().map(|p| [p[0], p[2], -p[1]]).collect();
    let faces = (0..points.len() as u32 / 3).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect();
    (points, faces)
}

fn gltf(data: &[u8], dir: Option<&Path>) -> Result<(Vec<V>, Vec<[u32; 3]>), Error> {
    use serde_json::Value;
    let bad = || damaged("The glTF file is not complete.");
    let word = |at: usize| data.get(at..at + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize);
    let (json, binary): (&[u8], Option<&[u8]>) = if data.starts_with(b"glTF") {
        let len = word(12).ok_or_else(bad)?;
        let json = data.get(20..20 + len).ok_or_else(bad)?;
        let next = 20 + len;
        (json, word(next).and_then(|l| data.get(next + 8..next + 8 + l)))
    } else {
        (data, None)
    };
    let doc: Value = serde_json::from_slice(json).map_err(|e| damaged(e.to_string()))?;
    let int = |v: &Value| v.as_u64().map(|v| v as usize);
    let buffers: Vec<Vec<u8>> = doc["buffers"].as_array().ok_or_else(bad)?.iter().map(|b| match b["uri"].as_str() {
        None => binary.map(|b| b.to_vec()).unwrap_or_default(),
        Some(u) if u.starts_with("data:") => base64(u.split_once(',').map_or("", |s| s.1)),
        // (a file next to the model only, never somewhere else on the disk)
        Some(u) => dir.filter(|_| !u.contains("..") && !u.starts_with('/')).and_then(|d| std::fs::read(d.join(u)).ok()).unwrap_or_default(),
    }).collect();
    // the numbers of accessor `i`, `wide` to an item
    let read = |i: usize, wide: usize| -> Option<Vec<f64>> {
        let a = &doc["accessors"][i];
        let view = &doc["bufferViews"][int(&a["bufferView"])?];
        let buf = buffers.get(int(&view["buffer"])?)?;
        let kind = int(&a["componentType"])?;
        let size = match kind { 5120 | 5121 => 1, 5122 | 5123 => 2, 5125 | 5126 => 4, _ => return None };
        let start = int(&view["byteOffset"]).unwrap_or(0) + int(&a["byteOffset"]).unwrap_or(0);
        let stride = int(&view["byteStride"]).unwrap_or(size * wide);
        let count = int(&a["count"])?;
        if count > 3_000_000 {
            return None;
        }
        let mut out = Vec::with_capacity(count * wide);
        for k in 0..count {
            for c in 0..wide {
                let at = start + k * stride + c * size;
                let b = buf.get(at..at + size)?;
                out.push(match kind {
                    5121 => b[0] as f64,
                    5123 => u16::from_le_bytes([b[0], b[1]]) as f64,
                    5125 => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
                    5126 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
                    5122 => i16::from_le_bytes([b[0], b[1]]) as f64,
                    _ => b[0] as i8 as f64,
                });
            }
        }
        Some(out)
    };
    let (mut points, mut faces): (Vec<V>, Vec<[u32; 3]>) = (Vec::new(), Vec::new());
    // every node with a mesh, under the places of its parents (column-major 4x4)
    type M = [f32; 16];
    let times = |a: &M, b: &M| -> M { std::array::from_fn(|i| (0..4).map(|k| a[k * 4 + i % 4] * b[i / 4 * 4 + k]).sum()) };
    let local = |n: &Value| -> M {
        let list = |v: &Value, d: &[f32]| -> Vec<f32> { v.as_array().map(|a| a.iter().filter_map(|x| x.as_f64().map(|x| x as f32)).collect()).filter(|a: &Vec<f32>| a.len() == d.len()).unwrap_or_else(|| d.to_vec()) };
        if let Some(m) = n["matrix"].as_array().filter(|m| m.len() == 16) {
            return std::array::from_fn(|i| m[i].as_f64().unwrap_or(0.0) as f32);
        }
        let (t, q, s) = (list(&n["translation"], &[0.0, 0.0, 0.0]), list(&n["rotation"], &[0.0, 0.0, 0.0, 1.0]), list(&n["scale"], &[1.0, 1.0, 1.0]));
        let (x, y, z, w) = (q[0], q[1], q[2], q[3]);
        [
            (1.0 - 2.0 * (y * y + z * z)) * s[0], 2.0 * (x * y + z * w) * s[0], 2.0 * (x * z - y * w) * s[0], 0.0,
            2.0 * (x * y - z * w) * s[1], (1.0 - 2.0 * (x * x + z * z)) * s[1], 2.0 * (y * z + x * w) * s[1], 0.0,
            2.0 * (x * z + y * w) * s[2], 2.0 * (y * z - x * w) * s[2], (1.0 - 2.0 * (x * x + y * y)) * s[2], 0.0,
            t[0], t[1], t[2], 1.0,
        ]
    };
    let nodes = doc["nodes"].as_array().cloned().unwrap_or_default();
    let children: Vec<usize> = nodes.iter().flat_map(|n| n["children"].as_array().cloned().unwrap_or_default()).filter_map(|c| int(&c)).collect();
    let identity: M = std::array::from_fn(|i| (i % 5 == 0) as u8 as f32);
    let mut todo: Vec<(usize, M, u32)> = (0..nodes.len()).filter(|i| !children.contains(i)).map(|i| (i, identity, 0)).collect();
    while let Some((i, parent, deep)) = todo.pop() {
        let Some(node) = nodes.get(i) else { continue };
        let m = times(&parent, &local(node));
        if deep < 32 {
            todo.extend(node["children"].as_array().into_iter().flatten().filter_map(int).map(|c| (c, m, deep + 1)));
        }
        let Some(mesh) = int(&node["mesh"]) else { continue };
        for prim in doc["meshes"][mesh]["primitives"].as_array().into_iter().flatten() {
            if int(&prim["mode"]).unwrap_or(4) != 4 {
                continue;
            }
            let Some(pos) = int(&prim["attributes"]["POSITION"]).and_then(|a| read(a, 3)) else { continue };
            let base = points.len() as u32;
            points.extend(pos.chunks_exact(3).map(|p| {
                let p = [p[0] as f32, p[1] as f32, p[2] as f32];
                [0, 1, 2].map(|r| m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r])
            }));
            let index: Vec<u32> = match int(&prim["indices"]).and_then(|a| read(a, 1)) {
                Some(v) => v.iter().map(|&v| v as u32).collect(),
                None => (0..points.len() as u32 - base).collect(),
            };
            faces.extend(index.chunks_exact(3).map(|t| [base + t[0], base + t[1], base + t[2]]));
            if faces.len() > 2_000_000 {
                return Err(Error::TooBig("The model has more than two million triangles.".into()));
            }
        }
    }
    Ok((points, faces))
}

fn base64(text: &str) -> Vec<u8> {
    let (mut out, mut bits, mut have) = (Vec::new(), 0u32, 0);
    for c in text.bytes() {
        let v = match c { b'A'..=b'Z' => c - b'A', b'a'..=b'z' => c - b'a' + 26, b'0'..=b'9' => c - b'0' + 52, b'+' => 62, b'/' => 63, _ => continue };
        bits = bits << 6 | v as u32;
        have += 6;
        if have >= 8 {
            have -= 8;
            out.push((bits >> have) as u8);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn obj_stl_and_glb_are_read_and_fitted() {
        let dir = std::env::temp_dir().join(format!("memrium-solid-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.obj"), "v 0 0 0\nv 10 0 0\nv 10 10 0\nv 0 10 0\nf 1 2 3 4\n").unwrap();
        let (p, f) = import(&dir.join("a.obj")).unwrap();
        assert_eq!((p.len(), f.len()), (4, 2));
        assert!(p.iter().all(|v| dot(*v, *v) <= 1.001));
        std::fs::write(dir.join("a.stl"), "solid a\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid\n").unwrap();
        assert_eq!(import(&dir.join("a.stl")).unwrap().1.len(), 1);
        let json = br#"{"buffers":[{"byteLength":36}],"bufferViews":[{"buffer":0,"byteLength":36}],"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],"nodes":[{"mesh":0,"scale":[2,2,2]}]}"#.to_vec();
        let bin: Vec<u8> = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut glb = b"glTF".to_vec();
        for v in [2, (28 + json.len() + bin.len()) as u32, json.len() as u32, 0x4E4F534A] {
            glb.extend(v.to_le_bytes());
        }
        glb.extend(&json);
        glb.extend((bin.len() as u32).to_le_bytes());
        glb.extend(0x004E4942u32.to_le_bytes());
        glb.extend(&bin);
        std::fs::write(dir.join("a.glb"), glb).unwrap();
        assert_eq!(import(&dir.join("a.glb")).unwrap().1.len(), 1);
        assert!(import(&dir.join("a.txt")).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }
}
