//! The prototype's test: a knot of many triangles in a bounding-volume tree, traced per pixel (a camera ray and a
//! shadow ray) by one kernel, on the processor and on every graphics card; the pictures are compared and timed.
//!
//! `cargo run --release -p biformis --example bvh [out-dir]` (env: W, H, TRIS = triangles in thousands, RUNS)

#[biformis::module]
mod tracer {
    use biformis::{v3, V3};

    pub const STACK: usize = 48;

    #[derive(Clone, Copy)]
    pub struct Hit {
        pub t: f32,
        pub k: u32,
    }

    fn vertex(tris: &[f32], k: u32, c: u32) -> V3 {
        let b = (k * 9 + c * 3) as usize;
        v3(tris[b], tris[b + 1], tris[b + 2])
    }

    /// Where the ray enters the box of `node` (infinity if it misses it, or enters it beyond `far`).
    fn enter(bounds: &[f32], node: u32, o: V3, inv: V3, far: f32) -> f32 {
        let b = (node * 6) as usize;
        let lo = (v3(bounds[b], bounds[b + 1], bounds[b + 2]) - o) * inv;
        let hi = (v3(bounds[b + 3], bounds[b + 4], bounds[b + 5]) - o) * inv;
        let a = lo.min(hi);
        let z = lo.max(hi);
        let near = a.x.max(a.y).max(a.z).max(0.0);
        let leave = z.x.min(z.y).min(z.z).min(far);
        if near <= leave {
            near
        } else {
            f32::INFINITY
        }
    }

    /// Möller-Trumbore: the nearer of `best` and triangle `k`.
    fn triangle(tris: &[f32], k: u32, o: V3, d: V3, best: Hit) -> Hit {
        let a = vertex(tris, k, 0);
        let e1 = vertex(tris, k, 1) - a;
        let e2 = vertex(tris, k, 2) - a;
        let p = d.cross(e2);
        let det = e1.dot(p);
        if det.abs() < 1e-12 {
            return best;
        }
        let inv = 1.0 / det;
        let s = o - a;
        let u = s.dot(p) * inv;
        if u < 0.0 || u > 1.0 {
            return best;
        }
        let q = s.cross(e1);
        let v = d.dot(q) * inv;
        if v < 0.0 || u + v > 1.0 {
            return best;
        }
        let t = e2.dot(q) * inv;
        if t > 1e-4 && t < best.t {
            Hit { t, k }
        } else {
            best
        }
    }

    /// The nearest triangle along the ray: the tree walked nearer child first.
    fn trace(tris: &[f32], bounds: &[f32], links: &[u32], o: V3, d: V3) -> Hit {
        let inv = v3(1.0 / d.x, 1.0 / d.y, 1.0 / d.z);
        let mut best = Hit { t: f32::INFINITY, k: u32::MAX };
        let mut stack = [0u32; STACK];
        let mut sp: u32 = 0;
        let mut node: u32 = 0;
        if enter(bounds, 0, o, inv, best.t) == f32::INFINITY {
            return best;
        }
        loop {
            let first = links[(node * 2) as usize];
            let count = links[(node * 2 + 1) as usize];
            if count > 0 {
                for j in 0..count {
                    best = triangle(tris, first + j, o, d, best);
                }
            } else {
                let tl = enter(bounds, first, o, inv, best.t);
                let tr = enter(bounds, first + 1, o, inv, best.t);
                let hl = tl < f32::INFINITY;
                let hr = tr < f32::INFINITY;
                if hl && hr {
                    if sp < STACK as u32 {
                        if tl <= tr {
                            node = first;
                            stack[sp as usize] = first + 1;
                        } else {
                            node = first + 1;
                            stack[sp as usize] = first;
                        }
                        sp += 1;
                        continue;
                    }
                } else if hl {
                    node = first;
                    continue;
                } else if hr {
                    node = first + 1;
                    continue;
                }
            }
            if sp == 0 {
                break;
            }
            sp -= 1;
            node = stack[sp as usize];
        }
        best
    }

    fn pack(r: f32, g: f32, b: f32) -> u32 {
        let r8 = (r.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
        let g8 = (g.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
        let b8 = (b.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
        r8 | (g8 << 8) | (b8 << 16) | (255u32 << 24)
    }

    #[kernel]
    pub fn shade(i: u32, tris: &[f32], bounds: &[f32], links: &[u32], w: u32, h: u32, turn: f32) -> u32 {
        let px = (i % w) as f32 + 0.5;
        let py = (i / w) as f32 + 0.5;
        let eye = v3(turn.sin() * 2.6, 0.9, turn.cos() * 2.6);
        let fwd = (v3(0.0, 0.0, 0.0) - eye).normalize();
        let right = fwd.cross(v3(0.0, 1.0, 0.0)).normalize();
        let up = right.cross(fwd);
        let aspect = w as f32 / h as f32;
        let sx = (px / w as f32 * 2.0 - 1.0) * aspect;
        let sy = 1.0 - py / h as f32 * 2.0;
        let mut d = (fwd * 1.8 + right * sx + up * sy).normalize();
        // no zero components, so 1/d is a number
        if d.x.abs() < 1e-7 {
            d.x = 1e-7;
        }
        if d.y.abs() < 1e-7 {
            d.y = 1e-7;
        }
        if d.z.abs() < 1e-7 {
            d.z = 1e-7;
        }
        let hit = trace(tris, bounds, links, eye, d);
        if hit.k == u32::MAX {
            let g = 0.16 + 0.08 * sy;
            return pack(g, g, g * 1.25);
        }
        let a = vertex(tris, hit.k, 0);
        let n = (vertex(tris, hit.k, 1) - a).cross(vertex(tris, hit.k, 2) - a).normalize();
        let n = if n.dot(d) > 0.0 { -n } else { n };
        let light = v3(0.45, 0.8, 0.4).normalize();
        let lambert = n.dot(light).max(0.0);
        let p = eye + d * hit.t + n * 1e-3;
        let shadow = trace(tris, bounds, links, p, light);
        let lit = if shadow.k == u32::MAX { lambert } else { 0.0 };
        let col = n * 0.35 + V3::splat(0.6);
        let c = col * (0.18 + 0.82 * lit);
        pack(c.x, c.y, c.z)
    }
}

use biformis::{v3, Device, V3};
use std::time::Instant;

/// A (2,3) torus knot as a tube: `u` steps along it, `v` round it.
fn knot(u: usize, v: usize) -> Vec<[V3; 3]> {
    let at = |t: f32| {
        let r = (3.0 * t).cos() + 2.0;
        v3(r * (2.0 * t).cos(), -(3.0 * t).sin(), r * (2.0 * t).sin()) * 0.34
    };
    let tau = std::f32::consts::TAU;
    let mut pts = vec![];
    for i in 0..u {
        let t = i as f32 / u as f32 * tau;
        let c = at(t);
        let tan = (at(t + 1e-3) - at(t - 1e-3)).normalize();
        let side = tan.cross(v3(0.0, 1.0, 0.0)).normalize();
        let up = side.cross(tan);
        for j in 0..v {
            let a = j as f32 / v as f32 * tau;
            pts.push(c + (side * a.cos() + up * a.sin()) * 0.13);
        }
    }
    let p = |i: usize, j: usize| pts[(i % u) * v + j % v];
    let mut tris = vec![];
    for i in 0..u {
        for j in 0..v {
            tris.push([p(i, j), p(i + 1, j), p(i + 1, j + 1)]);
            tris.push([p(i, j), p(i + 1, j + 1), p(i, j + 1)]);
        }
    }
    tris
}

/// A bounding-volume tree, flattened: 6 floats of box per node, and (first child or first triangle, triangle count)
/// per node; the two children of a node are next to each other.
fn tree(tris: &[[V3; 3]]) -> (Vec<f32>, Vec<f32>, Vec<u32>) {
    struct Node {
        lo: V3,
        hi: V3,
        first: u32,
        count: u32,
    }
    let mut order: Vec<u32> = (0..tris.len() as u32).collect();
    let centre = |k: u32| (tris[k as usize][0] + tris[k as usize][1] + tris[k as usize][2]) * (1.0 / 3.0);
    let bounds = |ks: &[u32]| {
        let mut lo = V3::splat(f32::MAX);
        let mut hi = V3::splat(f32::MIN);
        for &k in ks {
            for p in tris[k as usize] {
                lo = lo.min(p);
                hi = hi.max(p);
            }
        }
        (lo, hi)
    };
    let (lo, hi) = bounds(&order);
    let mut nodes = vec![Node { lo, hi, first: 0, count: tris.len() as u32 }];
    let mut todo = vec![0usize];
    while let Some(n) = todo.pop() {
        let (first, count) = (nodes[n].first as usize, nodes[n].count as usize);
        if count <= 4 {
            continue;
        }
        let ks = &mut order[first..first + count];
        let (clo, chi) = ks.iter().fold((V3::splat(f32::MAX), V3::splat(f32::MIN)), |(a, b), &k| (a.min(centre(k)), b.max(centre(k))));
        let e = chi - clo;
        let axis = if e.x >= e.y && e.x >= e.z { 0 } else if e.y >= e.z { 1 } else { 2 };
        let key = |k: &u32| {
            let c = centre(*k);
            [c.x, c.y, c.z][axis]
        };
        let half = count / 2;
        ks.select_nth_unstable_by(half, |a, b| key(a).total_cmp(&key(b)));
        let (llo, lhi) = bounds(&ks[..half]);
        let (rlo, rhi) = bounds(&ks[half..]);
        let left = nodes.len();
        nodes.push(Node { lo: llo, hi: lhi, first: first as u32, count: half as u32 });
        nodes.push(Node { lo: rlo, hi: rhi, first: (first + half) as u32, count: (count - half) as u32 });
        nodes[n].first = left as u32;
        nodes[n].count = 0;
        todo.push(left);
        todo.push(left + 1);
    }
    let flat: Vec<f32> = order.iter().flat_map(|&k| tris[k as usize].iter().flat_map(|p| [p.x, p.y, p.z])).collect();
    let boxes = nodes.iter().flat_map(|n| [n.lo.x, n.lo.y, n.lo.z, n.hi.x, n.hi.y, n.hi.z]).collect();
    let links = nodes.iter().flat_map(|n| [n.first, n.count]).collect();
    (flat, boxes, links)
}

fn env(name: &str, or: u32) -> u32 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(or)
}

fn main() {
    let out = std::env::args().nth(1).unwrap_or_else(|| ".".into());
    let (w, h) = (env("W", 1280), env("H", 800));
    let runs = env("RUNS", 3);
    let thousands = env("TRIS", 200) as usize;
    let v = 48;
    let u = (thousands * 1000 / (2 * v)).max(8);
    let t = Instant::now();
    let mesh = knot(u, v);
    let (tris, boxes, links) = tree(&mesh);
    println!("{} triangles, {} nodes, built in {:.0} ms", mesh.len(), links.len() / 2, t.elapsed().as_secs_f64() * 1e3);
    println!("{}x{} pixels, 2 rays each", w, h);

    let mut devices = vec![Device::cpu()];
    devices.extend(Device::gpus());
    let mut reference: Option<Vec<u32>> = None;
    for (k, dev) in devices.iter().enumerate() {
        // the first call on a card makes its pipeline and sends the scene; the timed calls after it do neither
        let t = Instant::now();
        let mut pic = tracer::shade::run(dev, w * h, &tris, &boxes, &links, w, h, 0.6);
        let first = t.elapsed();
        let mut best = f64::MAX;
        for _ in 0..runs {
            let t = Instant::now();
            pic = tracer::shade::run(dev, w * h, &tris, &boxes, &links, w, h, 0.6);
            best = best.min(t.elapsed().as_secs_f64());
        }
        let mrays = (w * h * 2) as f64 / best / 1e6;
        let mut line = format!("{:<52} first {:>7.1} ms   best {:>7.1} ms   {:>7.1} Mrays/s", dev.name(), first.as_secs_f64() * 1e3, best * 1e3, mrays);
        if let biformis::Device::Gpu(g) = dev {
            let tm = *g.last.lock().unwrap();
            line += &format!("   (send {:.1}, run {:.1}, read {:.1} ms)", tm.send.as_secs_f64() * 1e3, tm.run.as_secs_f64() * 1e3, tm.read.as_secs_f64() * 1e3);
        }
        println!("{line}");
        match &reference {
            None => reference = Some(pic.clone()),
            Some(r) => {
                let mut off = 0;
                let mut worst = 0;
                for (a, b) in r.iter().zip(&pic) {
                    let d = (0..3).map(|s| ((a >> (8 * s)) as i32 & 255).abs_diff((b >> (8 * s)) as i32 & 255)).max().unwrap();
                    worst = worst.max(d);
                    if d > 2 {
                        off += 1;
                    }
                }
                println!("    against the processor: {off} of {} pixels differ by more than 2/255 ({:.4} %), the most is {worst}/255", r.len(), off as f64 * 100.0 / r.len() as f64);
            }
        }
        let bytes: Vec<u8> = pic.iter().flat_map(|p| p.to_le_bytes()).collect();
        let path = format!("{out}/bvh-{k}.png");
        image::save_buffer(&path, &bytes, w, h, image::ColorType::Rgba8).unwrap();
    }
}
