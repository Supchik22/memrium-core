//! Every part of the Rust a kernel may use, run on the processor and on every graphics card found, and compared.
//! (With no graphics card, only the processor runs and the tests still check that the kernels build: naga has
//! already accepted their WGSL while this file compiled.)

#[biformis::module]
mod k {
    use biformis::{v3, V3};

    pub const N: usize = 8;
    const SCALE: f32 = 0.5;

    #[derive(Clone, Copy)]
    pub struct Pair {
        pub a: u32,
        pub b: f32,
    }

    fn pair(i: u32) -> Pair {
        if i % 2 == 0 {
            Pair { a: i, b: 1.0 }
        } else {
            Pair { a: i * 3, b: -1.0 }
        }
    }

    fn grow(mut x: u32, times: u32) -> u32 {
        for _k in 0..times {
            x = x * 2 + 1;
        }
        x
    }

    /// shadowing, `let mut`, loops of every kind, `break`, `continue`, a mutable argument, a struct from a function
    #[kernel]
    pub fn ints(i: u32, xs: &[u32], add: u32) -> u32 {
        let x = xs[i as usize];
        let x = x + add;
        let mut s: u32 = 0;
        for j in 0..=3u32 {
            if j == 2 {
                continue;
            }
            s += j;
        }
        let mut w: u32 = 0;
        while w < 5 {
            w += 1;
        }
        let mut n: u32 = 0;
        loop {
            n += 1;
            if n >= 7 {
                break;
            }
        }
        let p = pair(i);
        let bits = !x & 0xff;
        let mut arr = [0u32; N];
        arr[(i % 8) as usize] = 9;
        let shift = (x << 3) >> 1;
        x * 10 + s + w + n + p.a + bits + arr[(i % 8) as usize] + grow(i % 4, 3) + shift + (i.count_ones() ^ 5) + i.wrapping_mul(2654435761)
    }

    /// float maths and the methods whose meaning differs between Rust and WGSL (fract, signum)
    #[kernel]
    pub fn floats(i: u32, xs: &[f32], k: f32) -> f32 {
        let x = xs[i as usize] * k;
        let a = x.fract() + x.signum() + x.abs().sqrt() + x.floor() + x.max(0.25).min(4.0) + x.clamp(-1.0, 1.0);
        let b = if x > 0.0 { x * SCALE } else { -x };
        let v = v3(x, 1.0, 2.0) + V3::splat(0.5) * 2.0;
        let c = v.dot(v3(1.0, 0.0, 1.0)) + v.length() + v.normalize().y + v.cross(v3(0.0, 1.0, 0.0)).x;
        let d = (x as i32) as f32 + (x.to_bits() >> 31) as f32 + f32::from_bits(0x3f800000);
        let e = x.mul_add(2.0, 1.0) + x.abs().powf(1.5) + x.sin() * x.cos() + (x * 0.1).exp() + x.atan2(1.0);
        let t = Pair { b: 2.0, a: 3 };
        a + b + c + d + e + t.b + t.a as f32 + pair(i).b
    }

    /// a fixed-size result per index
    #[kernel]
    pub fn rgba(i: u32, w: u32) -> [f32; 4] {
        let x = (i % w) as f32;
        let y = (i / w) as f32;
        [x / w as f32, y, 0.5, 1.0]
    }
}

use biformis::Device;

fn devices() -> Vec<Device> {
    let mut d = vec![Device::cpu()];
    d.extend(Device::gpus());
    eprintln!("devices: {}", d.iter().map(|d| d.name()).collect::<Vec<_>>().join("; "));
    d
}

#[test]
fn integer_kernels_agree_exactly_on_every_device() {
    let xs: Vec<u32> = (0..5000u32).map(|i| i.wrapping_mul(2654435761) >> 7).collect();
    let all = devices();
    let want = k::ints::run(&all[0], xs.len() as u32, &xs, 17);
    assert_eq!(want[3], {
        let x = xs[3] + 17;
        let p = 3 * 3;
        x * 10 + 4 + 5 + 7 + p + (!x & 0xff) + 9 + 31 + ((x << 3) >> 1) + (3u32.count_ones() ^ 5) + 3u32.wrapping_mul(2654435761)
    });
    for d in &all[1..] {
        assert_eq!(k::ints::run(d, xs.len() as u32, &xs, 17), want, "{}", d.name());
    }
}

#[test]
fn float_kernels_agree_closely_on_every_device() {
    let xs: Vec<f32> = (0..4096).map(|i| (i as f32 - 2048.0) * 0.0137).collect();
    let all = devices();
    let want = k::floats::run(&all[0], xs.len() as u32, &xs, 1.3);
    assert!(want.iter().all(|v| v.is_finite()));
    for d in &all[1..] {
        let got = k::floats::run(d, xs.len() as u32, &xs, 1.3);
        for (j, (a, b)) in want.iter().zip(&got).enumerate() {
            assert!((a - b).abs() <= 1e-3 * a.abs().max(1.0), "{}: index {j}: processor {a}, card {b}", d.name());
        }
    }
}

#[test]
fn arrays_come_back_whole_and_in_order() {
    for d in devices() {
        let px = k::rgba::run(&d, 12, 4);
        assert_eq!(px[6], [0.5, 1.0, 0.5, 1.0], "{}", d.name());
    }
}

#[test]
fn the_wgsl_is_there_to_read() {
    assert!(k::ints::KERNEL.wgsl.contains("fn biformis_main"));
    assert_eq!(k::floats::KERNEL.inputs, 1);
}

/// `match`, plain enums, `&mut` helpers, values worked out by statements, destructuring, structs and vectors in buffers.
#[biformis::module]
mod more {
    use biformis::{v3, V3};

    pub const LIMIT: u32 = 40;

    #[derive(Clone, Copy, PartialEq)]
    pub enum Kind {
        Matte,
        Metal = 5,
        Glass,
    }

    /// as the buffer holds it: vectors inside, laid out by #[repr(C)]
    #[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
    #[repr(C)]
    pub struct Node {
        pub lo: V3,
        pub hi: V3,
        pub at: u32,
        pub kind: u32,
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
    #[repr(C)]
    pub struct Out {
        pub sum: f32,
        pub tag: u32,
        pub dir: V3,
    }

    fn kind_of(k: u32) -> Kind {
        match k % 3 {
            0 => Kind::Matte,
            1 => Kind::Metal,
            _ => Kind::Glass,
        }
    }

    fn bump(x: &mut u32, by: u32) {
        *x += by;
        if *x > LIMIT {
            *x = LIMIT;
        }
    }

    fn twice(x: &mut u32) {
        bump(x, 3);
        bump(x, 3);
    }

    fn grow(n: &mut Node) {
        n.at += 1;
        n.lo = n.lo * 2.0;
    }

    #[kernel]
    pub fn flow(i: u32, xs: &[u32]) -> u32 {
        let x = xs[i as usize];
        let class = match x % 10 {
            0 => 100,
            1 | 2 => 200,
            3..=5 => 300u32,
            n if n > 8 => n * 1000,
            _ => 7,
        };
        let k = kind_of(x);
        let mut code: u32 = match k {
            Kind::Matte => 1,
            Kind::Metal => 2,
            Kind::Glass => {
                let t = x / 3;
                t % 5 + 3
            }
        };
        twice(&mut code);
        let mut big = x % 50;
        bump(&mut big, 30);
        let v = if x % 2 == 0 {
            let h = x / 2;
            h + 1
        } else {
            x * 3
        };
        let (a, b) = (x % 7, x % 11);
        let (a, b) = (b, a);
        let [p, q, _] = [a + 1, b + 2, 0u32];
        let w: u32;
        w = match a {
            0 => 9,
            _ => a * 2,
        };
        class + code * 10 + big + v + p * 3 + q * 5 + w + Kind::Glass as u32
    }

    /// the same in plain Rust, for the test to check against
    pub fn flow_plain(x: u32) -> u32 {
        let class = match x % 10 {
            0 => 100,
            1 | 2 => 200,
            3..=5 => 300,
            n if n > 8 => n * 1000,
            _ => 7,
        };
        let code = match x % 3 {
            0 => 1,
            1 => 2,
            _ => (x / 3) % 5 + 3,
        };
        let code = (code + 6).min(LIMIT);
        let big = (x % 50 + 30).min(LIMIT);
        let v = if x % 2 == 0 { x / 2 + 1 } else { x * 3 };
        let (a, b) = (x % 11, x % 7);
        let w = if a == 0 { 9 } else { a * 2 };
        class + code * 10 + big + v + (a + 1) * 3 + (b + 2) * 5 + w + 6
    }

    #[kernel]
    pub fn nodes(i: u32, ns: &[Node], dirs: &[V3]) -> Out {
        let mut n = ns[i as usize];
        grow(&mut n);
        let d = dirs[(i % 4) as usize];
        let size = n.hi - n.lo;
        Out { sum: size.x + size.y + size.z, tag: n.at * 10 + n.kind, dir: d.cross(v3(0.0, 0.0, 1.0)) }
    }
}

#[test]
fn match_enums_pointers_and_value_blocks() {
    let xs: Vec<u32> = (0..3000u32).map(|i| i.wrapping_mul(2654435761) >> 9).collect();
    let all = devices();
    let want: Vec<u32> = xs.iter().map(|&x| more::flow_plain(x)).collect();
    for d in &all {
        assert_eq!(more::flow::run(d, xs.len() as u32, &xs), want, "{}", d.name());
    }
}

#[test]
fn structs_and_vectors_in_buffers() {
    use biformis::v3;
    let ns: Vec<more::Node> = (0..1000u32)
        .map(|i| more::Node { lo: v3(i as f32, 1.0, -2.0), hi: v3(i as f32 * 3.0 + 1.0, 4.0, 2.5), at: i, kind: i % 7 })
        .collect();
    let dirs = [v3(1.0, 0.0, 0.0), v3(0.0, 1.0, 0.0), v3(0.5, 0.5, 0.0), v3(0.0, 0.0, 1.0)];
    let all = devices();
    let want = more::nodes::run(&all[0], ns.len() as u32, &ns, &dirs);
    assert_eq!(want[3].tag, 4 * 10 + 3);
    assert_eq!(want[3].sum, (10.0 - 6.0) + (4.0 - 2.0) + (2.5 + 4.0));
    assert_eq!(want[1].dir, v3(1.0, 0.0, 0.0));
    for d in &all[1..] {
        assert_eq!(more::nodes::run(d, ns.len() as u32, &ns, &dirs), want, "{}", d.name());
    }
}

#[test]
#[ignore]
fn dump_wgsl() {
    println!("{}\n{}\n{}", more::flow::KERNEL.wgsl, more::nodes::KERNEL.wgsl, objects::trace::KERNEL.wgsl);
}

#[biformis::module]
mod objects {
    use biformis::{v3, V3};

    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    #[repr(C)]
    pub struct Ball {
        pub at: V3,
        pub r: f32,
    }

    #[derive(Clone, Copy)]
    pub struct Hit {
        pub t: f32,
        pub ball: u32,
    }

    #[derive(Clone, Copy, PartialEq)]
    pub enum Side {
        Left,
        Right,
    }

    impl Side {
        fn sign(self) -> f32 {
            match self {
                Side::Left => -1.0,
                Side::Right => 1.0,
            }
        }
    }

    impl Ball {
        /// where a ray from `o` along `d` (of length 1) first meets the ball, if it does
        fn meet(&self, o: V3, d: V3) -> Option<f32> {
            let oc = o - self.at;
            let b = oc.dot(d);
            let c = oc.dot(oc) - self.r * self.r;
            let h = b * b - c;
            if h < 0.0 {
                return None;
            }
            let t = -b - h.sqrt();
            if t > 0.0 { Some(t) } else { None }
        }

        fn grown(self, by: f32) -> Self {
            Self { at: self.at, r: self.r + by }
        }
    }

    impl Hit {
        fn none() -> Self {
            Hit { t: 1.0e9, ball: u32::MAX }
        }

        fn keep(&mut self, t: f32, ball: u32) {
            if t < self.t {
                self.t = t;
                self.ball = ball;
            }
        }
    }

    fn nearest(balls: &[Ball], o: V3, d: V3) -> Option<Hit> {
        let mut best = Hit::none();
        for k in 0..balls.len() as u32 {
            if let Some(t) = balls[k as usize].meet(o, d) {
                best.keep(t, k);
            }
        }
        if best.ball == u32::MAX { None } else { Some(best) }
    }

    fn side(x: f32) -> Option<Side> {
        if x < -0.01 {
            Some(Side::Left)
        } else if x > 0.01 {
            Some(Side::Right)
        } else {
            None
        }
    }

    /// methods with `&self`, `self`, `&mut self` and `Self`, an `Option` made, matched, unwrapped, in `if let` and `let else`
    #[kernel]
    pub fn trace(i: u32, balls: &[Ball], w: u32) -> [f32; 3] {
        let x = (i % w) as f32 / w as f32 * 2.0 - 1.0;
        let y = (i / w) as f32 / w as f32 * 2.0 - 1.0;
        let o = v3(0.0, 0.0, -3.0);
        let d = v3(x, y, 1.5).normalize();
        let Some(h) = nearest(balls, o, d) else {
            return [0.0, 0.0, 0.0];
        };
        let big = balls[h.ball as usize].grown(0.25);
        let outer = big.meet(o, d).unwrap_or(h.t);
        let s = match side(x) {
            Some(s) => s.sign(),
            None => 0.0,
        };
        let edge = if let Some(t) = big.meet(o, d) { h.t - t } else { -1.0 };
        let found = side(y).is_some();
        [h.t + outer * 0.5, s + h.ball as f32, if found { edge } else { edge + 100.0 }]
    }
}

#[test]
fn methods_and_options() {
    use biformis::v3;
    let balls = [
        objects::Ball { at: v3(-0.6, 0.0, 1.0), r: 0.5 },
        objects::Ball { at: v3(0.5, 0.3, 0.5), r: 0.4 },
        objects::Ball { at: v3(0.0, -0.5, 2.0), r: 1.2 },
    ];
    let all = devices();
    let want = objects::trace::run(&all[0], 64 * 64, &balls, 64);
    let seen = want.iter().filter(|p| p[0] > 0.0).count();
    eprintln!("ball pixels: {seen}");
    assert!(seen > 300, "the balls are in the picture");
    for d in &all[1..] {
        let got = objects::trace::run(d, 64 * 64, &balls, 64);
        let worst = want.iter().zip(&got).flat_map(|(a, b)| (0..3).map(move |k| (a[k] - b[k]).abs())).fold(0.0f32, f32::max);
        assert!(worst < 1e-3, "{}: {worst}", d.name());
    }
}

#[biformis::module]
mod edge {
    /// shifts by an `i32` and by a `u32` (the card takes only a `u32` there)
    #[kernel]
    pub fn shifts(i: u32) -> i32 {
        let a = i as i32 + 1;
        let s = (i % 3) as i32;
        let mut b = a << s;
        b >>= s;
        (b << 2u32) + (a >> s)
    }

    /// an `Option` worked out by an `if` whose first branch is `None`, a typed `None`, `None::<T>`
    #[kernel]
    pub fn first_none(i: u32) -> u32 {
        let a = if i % 3 == 0 { None } else { Some(i * 2) };
        let b: Option<u32> = None;
        let c = if i > 4 { None::<u32> } else { Some(10) };
        a.unwrap_or(7) + b.unwrap_or(1) + c.unwrap_or(0)
    }
}

#[test]
fn options_without_a_value_first() {
    for d in devices() {
        let got = edge::first_none::run(&d, 6);
        assert_eq!(got, vec![18, 13, 15, 18, 19, 11], "{}", d.name());
        let want: Vec<i32> = (0..50u32).map(|i| {
            let (a, s) = (i as i32 + 1, (i % 3) as i32);
            (((a << s) >> s) << 2) + (a >> s)
        }).collect();
        assert_eq!(edge::shifts::run(&d, 50), want, "{}", d.name());
    }
}

/// The card and the processor sharing one call give what the processor gives alone, and both take part.
#[test]
fn the_card_and_the_processor_share_a_call() {
    use biformis::v3;
    let Some(both) = Device::both() else {
        eprintln!("no dedicated card: nothing to share");
        return;
    };
    eprintln!("{}", both.name());
    // before the card has compiled the kernel the processor runs it alone
    let xs: Vec<u32> = (0..300_000u32).map(|i| i.wrapping_mul(2654435761) >> 7).collect();
    let cpu = Device::cpu();
    let want = k::ints::run(&cpu, xs.len() as u32, &xs, 3);
    assert_eq!(k::ints::run(&both, xs.len() as u32, &xs, 3), want);
    assert!(both.wait_ready(&k::ints::KERNEL, std::time::Duration::from_secs(60)));
    let Device::Both(_, g) = &both else { unreachable!() };
    for _ in 0..3 {
        assert_eq!(k::ints::run(&both, xs.len() as u32, &xs, 3), want);
        eprintln!("ints: the card did {:.0} %", *g.share.lock().unwrap() * 100.0);
    }
    // a heavier kernel, of structs and options
    let balls: Vec<objects::Ball> = (0..40).map(|j| objects::Ball { at: v3((j % 8) as f32 * 0.3 - 1.0, (j / 8) as f32 * 0.4 - 1.0, 1.0 + (j % 3) as f32), r: 0.2 }).collect();
    let w = 700;
    let want = objects::trace::run(&cpu, w * w, &balls, w);
    // (where a ray grazes a ball the card's square root may decide the other way, as on the card alone: count those)
    let off = |got: &[[f32; 3]]| want.iter().zip(got).filter(|(a, b)| (0..3).any(|k| (a[k] - b[k]).abs() > 1e-3)).count();
    let alone = off(&objects::trace::run(&Device::dedicated().unwrap(), w * w, &balls, w));
    assert!(both.wait_ready(&objects::trace::KERNEL, std::time::Duration::from_secs(60)));
    for _ in 0..3 {
        let got = objects::trace::run(&both, w * w, &balls, w);
        let share = *g.share.lock().unwrap();
        let wrong = off(&got);
        eprintln!("trace: the card did {:.0} %, {wrong} pixels off (the card alone: {alone})", share * 100.0);
        assert!(wrong <= alone, "no more off than the card alone");
        assert!(share > 0.0 && share < 1.0, "both took part");
    }
}
