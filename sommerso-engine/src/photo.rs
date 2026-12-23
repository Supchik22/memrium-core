//! Photos as they are drawn: read once, with smaller copies beside them, so that any part of one at any size is quick.

use image::RgbaImage;
use resvg::usvg;
use std::sync::{Arc, Mutex, OnceLock};

/// A drawing that is one photo and nothing else.
pub(crate) struct Photo {
    /// the photo the right way up, and each next one half as big
    levels: Vec<RgbaImage>,
    /// where it is in the square of the drawing, whose side is 1: left, top, width and height
    place: [f64; 4],
    /// some of it is see-through
    clear: bool,
}

/// What `f` makes of each row of `out`, on several threads when it is worth them.
pub(crate) fn rows<T: Send>(out: &mut [T], row: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    if row == 0 {
        return;
    }
    let many = out.len() / row;
    let threads = if out.len() < 1 << 18 { 1 } else { std::thread::available_parallelism().map_or(1, |n| n.get()).min(8) };
    let each = many.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (k, part) in out.chunks_mut(each * row).enumerate() {
            let f = &f;
            let mut work = move || part.chunks_mut(row).enumerate().for_each(|(y, r)| f(k * each + y, r));
            if threads == 1 {
                work();
            } else {
                s.spawn(work);
            }
        }
    });
}

/// Half as big: the middle of every four pixels (of what there is of them at the last row and column).
fn half(img: &RgbaImage) -> RgbaImage {
    let (w, h) = img.dimensions();
    let (nw, nh) = (w.div_ceil(2), h.div_ceil(2));
    let raw = img.as_raw();
    let mut out = vec![0u8; nw as usize * nh as usize * 4];
    rows(&mut out, nw as usize * 4, |y, row| {
        for (x, p) in row.chunks_exact_mut(4).enumerate() {
            let (mut sum, mut a, mut n) = ([0u32; 3], 0u32, 0u32);
            for (sx, sy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let (sx, sy) = (2 * x + sx, 2 * y + sy);
                if sx < w as usize && sy < h as usize {
                    let q = &raw[(sy * w as usize + sx) * 4..][..4];
                    (0..3).for_each(|k| sum[k] += q[k] as u32 * q[3] as u32);
                    (a, n) = (a + q[3] as u32, n + 1);
                }
            }
            if a > 0 {
                (0..3).for_each(|k| p[k] = ((sum[k] + a / 2) / a) as u8);
                p[3] = ((a + n / 2) / n) as u8;
            }
        }
    });
    RgbaImage::from_raw(nw, nh, out).unwrap_or_default()
}

/// Which pixels a pixel is made of along one side, and how much of each. `from`: the first pixel wanted of `to` that the
/// whole side has, `len` of them, out of `have`, of which `step` lie between two wanted ones.
struct Reach {
    first: Vec<u32>,
    parts: Vec<f32>,
    /// how many for each
    each: usize,
}

fn reach(from: i64, len: usize, step: f64, have: u32) -> Reach {
    // (Catmull-Rom, as wide as the step when the photo is made smaller)
    let wide = step.max(1.0);
    let curve = |t: f64| {
        let t = t.abs();
        if t < 1.0 { 1.5 * t * t * t - 2.5 * t * t + 1.0 } else if t < 2.0 { -0.5 * t * t * t + 2.5 * t * t - 4.0 * t + 2.0 } else { 0.0 }
    };
    let each = (4.0 * wide).ceil() as usize + 1;
    let (mut first, mut parts) = (Vec::with_capacity(len), Vec::with_capacity(len * each));
    for i in 0..len {
        let c = ((from + i as i64) as f64 + 0.5) * step - 0.5;
        let begin = (c - 2.0 * wide).ceil().clamp(0.0, (have as usize).saturating_sub(each) as f64) as u32;
        let at = parts.len();
        parts.extend((0..each).map(|k| if begin + (k as u32) < have { curve((begin as f64 + k as f64 - c) / wide) as f32 } else { 0.0 }));
        let sum: f32 = parts[at..].iter().sum();
        parts[at..].iter_mut().for_each(|p| *p /= sum);
        first.push(begin);
    }
    Reach { first, parts, each }
}

impl Photo {
    /// The photo `tree` is, if it is one, and it can be read.
    pub fn of(tree: &usvg::Tree) -> Option<Photo> {
        use usvg::{BlendMode, Group, ImageKind, Node};
        fn only(g: &Group) -> Option<&usvg::Image> {
            let plain = g.opacity().get() == 1.0 && g.blend_mode() == BlendMode::Normal && g.clip_path().is_none() && g.mask().is_none() && g.filters().is_empty();
            match g.children() {
                [Node::Image(i)] if plain && i.is_visible() => Some(i),
                [Node::Group(g)] if plain => only(g),
                _ => None,
            }
        }
        let photo = only(tree.root())?;
        if tree.size().width() != tree.size().height() {
            return None;
        }
        let bytes = match photo.kind() {
            ImageKind::PNG(b) | ImageKind::JPEG(b) | ImageKind::WEBP(b) | ImageKind::GIF(b) => b,
            ImageKind::SVG(_) => return None,
        };
        let t = photo.abs_transform();
        // (lying on its side, upside down or mirrored it is as sharp as upright; at a slant it is not)
        let none = |v: f32, beside: f32| v.abs() <= beside.abs() * 1e-5;
        let on_side = none(t.sx, t.kx) && none(t.sy, t.ky);
        if !on_side && !(none(t.kx, t.sx) && none(t.ky, t.sy)) {
            return None;
        }
        let mut img = image::load_from_memory(bytes).ok()?.into_rgba8();
        let (w, h) = (img.width() as f64, img.height() as f64);
        let side = tree.size().width() as f64;
        // (x' = sx x + kx y + tx, y' = ky x + sy y + ty)
        let (dx, dy) = if on_side { (t.kx as f64 * h, t.ky as f64 * w) } else { (t.sx as f64 * w, t.sy as f64 * h) };
        if dx == 0.0 || dy == 0.0 {
            return None;
        }
        if on_side {
            // (what was down goes right, what was right goes down)
            img = image::imageops::flip_horizontal(&image::imageops::rotate90(&img));
        }
        if dx < 0.0 {
            image::imageops::flip_horizontal_in_place(&mut img);
        }
        if dy < 0.0 {
            image::imageops::flip_vertical_in_place(&mut img);
        }
        let place = [(t.tx as f64 + dx.min(0.0)) / side, (t.ty as f64 + dy.min(0.0)) / side, dx.abs() / side, dy.abs() / side];
        let clear = img.as_raw().chunks_exact(4).any(|p| p[3] != 255);
        let mut levels = vec![img];
        while let Some(last) = levels.last().filter(|l| l.width().max(l.height()) > 64) {
            let next = half(last);
            levels.push(next);
        }
        Some(Photo { levels, place, clear })
    }

    /// How many bytes it takes.
    fn weight(&self) -> usize {
        self.levels.iter().map(|l| l.as_raw().len()).sum()
    }

    /// The part `size` big at `at` of the drawing's square drawn `side` pixels wide: pixel for pixel where the photo has as
    /// many, else made smaller or bigger sharply. The same pixel is the same whichever part it is drawn in.
    pub fn draw(&self, side: u32, at: [i32; 2], size: [u32; 2]) -> RgbaImage {
        let full = &self.levels[0];
        let whole = [full.width(), full.height()];
        let put = [0, 1].map(|k| (self.place[k] * side as f64).round() as i64);
        let shown = [0, 1].map(|k| ((self.place[k + 2] * side as f64).round() as i64).max(1));
        let mut out = RgbaImage::new(size[0], size[1]);
        // what is wanted of the photo, in its pixels as shown
        let from = [0, 1].map(|k| (at[k] as i64 - put[k]).max(0));
        let to = [0, 1].map(|k| (at[k] as i64 + size[k] as i64 - put[k]).min(shown[k]));
        if to[0] <= from[0] || to[1] <= from[1] {
            return out;
        }
        let (w, h) = ((to[0] - from[0]) as usize, (to[1] - from[1]) as usize);
        let skip = [0, 1].map(|k| (from[k] + put[k] - at[k] as i64) as usize);
        let stride = size[0] as usize * 4;
        let body = &mut out.as_mut()[skip[1] * stride..(skip[1] + h) * stride];
        if shown == whole.map(i64::from) {
            let raw = full.as_raw();
            rows(body, stride, |y, row| {
                let i = ((from[1] as usize + y) * whole[0] as usize + from[0] as usize) * 4;
                row[skip[0] * 4..(skip[0] + w) * 4].copy_from_slice(&raw[i..i + w * 4]);
            });
            return out;
        }
        // (the smallest copy that still has more pixels than are shown)
        let step = [0, 1].map(|k| whole[k] as f64 / shown[k] as f64);
        let level = (step[0].min(step[1]).max(1.0).log2() as usize).min(self.levels.len() - 1);
        let (img, down) = (&self.levels[level], (1u64 << level) as f64);
        let (iw, ih) = (img.width(), img.height());
        let (across, along) = (reach(from[0], w, step[0] / down, iw), reach(from[1], h, step[1] / down, ih));
        let raw = img.as_raw();
        // first across, only the rows that are used, then down
        let (r0, r1) = (along.first[0] as usize, (along.first[h - 1] as usize + along.each).min(ih as usize));
        let mut mid = vec![0.0f32; (r1 - r0) * w * 4];
        rows(&mut mid, w * 4, |y, row| {
            let line = &raw[(r0 + y) * iw as usize * 4..][..iw as usize * 4];
            for (x, p) in row.chunks_exact_mut(4).enumerate() {
                let first = across.first[x] as usize;
                let mut sum = [0.0f32; 4];
                for (q, k) in line[first * 4..].chunks_exact(4).zip(&across.parts[x * across.each..][..across.each]) {
                    // (weighed by the alpha, or the colour of what is not seen would come out at the edges)
                    let k3 = if self.clear { k * q[3] as f32 / 255.0 } else { *k };
                    (0..3).for_each(|c| sum[c] += q[c] as f32 * k3);
                    sum[3] += q[3] as f32 * k;
                }
                p.copy_from_slice(&sum);
            }
        });
        rows(body, stride, |y, row| {
            let first = along.first[y] as usize - r0;
            let mut sums = vec![0.0f32; w * 4];
            for (j, k) in along.parts[y * along.each..][..along.each].iter().enumerate().filter(|(j, _)| first + j < r1 - r0) {
                sums.iter_mut().zip(&mid[(first + j) * w * 4..][..w * 4]).for_each(|(s, v)| *s += v * k);
            }
            for (p, s) in row[skip[0] * 4..].chunks_exact_mut(4).zip(sums.chunks_exact(4)) {
                let a = s[3].clamp(0.0, 255.0);
                let k = if !self.clear { 1.0 } else if a > 0.0 { 255.0 / a } else { 0.0 };
                (0..3).for_each(|c| p[c] = (s[c] * k + 0.5) as u8);
                p[3] = (a + 0.5) as u8;
            }
        });
        out
    }
}

/// A photo, once somebody has read it (None: the drawing is no photo).
type Read = Arc<OnceLock<Option<Photo>>>;

/// The photos last drawn, by the drawings they are: a big one takes a good part of a second to read, and all the renderers
/// of an engine share it.
#[derive(Default)]
pub(crate) struct Photos(Mutex<Vec<(u64, Read)>>);

/// The bytes the photos kept may take: two of 50 megapixels.
const MOST: usize = 600 << 20;

impl Photos {
    /// The photo that the drawing `key` is; read by the first who asks, while the others wait for it.
    pub fn get(&self, key: u64, tree: impl FnOnce() -> Option<Arc<usvg::Tree>>) -> Read {
        let lock = || self.0.lock().unwrap_or_else(|e| e.into_inner());
        let slot = {
            let mut kept = lock();
            // (the one asked for last is at the end)
            let slot = kept.iter().position(|k| k.0 == key).map_or_else(Default::default, |i| kept.remove(i).1);
            kept.push((key, slot.clone()));
            slot
        };
        slot.get_or_init(|| tree().and_then(|t| Photo::of(&t)));
        let mut kept = lock();
        let weight = |r: &Read| r.get().and_then(|p| p.as_ref()).map_or(0, Photo::weight);
        while kept.len() > 1 && (kept.len() > 512 || kept.iter().map(|k| weight(&k.1)).sum::<usize>() > MOST) {
            kept.remove(0);
        }
        slot
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn photo(img: RgbaImage, place: [f64; 4]) -> Photo {
        let clear = img.pixels().any(|p| p[3] != 255);
        let mut levels = vec![img];
        while levels.last().unwrap().width() > 64 {
            levels.push(half(levels.last().unwrap()));
        }
        Photo { levels, place, clear }
    }

    #[test]
    fn a_part_of_a_photo_is_that_part_of_the_whole_at_any_size() {
        let img = RgbaImage::from_fn(401, 300, |x, y| image::Rgba([(x * 255 / 401) as u8, (y * 255 / 300) as u8, ((x / 9 + y / 7) % 2 * 200) as u8, if x < 100 { (x * 2) as u8 } else { 255 }]));
        let p = photo(img, [0.0, 0.125, 1.0, 300.0 / 401.0]);
        for side in [90, 250, 401, 640, 1500] {
            let whole = p.draw(side, [0, 0], [side, side]);
            let at = [side / 5, side / 3];
            let part = p.draw(side, at.map(|v| v as i32), [side / 2, side / 4]);
            assert_eq!(part, image::imageops::crop_imm(&whole, at[0], at[1], side / 2, side / 4).to_image(), "{side}");
        }
        // (and one that reaches out of it is empty there)
        let out = p.draw(401, [-10, -10], [30, 80]);
        assert!(out.get_pixel(5, 70)[3] == 0 && out.get_pixel(29, 20)[3] == 0 && out.get_pixel(29, 70)[3] > 0);
    }

    #[test]
    fn a_photo_made_smaller_or_bigger_keeps_its_colours_and_its_place() {
        let img = RgbaImage::from_fn(1000, 1000, |x, _| image::Rgba(if x < 500 { [200, 40, 40, 255] } else { [40, 40, 200, 255] }));
        let p = photo(img, [0.0, 0.0, 1.0, 1.0]);
        for side in [40u32, 333, 700, 4000] {
            let d = p.draw(side, [0, side as i32 / 2], [side, 1]);
            assert_eq!((d.get_pixel(side / 4, 0).0, d.get_pixel(side * 3 / 4, 0).0), ([200, 40, 40, 255], [40, 40, 200, 255]), "{side}");
            let edge = d.pixels().position(|p| p[2] > p[0]).unwrap() as i32;
            assert!((edge - side as i32 / 2).abs() <= 1, "{side}: {edge}");
        }
    }
}
