//! More for Quick Look to show: text of office documents and e-books, what an archive holds, a sample of a font, a 3D
//! model drawn from a corner. All pure Rust, no helper programs; each function gives None for what it cannot read.

use image::{Rgba, RgbaImage};
use std::io::Read;
use std::path::Path;

fn ext(path: &Path) -> String {
    path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase()
}

pub fn is_font(path: &Path) -> bool {
    matches!(ext(path).as_str(), "ttf" | "otf" | "ttc")
}

pub fn is_model(path: &Path) -> bool {
    matches!(ext(path).as_str(), "stl" | "obj")
}

pub fn is_document(path: &Path) -> bool {
    matches!(ext(path).as_str(), "docx" | "odt" | "odp" | "ods" | "epub")
}

// ------------------------------------------------------------------------------------------------ documents

/// The text of a .docx / .odt / .epub: paragraphs, in order. The first `max_lines` lines.
pub fn document_text(path: &Path, max_lines: usize) -> Option<Vec<String>> {
    if std::fs::metadata(path).ok()?.len() > 200_000_000 {
        return None;
    }
    let mut z = zip::ZipArchive::new(std::io::BufReader::new(std::fs::File::open(path).ok()?)).ok()?;
    let mut lines: Vec<String> = Vec::new();
    let e = ext(path);
    // which parts hold the words, and which tags end a paragraph
    let parts: Vec<String> = match e.as_str() {
        "docx" => vec!["word/document.xml".into()],
        "odt" | "odp" | "ods" => vec!["content.xml".into()],
        _ => {
            let mut names: Vec<String> = (0..z.len()).filter_map(|i| z.by_index_raw(i).ok().map(|f| f.name().to_string())).filter(|n| n.ends_with(".xhtml") || n.ends_with(".html")).collect();
            names.sort();
            names
        }
    };
    for part in parts {
        let mut xml = String::new();
        let Ok(mut f) = z.by_name(&part) else { continue };
        if f.take(8_000_000).read_to_string(&mut xml).is_err() {
            continue;
        }
        let Ok(doc) = roxmltree::Document::parse_with_options(&xml, roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() }) else { continue };
        for p in doc.descendants().filter(|n| n.is_element() && matches!(n.tag_name().name(), "p" | "h" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6")) {
            let mut cur = String::new();
            for n in p.descendants() {
                if n.is_text() {
                    cur.push_str(n.text().unwrap_or(""));
                } else if n.is_element() && n.tag_name().name() == "tab" {
                    cur.push(' ');
                }
            }
            let line = cur.split_whitespace().collect::<Vec<_>>().join(" ");
            if !line.is_empty() {
                lines.push(line);
            }
            if lines.len() >= max_lines {
                return Some(lines);
            }
        }
    }
    (!lines.is_empty()).then_some(lines)
}

// ------------------------------------------------------------------------------------------------ fonts

/// One filled outline path set, scan-converted with 4x4 supersampling (non-zero winding).
struct Raster {
    w: usize,
    h: usize,
    cover: Vec<f32>,
}

impl Raster {
    /// `polys`: closed polygons in pixel space.
    fn fill(w: usize, h: usize, polys: &[Vec<(f32, f32)>]) -> Raster {
        const SS: usize = 4;
        let mut cover = vec![0f32; w * h];
        for sy in 0..h * SS {
            let y = (sy as f32 + 0.5) / SS as f32;
            // crossings of this scan line: (x, winding)
            let mut xs: Vec<(f32, i32)> = Vec::new();
            for p in polys {
                for i in 0..p.len() {
                    let (a, b) = (p[i], p[(i + 1) % p.len()]);
                    if (a.1 <= y) != (b.1 <= y) {
                        let t = (y - a.1) / (b.1 - a.1);
                        xs.push((a.0 + t * (b.0 - a.0), if b.1 > a.1 { 1 } else { -1 }));
                    }
                }
            }
            xs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            let mut wind = 0;
            for k in 0..xs.len() {
                wind += xs[k].1;
                if wind != 0 && k + 1 < xs.len() {
                    let (x0, x1) = (xs[k].0.max(0.0), xs[k + 1].0.min(w as f32));
                    let mut sx = (x0 * SS as f32).ceil() as usize;
                    while (sx as f32 + 0.5) / (SS as f32) < x1 && sx < w * SS {
                        cover[(sy / SS) * w + sx / SS] += 1.0 / (SS * SS) as f32;
                        sx += 1;
                    }
                }
            }
        }
        Raster { w, h, cover }
    }
}

struct Outline {
    polys: Vec<Vec<(f32, f32)>>,
    cur: Vec<(f32, f32)>,
    // transform: font units to pixels
    s: f32,
    ox: f32,
    oy: f32,
}

impl Outline {
    fn pt(&self, x: f32, y: f32) -> (f32, f32) {
        (self.ox + x * self.s, self.oy - y * self.s)
    }
}

impl ttf_parser::OutlineBuilder for Outline {
    fn move_to(&mut self, x: f32, y: f32) {
        self.close();
        let p = self.pt(x, y);
        self.cur.push(p);
    }
    fn line_to(&mut self, x: f32, y: f32) {
        let p = self.pt(x, y);
        self.cur.push(p);
    }
    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        let a = *self.cur.last().unwrap_or(&(0.0, 0.0));
        let (c, e) = (self.pt(x1, y1), self.pt(x, y));
        for i in 1..=8 {
            let t = i as f32 / 8.0;
            let u = 1.0 - t;
            self.cur.push((u * u * a.0 + 2.0 * u * t * c.0 + t * t * e.0, u * u * a.1 + 2.0 * u * t * c.1 + t * t * e.1));
        }
    }
    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let a = *self.cur.last().unwrap_or(&(0.0, 0.0));
        let (c1, c2, e) = (self.pt(x1, y1), self.pt(x2, y2), self.pt(x, y));
        for i in 1..=10 {
            let t = i as f32 / 10.0;
            let u = 1.0 - t;
            self.cur.push((u * u * u * a.0 + 3.0 * u * u * t * c1.0 + 3.0 * u * t * t * c2.0 + t * t * t * e.0, u * u * u * a.1 + 3.0 * u * u * t * c1.1 + 3.0 * u * t * t * c2.1 + t * t * t * e.1));
        }
    }
    fn close(&mut self) {
        if self.cur.len() > 2 {
            let c = std::mem::take(&mut self.cur);
            self.polys.push(c);
        } else {
            self.cur.clear();
        }
    }
}

/// Lines of text drawn in the font: the name, the alphabet, digits and a sentence, on white, in dark ink.
pub fn font_sample(path: &Path) -> Option<(RgbaImage, Vec<(String, String)>)> {
    let data = std::fs::read(path).ok()?;
    if data.len() > 60_000_000 {
        return None;
    }
    let face = ttf_parser::Face::parse(&data, 0).ok()?;
    let upm = face.units_per_em() as f32;
    let family = face.names().into_iter().find(|n| n.name_id == ttf_parser::name_id::FULL_NAME).and_then(|n| n.to_string()).unwrap_or_else(|| path.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_string());
    let (w, h) = (1100usize, 720usize);
    let rows: [(&str, f32); 5] = [("Aa Gg 123", 150.0), ("ABCDEFGHIJKLMNOPQRSTUVWXYZ", 56.0), ("abcdefghijklmnopqrstuvwxyz", 56.0), ("0123456789  .,;:!?&@#%()", 56.0), ("The quick brown fox jumps over the lazy dog", 40.0)];
    let mut polys: Vec<Vec<(f32, f32)>> = Vec::new();
    let mut y = 20.0;
    for (text, size) in rows {
        let s = size / upm;
        y += size * 1.05;
        let mut x = 28.0;
        for ch in text.chars() {
            let Some(g) = face.glyph_index(ch) else {
                x += size * 0.4;
                continue;
            };
            let mut o = Outline { polys: Vec::new(), cur: Vec::new(), s, ox: x, oy: y };
            if face.outline_glyph(g, &mut o).is_some() {
                ttf_parser::OutlineBuilder::close(&mut o);
                polys.extend(o.polys);
            }
            x += face.glyph_hor_advance(g).unwrap_or((upm * 0.5) as u16) as f32 * s;
            if x > w as f32 - 20.0 {
                break;
            }
        }
        y += size * 0.25;
        if y > h as f32 {
            break;
        }
    }
    let r = Raster::fill(w, h, &polys);
    let mut img = RgbaImage::from_pixel(w as u32, h as u32, Rgba([255, 255, 255, 255]));
    for (i, p) in img.pixels_mut().enumerate() {
        let a = r.cover[i].min(1.0);
        let v = (255.0 * (1.0 - a) + 28.0 * a) as u8;
        *p = Rgba([v, v, (255.0 * (1.0 - a) + 34.0 * a) as u8, 255]);
    }
    let _ = r.h;
    Some((img, vec![("Font".into(), family), ("Glyphs".into(), face.number_of_glyphs().to_string())]))
}

// ------------------------------------------------------------------------------------------------ 3D models

fn load_model(path: &Path) -> Option<Vec<[[f32; 3]; 3]>> {
    if std::fs::metadata(path).ok()?.len() > 120_000_000 {
        return None;
    }
    let data = std::fs::read(path).ok()?;
    let mut tris: Vec<[[f32; 3]; 3]> = Vec::new();
    if ext(path) == "stl" {
        let binary = data.len() >= 84 && {
            let n = u32::from_le_bytes([data[80], data[81], data[82], data[83]]) as usize;
            84 + n * 50 == data.len()
        };
        if binary {
            let n = u32::from_le_bytes([data[80], data[81], data[82], data[83]]) as usize;
            let f = |o: usize| f32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
            for i in 0..n {
                let b = 84 + i * 50 + 12;
                tris.push([[f(b), f(b + 4), f(b + 8)], [f(b + 12), f(b + 16), f(b + 20)], [f(b + 24), f(b + 28), f(b + 32)]]);
            }
        } else {
            let text = String::from_utf8_lossy(&data);
            let mut v: Vec<[f32; 3]> = Vec::new();
            for l in text.lines() {
                let mut it = l.split_whitespace();
                if it.next() == Some("vertex") {
                    let c: Vec<f32> = it.filter_map(|s| s.parse().ok()).collect();
                    if c.len() == 3 {
                        v.push([c[0], c[1], c[2]]);
                    }
                }
            }
            tris.extend(v.chunks_exact(3).map(|c| [c[0], c[1], c[2]]));
        }
    } else {
        let text = String::from_utf8_lossy(&data);
        let mut v: Vec<[f32; 3]> = Vec::new();
        for l in text.lines() {
            let mut it = l.split_whitespace();
            match it.next() {
                Some("v") => {
                    let c: Vec<f32> = it.take(3).filter_map(|s| s.parse().ok()).collect();
                    if c.len() == 3 {
                        v.push([c[0], c[1], c[2]]);
                    }
                }
                Some("f") => {
                    // "1", "1/2", "1/2/3", "1//3"; negative counts from the end
                    let idx: Vec<usize> = it.filter_map(|s| s.split('/').next()?.parse::<i64>().ok()).filter_map(|i| if i > 0 { Some(i as usize - 1) } else { v.len().checked_sub((-i) as usize) }).collect();
                    for k in 1..idx.len().saturating_sub(1) {
                        if let (Some(a), Some(b), Some(c)) = (v.get(idx[0]), v.get(idx[k]), v.get(idx[k + 1])) {
                            tris.push([*a, *b, *c]);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    (!tris.is_empty()).then_some(tris)
}

/// A model drawn from a corner above and to the side, flat-shaded with a light over the shoulder.
pub fn model_picture(path: &Path) -> Option<(RgbaImage, Vec<(String, String)>)> {
    let tris = load_model(path)?;
    let n = tris.len();
    // centre and scale
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for t in &tris {
        for p in t {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
    }
    let c = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0];
    let radius = ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2)).sqrt() / 2.0;
    if radius <= 0.0 || !radius.is_finite() {
        return None;
    }
    // models are Z-up (STL) or Y-up (OBJ): treat the longest of Y/Z extents as up by taking Z up for STL, Y up for OBJ
    let z_up = ext(path) == "stl";
    let (yaw, pitch) = (0.6f32, 0.45f32);
    let (sy, cy, sp, cp) = (yaw.sin(), yaw.cos(), pitch.sin(), pitch.cos());
    let rot = |p: [f32; 3]| -> [f32; 3] {
        let (x, mut y, mut z) = ((p[0] - c[0]) / radius, (p[1] - c[1]) / radius, (p[2] - c[2]) / radius);
        if z_up {
            std::mem::swap(&mut y, &mut z);
            z = -z;
        }
        let (x1, z1) = (x * cy + z * sy, -x * sy + z * cy);
        let (y2, z2) = (y * cp - z1 * sp, y * sp + z1 * cp);
        [x1, y2, z2]
    };
    let (w, h) = (900usize, 700usize);
    let scale = h as f32 * 0.42;
    let mut img = RgbaImage::from_pixel(w as u32, h as u32, Rgba([0, 0, 0, 0]));
    let mut zbuf = vec![f32::MIN; w * h];
    let light = {
        let l = [-0.4f32, 0.7, 0.6];
        let m = (l[0] * l[0] + l[1] * l[1] + l[2] * l[2]).sqrt();
        [l[0] / m, l[1] / m, l[2] / m]
    };
    // too many triangles for a preview: every k-th is enough to see the shape, but holes appear; cap by area instead
    let step = (n / 600_000).max(1);
    for t in tris.iter().step_by(step) {
        let (a, b, d) = (rot(t[0]), rot(t[1]), rot(t[2]));
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
        let mut nrm = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        let m = (nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2]).sqrt();
        if m < 1e-9 {
            continue;
        }
        for k in nrm.iter_mut() {
            *k /= m;
        }
        // two-sided: face the viewer (the viewer looks along -z in this frame)
        if nrm[2] < 0.0 {
            for k in nrm.iter_mut() {
                *k = -*k;
            }
        }
        let lam = (nrm[0] * light[0] + nrm[1] * light[1] + nrm[2] * light[2]).max(0.0);
        let shade = 0.22 + 0.78 * lam;
        let col = [(70.0 + 150.0 * shade) as u8, (120.0 + 120.0 * shade) as u8, (200.0 + 55.0 * shade).min(255.0) as u8];
        let sp = |p: [f32; 3]| (w as f32 / 2.0 + p[0] * scale, h as f32 / 2.0 - p[1] * scale, p[2]);
        let (p0, p1, p2) = (sp(a), sp(b), sp(d));
        let (minx, maxx) = (p0.0.min(p1.0).min(p2.0).floor().max(0.0) as usize, (p0.0.max(p1.0).max(p2.0).ceil() as usize).min(w - 1));
        let (miny, maxy) = (p0.1.min(p1.1).min(p2.1).floor().max(0.0) as usize, (p0.1.max(p1.1).max(p2.1).ceil() as usize).min(h - 1));
        let den = (p1.1 - p2.1) * (p0.0 - p2.0) + (p2.0 - p1.0) * (p0.1 - p2.1);
        if den.abs() < 1e-9 {
            continue;
        }
        for y in miny..=maxy {
            for x in minx..=maxx {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                let l0 = ((p1.1 - p2.1) * (px - p2.0) + (p2.0 - p1.0) * (py - p2.1)) / den;
                let l1 = ((p2.1 - p0.1) * (px - p2.0) + (p0.0 - p2.0) * (py - p2.1)) / den;
                let l2 = 1.0 - l0 - l1;
                if l0 >= -0.001 && l1 >= -0.001 && l2 >= -0.001 {
                    let z = l0 * p0.2 + l1 * p1.2 + l2 * p2.2;
                    if z > zbuf[y * w + x] {
                        zbuf[y * w + x] = z;
                        img.put_pixel(x as u32, y as u32, Rgba([col[0], col[1], col[2], 255]));
                    }
                }
            }
        }
    }
    let size = |k: usize| format!("{:.3}", hi[k] - lo[k]);
    Some((img, vec![("Triangles".into(), n.to_string()), ("Size".into(), format!("{} × {} × {}", size(0), size(1), size(2)))]))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn previews_render() {
        let out = std::path::PathBuf::from(std::env::var("QM_OUT").unwrap_or_else(|_| "/tmp".into()));
        if let Ok(f) = std::env::var("QM_FONT") {
            let (img, facts) = font_sample(Path::new(&f)).expect("font");
            img.save(out.join("font.png")).unwrap();
            assert!(!facts.is_empty());
        }
        if let Ok(m) = std::env::var("QM_MODEL") {
            let (img, facts) = model_picture(Path::new(&m)).expect("model");
            img.save(out.join("model.png")).unwrap();
            eprintln!("{facts:?}");
        }
        if let Ok(d) = std::env::var("QM_DOC") {
            let l = document_text(Path::new(&d), 20).expect("doc");
            eprintln!("{l:?}");
        }
    }
}
