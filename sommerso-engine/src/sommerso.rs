//! The `.sommerso` file: a ZIP archive that other programs and people can read too.
//!
//! ```text
//!   mimetype             "application/x-sommerso", first and not packed, so that the kind of the file is seen at once
//!   document.json        the version, the canvas, the plate, the layers and the looks
//!   assets/<hash>.svg    the drawing of a layer; a picture in it is a file beside it, so an unpacked drawing opens anywhere
//!   assets/<hash>.png    a picture (or .jpg, .webp, .gif), as it was brought in
//!   assets/<hash>.json   a 3D object
//! ```
//!
//! What is used twice is kept once. A look holds only what it changes. What a document does not say has the default value,
//! so a newer version reads the older files; a file of a newer version is refused, for saving it would lose what is new.

use crate::error::{damaged, Error};
use crate::icondoc::{Background, Base, Canvas, Group, IconContext, IconDoc, Kind, Layer, Node, Props, Variants};
use crate::solid::Solid;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::{Cursor, Read, Write};

/// The MIME type of a document.
pub const MIME: &str = "application/x-sommerso";
/// What its file's name ends in.
pub const EXTENSION: &str = "sommerso";
const VERSION: u32 = 3;
/// Nothing in the archive may unpack to more than this, nor may all of it together.
const MOST: u64 = 256 << 20;

#[derive(Serialize, Deserialize)]
struct File {
    version: u32,
    /// the program it was made with, for whoever looks into the file
    #[serde(default)]
    generator: String,
    canvas: [u32; 2],
    /// the part of the square that is the picture (`Canvas::frame`); not written when it is in the middle, as big as it can be
    #[serde(default, skip_serializing_if = "Option::is_none")]
    frame: Option<[f32; 4]>,
    name: String,
    #[serde(default)]
    kind: IconContext,
    margin: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tint: Option<[f32; 3]>,
    /// what each of the six looks is drawn from (`Base::code`); not written when each has its own settings
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bases: Option<[u8; 6]>,
    background: Variants<Background>,
    /// back to front
    layers: Vec<Item>,
    next_id: u32,
}

#[derive(Serialize, Deserialize)]
struct Item {
    id: u32,
    name: String,
    /// a layer has a drawing or a 3D object, a group has layers
    #[serde(default, skip_serializing_if = "Option::is_none")]
    drawing: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    solid: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    layers: Option<Vec<Item>>,
    props: Variants<Props>,
}

/// Whether the bytes are a document of this format.
pub fn is_sommerso(bytes: &[u8]) -> bool {
    bytes.starts_with(b"PK\x03\x04") && bytes.get(30..38 + MIME.len()) == Some([b"mimetype", MIME.as_bytes()].concat().as_slice())
}

// -------------------------------------------------------------------------------------------------------------- base64

const ABC: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Base 64, as data addresses have it.
pub fn to_base64(data: &[u8]) -> String {
    // (whole threes at once: a photo is tens of megabytes, and it is written with every change)
    let mut out = vec![b'='; data.len().div_ceil(3) * 4];
    for (c, o) in data.chunks(3).zip(out.chunks_exact_mut(4)) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for (i, o) in o.iter_mut().enumerate().take(c.len() + 1) {
            *o = ABC[(n >> (18 - 6 * i) & 63) as usize];
        }
    }
    String::from_utf8(out).unwrap_or_default()
}

/// What each byte of a base 64 text stands for (255: it has no place in one).
const VALUES: [u8; 256] = {
    let mut v = [255; 256];
    let mut i = 0;
    while i < 64 {
        v[ABC[i] as usize] = i as u8;
        i += 1;
    }
    v
};

fn from_base64(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let (mut n, mut bits) = (0u32, 0);
    for c in text.trim_end_matches('=').bytes() {
        let v = VALUES[c as usize];
        if v == 255 {
            return None;
        }
        n = n << 6 | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((n >> bits) as u8);
            n &= (1 << bits) - 1;
        }
    }
    Some(out)
}

// ------------------------------------------------------------------------------------------------------------- writing

#[derive(Default)]
struct Assets(BTreeMap<String, Vec<u8>>);

impl Assets {
    /// Keeps `data`, and gives the name it has in `assets/`.
    fn keep(&mut self, data: Vec<u8>, ext: &str) -> String {
        let hash = data.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ *b as u64).wrapping_mul(0x0000_0100_0000_01b3));
        let mut n = 0;
        loop {
            let name = if n == 0 { format!("{hash:016x}.{ext}") } else { format!("{hash:016x}-{n}.{ext}") };
            match self.0.get(&name) {
                Some(there) if *there != data => n += 1,
                Some(_) => return name,
                None => {
                    self.0.insert(name.clone(), data);
                    return name;
                }
            }
        }
    }

    /// The drawing with the pictures in it taken out into files of their own.
    fn drawing(&mut self, svg: &str) -> String {
        let mut out = String::with_capacity(svg.len().min(1 << 16));
        let mut rest = svg;
        while let Some(at) = rest.find("\"data:image/") {
            let (before, uri) = rest.split_at(at + 1);
            out.push_str(before);
            let end = uri.find('"').unwrap_or(uri.len());
            let kept = uri[..end].strip_prefix("data:").and_then(|u| u.split_once(";base64,")).and_then(|(mime, text)| {
                let ext = PICTURES.iter().find(|p| p.0 == mime)?.1;
                // (only what comes back letter for letter)
                let data = from_base64(text).filter(|d| to_base64(d) == text)?;
                Some(self.keep(data, ext))
            });
            out.push_str(kept.as_deref().unwrap_or(&uri[..end]));
            rest = &uri[end..];
        }
        out.push_str(rest);
        let ext = if out.trim_start().starts_with('<') { "svg" } else { "txt" };
        self.keep(out.into_bytes(), ext)
    }

    fn item(&mut self, n: &Node) -> Item {
        let mut item = Item { id: n.id, name: n.name.clone(), drawing: None, solid: None, layers: None, props: n.props().clone() };
        match &n.kind {
            Kind::Group(g) => item.layers = Some(g.children.iter().map(|c| self.item(c)).collect()),
            Kind::Layer(l) => match Solid::is(&l.svg).then(|| Solid::from_svg(&l.svg)).flatten().filter(|s| s.to_svg() == l.svg.as_str()).and_then(|s| serde_json::to_vec(&s).ok()) {
                Some(json) => item.solid = Some(self.keep(json, "json")),
                None => item.drawing = Some(self.drawing(&l.svg)),
            },
        }
        item
    }
}

const PICTURES: [(&str, &str); 4] = [("image/png", "png"), ("image/jpeg", "jpg"), ("image/webp", "webp"), ("image/gif", "gif")];

/// The document as the bytes of a `.sommerso` file. The same document is always the same bytes.
pub fn encode(doc: &IconDoc) -> Result<Vec<u8>, Error> {
    let mut assets = Assets::default();
    let layers = doc.nodes.iter().map(|n| assets.item(n)).collect();
    let file = File {
        // (the lowest that can say it, for older programs: 2 has canvases that are no plain square, 3 an even translucency)
        version: if doc.has_even_glass() { VERSION } else if doc.canvas != Canvas::WHOLE { 2 } else { 1 },
        generator: concat!("Sommerso ", env!("CARGO_PKG_VERSION")).into(),
        canvas: doc.canvas.size,
        frame: (Canvas::of(doc.canvas.size[0], doc.canvas.size[1]) != doc.canvas).then_some(doc.canvas.frame),
        name: doc.name.clone(),
        kind: doc.context,
        margin: doc.margin,
        tint: doc.icon_tint,
        bases: doc.bases.iter().any(|b| *b != Base::Own).then(|| doc.bases.map(Base::code)),
        background: doc.background.clone(),
        layers,
        next_id: doc.next_id,
    };
    let json = serde_json::to_vec_pretty(&file).map_err(|e| damaged(e.to_string()))?;
    let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let mut put = |name: &str, data: &[u8], packed: bool| -> Result<(), Error> {
        let how = if packed { zip::CompressionMethod::Deflated } else { zip::CompressionMethod::Stored };
        // (no dates: the same document is the same file)
        let opts = zip::write::SimpleFileOptions::default().compression_method(how).last_modified_time(zip::DateTime::default());
        zip.start_file(name, opts).map_err(|e| damaged(e.to_string()))?;
        Ok(zip.write_all(data)?)
    };
    put("mimetype", MIME.as_bytes(), false)?;
    put("document.json", &json, true)?;
    for (name, data) in &assets.0 {
        put(&format!("assets/{name}"), data, !PICTURES.iter().any(|p| name.ends_with(p.1)))?;
    }
    zip.finish().map(Cursor::into_inner).map_err(|e| damaged(e.to_string()))
}

// ------------------------------------------------------------------------------------------------------------- reading

struct Source<'a> {
    zip: zip::ZipArchive<Cursor<&'a [u8]>>,
    left: u64,
    /// drawings already put together: a drawing used by many layers is unpacked once
    drawings: BTreeMap<String, String>,
}

impl Source<'_> {
    fn bytes(&mut self, name: &str) -> Result<Vec<u8>, Error> {
        let f = self.zip.by_name(name).map_err(|_| damaged(format!("the file is damaged: {name} is missing")))?;
        let mut out = Vec::new();
        f.take(self.left + 1).read_to_end(&mut out).map_err(|e| damaged(format!("the file is damaged ({name}: {e})")))?;
        self.left = self.left.checked_sub(out.len() as u64).ok_or_else(|| Error::TooBig("the document is too big".into()))?;
        Ok(out)
    }

    fn asset(&mut self, name: &str) -> Result<String, Error> {
        if let Some(d) = self.drawings.get(name) {
            return Ok(d.clone());
        }
        let text = String::from_utf8(self.bytes(&format!("assets/{name}"))?).map_err(|_| damaged(format!("the file is damaged: {name} is not text")))?;
        let whole = if let Some(json) = name.strip_suffix(".json").map(|_| &text) {
            let s: Solid = serde_json::from_str(json).map_err(|e| damaged(format!("the 3D object {name} cannot be read: {e}")))?;
            s.to_svg()
        } else {
            self.with_pictures(&text)?
        };
        // (as many times as a drawing is used, so much room it takes)
        self.left = self.left.checked_sub(whole.len() as u64).ok_or_else(|| Error::TooBig("the document is too big".into()))?;
        self.drawings.insert(name.into(), whole.clone());
        Ok(whole)
    }

    /// The pictures put back into the drawing they are in.
    fn with_pictures(&mut self, text: &str) -> Result<String, Error> {
        let mut names: Vec<(String, &str)> = Vec::new();
        for (mime, ext) in PICTURES {
            let dot = format!(".{ext}\"");
            for (at, _) in text.match_indices(&dot) {
                let from = text[..at].rfind('"').map_or(0, |i| i + 1);
                let name = format!("{}.{ext}", &text[from..at]);
                let ours = text[from..at].bytes().all(|b| b.is_ascii_hexdigit() || b == b'-');
                if ours && !names.iter().any(|n| n.0 == name) && self.zip.index_for_name(&format!("assets/{name}")).is_some() {
                    names.push((name, mime));
                }
            }
        }
        let mut out = text.to_string();
        for (name, mime) in names {
            let data = self.bytes(&format!("assets/{name}"))?;
            out = out.replace(&format!("\"{name}\""), &format!("\"data:{mime};base64,{}\"", to_base64(&data)));
            if out.len() as u64 > MOST {
                return Err(Error::TooBig("the document is too big".into()));
            }
        }
        Ok(out)
    }

    fn node(&mut self, item: Item, depth: u32) -> Result<Node, Error> {
        if depth > 64 {
            return Err(Error::TooBig("groups are nested too deeply".into()));
        }
        let kind = match (item.layers, item.drawing.or(item.solid)) {
            (Some(l), _) => Kind::Group(Group { children: l.into_iter().map(|i| self.node(i, depth + 1)).collect::<Result<_, _>>()?, props: item.props }),
            (None, Some(name)) => Kind::Layer(Layer { svg: self.asset(&name)?.into(), props: item.props }),
            (None, None) => return Err(Error::Damaged(format!("the layer {} has no drawing", item.name))),
        };
        Ok(Node { id: item.id, name: item.name, kind })
    }
}

/// The document in the bytes of a `.sommerso` file.
pub fn decode(bytes: &[u8]) -> Result<IconDoc, Error> {
    // (one packed again by another program, its files in another order, is as good)
    let zip = zip::ZipArchive::new(Cursor::new(bytes)).map_err(|e| damaged(format!("the file is damaged: {e}")))?;
    let mut src = Source { zip, left: MOST, drawings: BTreeMap::new() };
    if src.zip.index_for_name("document.json").is_none() {
        return Err(Error::Foreign("this is not a Sommerso document".into()));
    }
    let json = src.bytes("document.json")?;
    #[derive(Deserialize)]
    struct Head {
        version: u32,
    }
    let bad = |e: serde_json::Error| damaged(format!("document.json cannot be read: {e}"));
    let head: Head = serde_json::from_slice(&json).map_err(bad)?;
    if head.version > VERSION {
        return Err(Error::Newer);
    }
    let f: File = serde_json::from_slice(&json).map_err(bad)?;
    let canvas = f.frame.map_or_else(|| Canvas::of(f.canvas[0], f.canvas[1]), |frame| Canvas { size: f.canvas, frame });
    if canvas.size != f.canvas || !canvas.is_sound() {
        return Err(damaged(format!("a canvas of {} by {} cannot be drawn", f.canvas[0], f.canvas[1])));
    }
    let nodes = f.layers.into_iter().map(|i| src.node(i, 0)).collect::<Result<Vec<_>, _>>()?;
    Ok(IconDoc { name: f.name, background: f.background, nodes, margin: f.margin, icon_tint: f.tint, bases: f.bases.map_or([Base::Own; 6], |b| b.map(Base::from_code)), context: f.kind, canvas, next_id: f.next_id })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::icondoc::{Appearance, Blend, Gradient};
    use crate::solid::Form;

    fn layer(d: &mut IconDoc, svg: String) -> Node {
        Node { id: d.fresh_id(), name: "a \"b\" <ї>".into(), kind: Kind::Layer(Layer { svg: svg.into(), props: Variants::new(Props { opacity: 0.1 + 0.2, ..Props::default() }) }) }
    }

    fn sample() -> IconDoc {
        let mut d = IconDoc::new("jar");
        let picture = format!("<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 512 512\"><image href=\"data:image/png;base64,{}\"/><image href=\"data:image/png;base64,not base64\"/></svg>", to_base64(b"any bytes"));
        let mut a = layer(&mut d, picture);
        // a look that takes the colour away, which is not the same as one that says nothing of it
        a.props_mut().default.fill = Some([1.0 / 3.0, 0.0, 1.0]);
        let new = Props { fill: None, gradient: Some(Gradient { angle: 33.3, ..Gradient::default() }), blend: Blend::Plus, ..a.props().default };
        a.props_mut().set(Appearance::Dark, new, &|_, d| *d);
        let b = layer(&mut d, Solid::of(Form::BUILT_IN[0]).to_svg());
        let c = layer(&mut d, Solid::of(Form::BUILT_IN[0]).to_svg());
        let id = d.fresh_id();
        d.nodes = vec![a, Node { id, name: "group".into(), kind: Kind::Group(Group { children: vec![b, c], props: Variants::new(Props::default()) }) }];
        d.bases[2] = Base::TintedByIcon;
        d.icon_tint = Some([0.1, 0.2, 0.3]);
        d.context = IconContext::Place;
        d
    }

    #[test]
    fn a_document_comes_back_as_it_was() {
        let d = sample();
        let bytes = encode(&d).unwrap();
        assert!(is_sommerso(&bytes));
        assert_eq!(decode(&bytes).unwrap(), d);
        assert_eq!(encode(&d).unwrap(), bytes, "the same document is the same file");
        let mut z = zip::ZipArchive::new(Cursor::new(&bytes[..])).unwrap();
        let mut names: Vec<String> = z.file_names().map(|n| n.rsplit('.').next().unwrap().to_string()).collect();
        names.sort();
        assert_eq!(names, ["json", "json", "mimetype", "png", "svg"], "a picture is a file, an object used twice is kept once");
        let mut png = Vec::new();
        let name = z.file_names().find(|n| n.ends_with(".png")).unwrap().to_string();
        z.by_name(&name).unwrap().read_to_end(&mut png).unwrap();
        assert_eq!(png, b"any bytes");
    }

    #[test]
    fn a_cropped_canvas_comes_back_and_a_square_is_written_as_before() {
        let head = |d: &IconDoc| {
            let mut s = String::new();
            let bytes = encode(d).unwrap();
            zip::ZipArchive::new(Cursor::new(&bytes[..])).unwrap().by_name("document.json").unwrap().read_to_string(&mut s).unwrap();
            serde_json::from_str::<serde_json::Value>(&s).unwrap()
        };
        let mut d = sample();
        assert!(head(&d)["version"] == 1 && head(&d).get("frame").is_none());
        for (canvas, framed) in [(Canvas::of(1920, 1080), false), (Canvas::framed([0.25, 0.1, 0.3, 0.6], 1000.0), true)] {
            d.canvas = canvas;
            assert_eq!(head(&d)["version"], 2);
            assert_eq!(head(&d).get("frame").is_some(), framed);
            assert_eq!(decode(&encode(&d).unwrap()).unwrap(), d);
        }
        d.nodes[0].props_mut().default.glass.even = true;
        assert_eq!(head(&d)["version"], 3);
        assert_eq!(decode(&encode(&d).unwrap()).unwrap(), d);
        for bad in [[0.5, 0.0, 0.6, 1.0], [0.0, 0.0, 0.0, 1.0], [-0.1, 0.0, 0.5, 0.5]] {
            d.canvas.frame = bad;
            assert!(decode(&encode(&d).unwrap()).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn what_is_broken_or_newer_is_refused() {
        let bytes = encode(&sample()).unwrap();
        for n in [0, 10, 60, bytes.len() / 2, bytes.len() - 1] {
            assert!(decode(&bytes[..n]).is_err(), "cut at {n}");
        }
        let with = |json: &str| {
            let mut z = zip::ZipWriter::new(Cursor::new(Vec::new()));
            let o = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
            z.start_file("mimetype", o).unwrap();
            z.write_all(MIME.as_bytes()).unwrap();
            z.start_file("document.json", o).unwrap();
            z.write_all(json.as_bytes()).unwrap();
            decode(&z.finish().unwrap().into_inner())
        };
        assert!(with("{\"version\":4}").unwrap_err().to_string().contains("newer"));
        assert!(with("{\"version\":1,\"canvas\":[512,512],\"name\":\"x\",\"margin\":0,\"next_id\":2,\"background\":{},\"layers\":[{\"id\":1,\"name\":\"a\",\"drawing\":\"../x.svg\",\"props\":{}}]}").unwrap_err().to_string().contains("missing"));
        let small = with("{\"version\":1,\"canvas\":[512,512],\"name\":\"x\",\"margin\":0,\"next_id\":1,\"background\":{},\"layers\":[]}").unwrap();
        assert_eq!(small.background, IconDoc::new("x").background, "what is not said has its default");
    }

    #[test]
    fn base64_is_padded_and_read_back() {
        for (a, b) in [("", ""), ("f", "Zg=="), ("fo", "Zm8="), ("foo", "Zm9v"), ("foob", "Zm9vYg==")] {
            assert_eq!(to_base64(a.as_bytes()), b);
            assert_eq!(from_base64(b).unwrap(), a.as_bytes());
        }
    }
}
