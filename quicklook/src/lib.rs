//! Looking into a file without opening it: Space shows a big preview over the window (pictures, a frame of a film or the
//! cover of a song, the start of a text, what is in a folder), the arrows go on to the next file while it is open. The
//! same previews fill the Information panel of the Dolphin look. They are made on threads and a few are kept.
//!
//! Any program can use it: `Previews::get_source(&Source)` (a path, an `Entry`, or bytes with a name) and `draw` for the card.
//! See "Before you write a UI piece of your own" in chebrium/docs/DEVELOPING.md.

mod more;

use chebrium::app::Waker;
use chebrium::draw::Align;
use chebrium::picture::Pic;
use chebrium::ui::{inside, Ui};
use chebrium::widgets::{self, fit, round_button, Round};
use memrium_core::fsops::{self, Entry, Kind};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// the longest side of a picture preview
const MAX_SIDE: u32 = 1600;
const TEXT_BYTES: usize = 48 * 1024;
const TEXT_LINES: usize = 300;
const KEEP: usize = 12;
/// how many things of a folder the preview lists
const ROWS: usize = 300;
const MARKDOWN_BYTES: usize = 400 * 1024;

#[derive(Clone, Default)]
pub struct Preview {
    pub pic: Option<Arc<Pic>>,
    pub text: Option<Vec<String>>,
    /// name/value lines: dimensions, length, what a folder holds
    pub facts: Vec<(String, String)>,
    /// what a folder holds, folders first (the first `ROWS`; `more` are left out)
    pub list: Option<(Vec<Row>, usize)>,
    /// a Markdown file, read and laid out (it keeps its own scroll)
    pub markdown: Option<Arc<Mutex<chebrium::markdown::MarkdownView>>>,
}

/// One thing in a folder, as the preview lists it.
#[derive(Clone)]
pub struct Row {
    pub name: String,
    pub is_dir: bool,
    pub size: u64,
    pub kind: Kind,
}

/// What to look at: a thing on disk, or bytes a program holds (a download, an attachment, a page's picture) with the name
/// they came under. The name decides the kind (its extension), as for a file.
#[derive(Clone)]
pub enum Source {
    Entry(Entry),
    Path(PathBuf),
    Bytes { name: String, data: Arc<[u8]> },
}

impl Source {
    pub fn path(p: impl Into<PathBuf>) -> Source {
        Source::Path(p.into())
    }

    pub fn bytes(name: impl Into<String>, data: impl Into<Arc<[u8]>>) -> Source {
        Source::Bytes { name: name.into(), data: data.into() }
    }

    /// The entry the card is drawn for (its name, its kind). None for a path that is not there.
    pub fn entry(&self) -> Option<Entry> {
        match self {
            Source::Entry(e) => Some(e.clone()),
            Source::Path(p) => entry_of(p),
            Source::Bytes { name, data } => Some(Entry { name: name.clone(), path: PathBuf::from(name), is_dir: false, size: data.len() as u64, modified: 0, hidden: false, kind: fsops::kind_of(name, false), app: None }),
        }
    }

    /// What tells one source from another in the cache of previews.
    fn key(&self) -> String {
        match self {
            Source::Entry(e) => e.path.to_string_lossy().into_owned(),
            Source::Path(p) => p.to_string_lossy().into_owned(),
            Source::Bytes { name, data } => {
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                data.hash(&mut h);
                format!("bytes:{name}:{}:{:x}", data.len(), h.finish())
            }
        }
    }
}

impl From<Entry> for Source {
    fn from(e: Entry) -> Source {
        Source::Entry(e)
    }
}

impl From<&Entry> for Source {
    fn from(e: &Entry) -> Source {
        Source::Entry(e.clone())
    }
}

fn entry_of(p: &Path) -> Option<Entry> {
    let m = std::fs::metadata(p).ok()?;
    let name = p.file_name()?.to_string_lossy().into_owned();
    let modified = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
    Some(Entry { hidden: name.starts_with('.'), kind: fsops::kind_of(&name, m.is_dir()), name, path: p.to_path_buf(), is_dir: m.is_dir(), size: m.len(), modified, app: None })
}

/// The preview of a source. Bytes are put in a file for the time it takes (the readers work on files), then it is removed.
pub fn make_source(src: &Source) -> Preview {
    match src {
        Source::Entry(e) => make(e),
        Source::Path(p) => entry_of(p).map(|e| make(&e)).unwrap_or_default(),
        Source::Bytes { name, data } => {
            let dir = std::env::var_os("XDG_CACHE_HOME").map(PathBuf::from).or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache"))).unwrap_or_else(std::env::temp_dir).join("memrium").join("quicklook");
            let _ = std::fs::create_dir_all(&dir);
            // (only the last part of the name: it came from outside)
            let leaf = Path::new(name).file_name().map_or_else(|| "file".to_string(), |n| n.to_string_lossy().into_owned());
            let key = src.key();
            let tag = key.rsplit(':').next().unwrap_or("0");
            let path = dir.join(format!("{}-{}-{leaf}", std::process::id(), tag));
            if std::fs::write(&path, &data[..]).is_err() {
                return Preview::default();
            }
            let mut e = entry_of(&path).unwrap_or_else(|| src.entry().unwrap());
            e.name = leaf;
            let p = make(&e);
            let _ = std::fs::remove_file(&path);
            p
        }
    }
}

#[derive(Default)]
pub struct Previews {
    made: Arc<Mutex<HashMap<String, Preview>>>,
    asked: Vec<String>,
    waker: Option<Waker>,
}

impl Previews {
    pub fn start(&mut self, waker: Waker) {
        self.waker = Some(waker);
    }

    /// The preview of `e` when it is made; asks for it otherwise.
    pub fn get(&mut self, e: &Entry) -> Option<Preview> {
        self.get_source(&Source::Entry(e.clone()))
    }

    /// The preview of `src` when it is made; asks for it otherwise (it is made on a thread, and the waker is woken).
    pub fn get_source(&mut self, src: &Source) -> Option<Preview> {
        let key = src.key();
        if let Some(p) = self.made.lock().ok().and_then(|m| m.get(&key).cloned()) {
            return Some(p);
        }
        if !self.asked.contains(&key) {
            self.asked.push(key.clone());
            let (made, waker, src) = (self.made.clone(), self.waker.clone(), src.clone());
            std::thread::spawn(move || {
                let p = make_source(&src);
                if let Ok(mut m) = made.lock() {
                    if m.len() >= KEEP {
                        // the oldest go (any will do: they are cheap to make again)
                        if let Some(k) = m.keys().next().cloned() {
                            m.remove(&k);
                        }
                    }
                    m.insert(key, p);
                }
                if let Some(w) = waker {
                    w.wake();
                }
            });
        }
        None
    }

    /// A file changed (rotated, renamed): its preview is made again.
    pub fn forget(&mut self) {
        self.asked.clear();
        if let Ok(mut m) = self.made.lock() {
            m.clear();
        }
    }
}

fn pic_of(img: image::DynamicImage) -> Arc<Pic> {
    let img = if img.width().max(img.height()) > MAX_SIDE { img.thumbnail(MAX_SIDE, MAX_SIDE) } else { img };
    let rgba = img.to_rgba8();
    Arc::new(Pic::from_rgba(rgba.width(), rgba.height(), rgba.as_raw()))
}

/// One frame of a film (a second in) or the cover of a song, by ffmpeg.
fn frame_of(path: &Path, cover: bool) -> Option<image::DynamicImage> {
    let mut c = std::process::Command::new("ffmpeg");
    c.args(["-v", "quiet", "-nostdin"]);
    if !cover {
        c.args(["-ss", "1"]);
    }
    c.arg("-i").arg(path);
    if cover {
        c.arg("-an");
    }
    c.args(["-frames:v", "1", "-vf", "scale='min(1280,iw)':-2", "-f", "image2pipe", "-vcodec", "png", "-"]);
    let out = c.stdin(std::process::Stdio::null()).stderr(std::process::Stdio::null()).output().ok()?;
    image::load_from_memory(&out.stdout).ok()
}

/// "1:23:45" / "3:07" of a film or song, by ffprobe.
fn duration_of(path: &Path) -> Option<String> {
    let out = std::process::Command::new("ffprobe").args(["-v", "quiet", "-show_entries", "format=duration", "-of", "csv=p=0"]).arg(path).stdin(std::process::Stdio::null()).output().ok()?;
    let secs: f64 = String::from_utf8_lossy(&out.stdout).trim().parse().ok()?;
    let s = secs.round() as u64;
    Some(if s >= 3600 { format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60) } else { format!("{}:{:02}", s / 60, s % 60) })
}

/// A Markdown file is drawn as a page, not shown as its text.
fn is_markdown(p: &Path) -> bool {
    p.extension().is_some_and(|x| ["md", "markdown", "mdx"].iter().any(|m| x.eq_ignore_ascii_case(m)))
}

fn is_text(e: &Entry) -> bool {
    matches!(e.kind, Kind::Code | Kind::Text) && !e.name.to_lowercase().ends_with(".pdf") && !e.name.to_lowercase().ends_with(".docx") && !e.name.to_lowercase().ends_with(".odt") && !e.name.to_lowercase().ends_with(".doc") && !e.name.to_lowercase().ends_with(".epub") || (e.kind == Kind::Other && memrium_core::mimeapps::mime_of(&e.path).starts_with("text/"))
}

pub fn make(e: &Entry) -> Preview {
    let mut p = Preview::default();
    if e.is_dir {
        let (mut dirs, mut files, mut bytes) = (0usize, 0usize, 0u64);
        let mut rows: Vec<Row> = Vec::new();
        for x in std::fs::read_dir(&e.path).into_iter().flatten().flatten().take(20_000) {
            let Ok(m) = x.metadata() else { continue };
            let name = x.file_name().to_string_lossy().into_owned();
            if m.is_dir() {
                dirs += 1;
            } else {
                files += 1;
                bytes += m.len();
            }
            // (what is hidden stays out of the list, as in the window)
            if !name.starts_with('.') {
                rows.push(Row { kind: fsops::kind_of(&name, m.is_dir()), name, is_dir: m.is_dir(), size: m.len() });
            }
        }
        rows.sort_by(|a, b| b.is_dir.cmp(&a.is_dir).then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase())));
        let more = rows.len().saturating_sub(ROWS);
        rows.truncate(ROWS);
        p.list = Some((rows, more));
        p.facts.push(("Contains".into(), chebrium::i18n::trf("{} folders, {} files", &[dirs.to_string(), files.to_string()])));
        if bytes > 0 {
            p.facts.push(("Files here".into(), fsops::human_size(bytes)));
        }
        return p;
    }
    // an extension that names this kind shows it (when it cannot, what is built in goes on)
    if let Some(p) = by_extension(e) {
        return p;
    }
    p.facts.push(("Size".into(), fsops::human_size(e.size)));
    match e.kind {
        // a saved icon document: the icon in four looks side by side
        Kind::Image if memrium_core::thumbs::is_memicon(&e.path) => {
            use memrium_core::icondoc::Appearance;
            if let Ok(doc) = memrium_core::icondoc::load(&e.path) {
                p.facts.push(("Icon".into(), doc.name.clone()));
                p.facts.push(("Layers".into(), doc.nodes.len().to_string()));
            }
            // (only the looks that are the document's own: the clear and tinted ones are drawn over the wallpaper and in the
            // desktop's accent, so on their own they only look washed out)
            let looks = [Appearance::Default, Appearance::Dark];
            p.pic = memrium_core::thumbs::memicon_looks(&e.path, &looks, 384).map(|i| pic_of(image::DynamicImage::ImageRgba8(i)));
        }
        Kind::Image => {
            if let Ok((w, h)) = image::image_dimensions(&e.path) {
                p.facts.push(("Dimensions".into(), format!("{w} × {h}")));
            }
            let img = if e.name.to_lowercase().ends_with(".svg") { memrium_core::apps::load_icon_file(&e.path, 1024).map(image::DynamicImage::ImageRgba8) } else { image::open(&e.path).ok() };
            p.pic = img.map(pic_of);
        }
        Kind::Video | Kind::Audio => {
            if let Some(d) = duration_of(&e.path) {
                p.facts.push(("Length".into(), d));
            }
            p.pic = frame_of(&e.path, e.kind == Kind::Audio).map(|i| {
                if e.kind == Kind::Video {
                    p.facts.push(("Frame".into(), format!("{} × {}", i.width(), i.height())));
                }
                pic_of(i)
            });
        }
        _ if e.name.to_lowercase().ends_with(".pdf") => {
            if let Some((img, pages)) = memrium_core::thumbs::pdf_page(&e.path) {
                p.facts.push(("Pages".into(), pages.to_string()));
                p.pic = Some(pic_of(image::DynamicImage::ImageRgba8(img)));
            }
        }
        Kind::Archive if memrium_core::archive::is_archive(&e.path) => {
            if let Ok(list) = memrium_core::archive::list(&e.path) {
                let files = list.iter().filter(|x| !x.is_dir).count();
                let bytes: u64 = list.iter().map(|x| x.size).sum();
                p.facts.push(("Contains".into(), chebrium::i18n::trf("{} folders, {} files", &[(list.len() - files).to_string(), files.to_string()])));
                p.facts.push(("Unpacked".into(), fsops::human_size(bytes)));
                let mut lines: Vec<String> = list.iter().take(TEXT_LINES).map(|x| if x.is_dir { format!("{}", x.path) } else { format!("{}    {}", x.path, fsops::human_size(x.size)) }).collect();
                if list.len() > TEXT_LINES {
                    lines.push("…".into());
                }
                p.text = Some(lines);
            }
        }
        _ if more::is_font(&e.path) => {
            if let Some((img, facts)) = more::font_sample(&e.path) {
                p.facts.extend(facts);
                p.pic = Some(pic_of(image::DynamicImage::ImageRgba8(img)));
            }
        }
        _ if more::is_model(&e.path) => {
            if let Some((img, facts)) = more::model_picture(&e.path) {
                p.facts.extend(facts);
                p.pic = Some(pic_of(image::DynamicImage::ImageRgba8(img)));
            }
        }
        _ if more::is_document(&e.path) => {
            if let Some(mut lines) = more::document_text(&e.path, TEXT_LINES) {
                if lines.len() >= TEXT_LINES {
                    lines.push("…".into());
                }
                p.text = Some(lines);
            }
        }
        _ if is_text(e) => {
            let mut buf = vec![0u8; TEXT_BYTES];
            let n = std::fs::File::open(&e.path).and_then(|mut f| std::io::Read::read(&mut f, &mut buf)).unwrap_or(0);
            let text = String::from_utf8_lossy(&buf[..n]);
            let mut lines: Vec<String> = text.lines().take(TEXT_LINES).map(|l| l.replace('\t', "    ")).collect();
            if n == TEXT_BYTES || text.lines().count() > TEXT_LINES {
                lines.push("…".into());
            }
            p.facts.push(("Lines".into(), if n < TEXT_BYTES { text.lines().count().to_string() } else { format!("{}+", text.lines().count()) }));
            p.text = Some(lines);
        }
        _ => {}
    }
    if is_markdown(&e.path) {
        let mut buf = vec![0u8; MARKDOWN_BYTES];
        let n = std::fs::File::open(&e.path).and_then(|mut f| std::io::Read::read(&mut f, &mut buf)).unwrap_or(0);
        let mut view = chebrium::markdown::MarkdownView::new(&String::from_utf8_lossy(&buf[..n]));
        // the pictures it names that lie beside it
        let dir = e.path.parent().unwrap_or(Path::new("."));
        for url in view.images_wanted().into_iter().take(12) {
            let local = !url.contains("://") && !url.starts_with("data:");
            if let Some(img) = local.then(|| fsops::path_of_uri(&format!("file:///{url}"))).flatten().map(|p| dir.join(p.strip_prefix("/").unwrap_or(&p))).filter(|p| p.is_file()).and_then(|p| image::open(p).ok()) {
                view.set_image(&url, pic_of(img));
            }
        }
        p.markdown = Some(Arc::new(Mutex::new(view)));
    }
    let mime = memrium_core::mimeapps::mime_of(&e.path);
    let kind = if memrium_core::thumbs::is_memicon(&e.path) { "Icon document".to_string() } else { memrium_core::mimeapps::describe(&mime) };
    p.facts.push(("Type".into(), kind));
    p
}

/// The picture an extension made, read with limits (it is outside code: a small file may claim a huge picture).
fn decode_limited(path: &Path) -> Option<image::DynamicImage> {
    let mut reader = image::ImageReader::open(path).ok()?.with_guessed_format().ok()?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(8192);
    limits.max_image_height = Some(8192);
    limits.max_alloc = Some(256 * 1024 * 1024);
    reader.limits(limits);
    reader.decode().ok()
}

/// What an extension showed, as a preview of the file: its own lines first, then the size and the type as for any file.
fn looked(e: &Entry, l: memrium_core::plugins::Looked) -> Preview {
    let mut p = Preview::default();
    if let Some(file) = &l.picture {
        p.pic = decode_limited(file).map(pic_of);
        let _ = std::fs::remove_file(file);
    }
    p.text = l.text;
    if let Some(md) = l.markdown {
        p.markdown = Some(Arc::new(Mutex::new(chebrium::markdown::MarkdownView::new(&md))));
    }
    p.facts.push(("Size".into(), fsops::human_size(e.size)));
    p.facts.extend(l.facts);
    p.facts.push(("Type".into(), memrium_core::mimeapps::describe(&memrium_core::mimeapps::mime_of(&e.path))));
    p.facts.push(("Shown by".into(), l.plugin));
    p
}

/// The preview an installed extension makes of `e`, when one names its kind and has something to show.
fn by_extension(e: &Entry) -> Option<Preview> {
    let mime = memrium_core::mimeapps::mime_of(&e.path);
    let l = memrium_core::plugins::look(&e.path, &mime)?;
    let p = looked(e, l);
    (p.pic.is_some() || p.text.is_some() || p.markdown.is_some()).then_some(p)
}

/// What the Quick Look card wants done after a frame.
pub enum Action {
    None,
    Close,
    Open,
}

/// Draw the Quick Look card of `e` over the window. `icon` is drawn while the preview is being made and for files that
/// have none.
pub fn draw(ui: &mut Ui<'_>, size: [f32; 2], e: &Entry, preview: Option<&Preview>, icon: Option<&Arc<Pic>>, scroll: &mut f32, zoom: &mut [f32; 2]) -> Action {
    let [w, h] = size;
    let (ink, dark) = (ui.ink, ui.dark);
    let t = ui.ease(77_001, 1.0, 16.0);
    ui.fill([0.0, 0.0, w, h], 0.0, [0.0; 3], 0.30 * t);
    let cw = (w - 80.0).clamp(240.0, 1100.0);
    let ch = (h - 70.0).clamp(200.0, 860.0);
    let s = 0.94 + 0.06 * t;
    let card = [(w - cw * s) / 2.0, (h - ch * s) / 2.0, cw * s, ch * s];
    let paper = if dark { [0.15, 0.155, 0.17] } else { [0.985, 0.985, 0.99] };
    ui.fill([card[0] - 1.0, card[1] - 1.0, card[2] + 2.0, card[3] + 2.0], 15.0, [0.0; 3], 0.18 * t);
    ui.fill(card, 14.0, paper, 0.97 * t);
    // the header: the name, Open, close
    let head = 46.0;
    let name = fit(ui, &e.name, 14.0, true, card[2] - 220.0);
    ui.text_raw(card[0] + 18.0, card[1] + 28.0, &name, 14.0, true, ink, 0.95 * t, Align::Left);
    let mut act = Action::None;
    if round_button(ui, card[0] + card[2] - 26.0, card[1] + head / 2.0, "x", Round::ink(28.0).glyph(15.0)) {
        act = Action::Close;
    }
    let ob = [card[0] + card[2] - 52.0 - 84.0, card[1] + 9.0, 84.0, 28.0];
    if ui.button(ob, if e.is_dir { "Open" } else { "Open" }, true) {
        act = Action::Open;
    }
    ui.fill([card[0], card[1] + head, card[2], 1.0], 0.0, ink, 0.08 * t);
    let body = [card[0] + 16.0, card[1] + head + 12.0, card[2] - 32.0, card[3] - head - 12.0 - 44.0];
    // Ctrl and the wheel: the size of the text or of the picture (the wheel is then not for scrolling)
    if ui.mods.ctrl && ui.scroll != 0.0 && inside(ui.mouse, card) {
        // a notch of the wheel is a tenth more or less; smooth scrolling piles up to whole notches
        zoom[1] += -ui.scroll;
        let steps = (zoom[1] / 30.0).trunc();
        zoom[1] -= steps * 30.0;
        zoom[0] = (zoom[0] * 1.1f32.powf(steps)).clamp(0.5, 5.0);
        ui.scroll = 0.0;
    }
    let zoom = zoom[0];
    match preview {
        Some(Preview { pic: Some(pic), .. }) => {
            let (pw, ph) = (pic.w as f32, pic.h as f32);
            // fitted, never blown up past twice its size
            let k = (body[2] / pw).min(body[3] / ph).min(2.0) * zoom;
            let (dw, dh) = (pw * k, ph * k);
            let r = [body[0] + (body[2] - dw) / 2.0, body[1] + (body[3] - dh) / 2.0, dw, dh];
            ui.push_clip(body);
            ui.picture(r, pic, [0.0, 0.0, pw, ph], t);
            ui.pop_clip();
        }
        Some(Preview { markdown: Some(view), .. }) => {
            let link = view.lock().ok().and_then(|mut v| {
                let want = 15.0 * zoom;
                if (v.size - want).abs() > 0.01 {
                    v.set_size(want);
                }
                v.show(ui, body)
            });
            // a web address goes to the browser; the rest of the links lead nowhere from here
            if let Some(l) = link.filter(|l| l.starts_with("http://") || l.starts_with("https://")) {
                let _ = std::process::Command::new("xdg-open").arg(l).stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).spawn();
            }
        }
        Some(Preview { list: Some((rows, more)), .. }) => {
            if rows.is_empty() {
                let (cx, cy) = (body[0] + body[2] / 2.0, body[1] + body[3] / 2.0 - 10.0);
                ui.glyph(cx, cy - 20.0, 44.0, "folder", ui.accent, 0.5 * t);
                ui.text(cx, cy + 36.0, "Empty folder", 13.0, false, ink, 0.55 * t, Align::Center);
            } else {
                let lh = 30.0;
                let n = rows.len() + usize::from(*more > 0);
                let area = widgets::scroll_area(ui, body, n as f32 * lh + 8.0, scroll);
                for i in area.rows(lh, n) {
                    let y = area.y(4.0 + i as f32 * lh);
                    if i % 2 == 1 {
                        ui.fill([body[0], y, body[2] - widgets::BAR_ZONE, lh], 6.0, ink, 0.035 * t);
                    }
                    let Some(r) = rows.get(i) else {
                        ui.text(body[0] + 14.0, y + 20.0, &chebrium::i18n::trf("… and {} more", &[more.to_string()]), 12.5, false, ink, 0.55 * t, Align::Left);
                        continue;
                    };
                    let tint = if r.is_dir { ui.accent } else { r.kind.tint(ui.accent) };
                    ui.glyph(body[0] + 24.0, y + lh / 2.0, 17.0, if r.is_dir { "folder" } else { r.kind.icon() }, tint, t);
                    let right = body[0] + body[2] - widgets::BAR_ZONE - 12.0;
                    if !r.is_dir {
                        ui.text_raw(right, y + 20.0, &fsops::human_size(r.size), 12.0, false, ink, 0.5 * t, Align::Right);
                    }
                    let name = fit(ui, &r.name, 13.5, false, body[2] - 140.0 - widgets::BAR_ZONE);
                    ui.text_raw(body[0] + 46.0, y + 20.0, &name, 13.5, r.is_dir, ink, 0.9 * t, Align::Left);
                }
                area.end(ui);
            }
        }
        Some(Preview { text: Some(lines), .. }) => {
            let (lh, font) = (17.0 * zoom, 12.5 * zoom);
            let area = widgets::scroll_area(ui, body, lines.len() as f32 * lh + 8.0, scroll);
            for i in area.rows(lh, lines.len()) {
                let y = area.y(4.0 + i as f32 * lh);
                let line = fit(ui, &lines[i], font, false, body[2] - 60.0);
                ui.text_raw(body[0] + 40.0, y + lh * 0.76, &line, font, false, ink, 0.88 * t, Align::Left);
                ui.text_raw(body[0] + 30.0, y + lh * 0.76, &(i + 1).to_string(), (10.5 * zoom).max(8.0), false, ink, 0.3 * t, Align::Right);
            }
            area.end(ui);
        }
        _ => {
            let (cx, cy) = (body[0] + body[2] / 2.0, body[1] + body[3] / 2.0 - 20.0);
            match icon {
                Some(pic) => ui.picture([cx - 64.0, cy - 64.0, 128.0, 128.0], pic, [0.0, 0.0, pic.w as f32, pic.h as f32], t),
                None => ui.glyph(cx, cy, 72.0, e.kind.icon(), e.kind.tint(ui.accent), t),
            }
            if preview.is_none() {
                ui.text(cx, cy + 96.0, "Loading…", 12.5, false, ink, 0.5 * t, Align::Center);
            }
        }
    }
    // the facts along the foot
    if let Some(p) = preview {
        let line: Vec<String> = p.facts.iter().map(|(k, v)| format!("{}: {v}", chebrium::i18n::tr(k))).collect();
        let line = fit(ui, &line.join("   ·   "), 12.0, false, card[2] - 36.0);
        ui.text_raw(card[0] + card[2] / 2.0, card[1] + card[3] - 17.0, &line, 12.0, false, ink, 0.6 * t, Align::Center);
    }
    if ui.click && !inside(ui.mouse, card) {
        act = Action::Close;
    }
    act
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wait(src: &Source) -> Preview {
        let mut previews = Previews::default();
        for _ in 0..200 {
            if let Some(p) = previews.get_source(src) {
                return p;
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        panic!("no preview in 5 s");
    }

    #[test]
    fn text_from_bytes_is_shown_like_a_file_and_leaves_nothing_behind() {
        let p = wait(&Source::bytes("notes.txt", b"one\ntwo\n".to_vec()));
        assert_eq!(p.text.as_deref(), Some(&["one".to_string(), "two".to_string()][..]));
        assert!(p.facts.iter().any(|(k, v)| k == "Lines" && v == "2"));
    }

    #[test]
    fn markdown_from_bytes_is_laid_out() {
        let p = wait(&Source::bytes("a.md", b"# Title\n\ntext".to_vec()));
        assert!(p.markdown.is_some());
    }

    #[test]
    fn a_picture_from_bytes_gets_its_size() {
        let mut png = Vec::new();
        image::DynamicImage::ImageRgba8(image::RgbaImage::new(7, 5)).write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png).unwrap();
        let p = wait(&Source::bytes("../../x/pic.png", png));
        assert!(p.pic.is_some());
        assert!(p.facts.iter().any(|(k, v)| k == "Dimensions" && v == "7 × 5"));
    }

    #[test]
    fn what_an_extension_showed_becomes_a_preview_and_its_picture_is_taken() {
        let dir = std::env::temp_dir().join(format!("memrium-quicklook-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut png = Vec::new();
        image::DynamicImage::ImageRgba8(image::RgbaImage::new(6, 4)).write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png).unwrap();
        let (good, bad) = (dir.join("a.img"), dir.join("b.img"));
        std::fs::write(&good, &png).unwrap();
        std::fs::write(&bad, b"not a picture").unwrap();
        let e = Source::bytes("plan.ics", b"x".to_vec()).entry().unwrap();
        let said = |picture: &Path| memrium_core::plugins::Looked { plugin: "icalook".into(), picture: Some(picture.to_path_buf()), text: Some(vec!["one".into()]), markdown: Some("# Hi".into()), facts: vec![("Events".into(), "2".into())] };
        let p = looked(&e, said(&good));
        assert!(p.pic.is_some() && p.markdown.is_some() && p.text.is_some());
        assert!(!good.exists(), "the picture file is taken");
        assert!(p.facts.iter().any(|(k, v)| k == "Events" && v == "2") && p.facts.iter().any(|(k, v)| k == "Shown by" && v == "icalook"));
        // what is not a picture is no picture, and its file goes too
        assert!(looked(&e, said(&bad)).pic.is_none());
        assert!(!bad.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// With a host running and `plugins/icalook` installed (XDG_DATA_HOME and XDG_RUNTIME_DIR pointing at a scratch place):
    /// the whole way, from a file to the page an extension made of it.
    #[test]
    #[ignore = "needs memrium_plugins running with icalook installed"]
    fn a_calendar_is_shown_by_its_extension() {
        let dir = std::env::temp_dir().join(format!("memrium-quicklook-e2e-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("plan.ics");
        std::fs::write(&file, "BEGIN:VCALENDAR\nBEGIN:VEVENT\nSUMMARY:Lunch\nDTSTART:20261224T120000Z\nEND:VEVENT\nEND:VCALENDAR\n").unwrap();
        let p = make(&entry_of(&file).unwrap());
        let _ = std::fs::remove_dir_all(&dir);
        assert!(p.markdown.is_some(), "the extension's page");
        assert!(p.text.is_none(), "not the plain text of the built-in preview");
        assert!(p.facts.iter().any(|(k, v)| k == "Shown by" && v == "icalook"), "{:?}", p.facts);
        assert!(p.facts.iter().any(|(k, v)| k == "Events" && v == "1"));
    }

    #[test]
    fn the_name_of_bytes_cannot_leave_the_cache_folder() {
        let s = Source::bytes("../../evil.txt", b"x".to_vec());
        let p = wait(&s);
        assert!(p.text.is_some());
        assert!(!Path::new("../../evil.txt").exists());
    }

    #[test]
    fn a_missing_path_gives_an_empty_preview() {
        assert!(Source::path("/nonexistent/zzz.txt").entry().is_none());
        let p = make_source(&Source::path("/nonexistent/zzz.txt"));
        assert!(p.text.is_none() && p.pic.is_none());
    }
}
