//! The engine's drawing (`sommerso_engine::iconrender`), and what the desktop makes with it: the icon themes, a picture of
//! each document in every look and size, kept up to date with the documents, the glass and the accent.

pub use sommerso_engine::iconrender::*;

use crate::icondoc::*;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use sommerso_engine::{Card, Engine, Settings};
pub use sommerso_engine::Stop;
use std::ops::{Deref, DerefMut};
use std::sync::{Mutex, OnceLock};

/// The engine's renderer on the desktop's `engine`, with the desktop's accent.
pub struct Renderer {
    engine: sommerso_engine::iconrender::Renderer,
    /// draw a theme's pictures again even where they are there already, drawn from the very same (`write_pages`)
    redraw: bool,
    /// the sizes a theme is written in now, when not all of them (`theme_size_steps`)
    sizes: Option<&'static [u32]>,
}

fn hash_of(parts: &[&dyn Fn(&mut std::collections::hash_map::DefaultHasher)]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    parts.iter().for_each(|p| p(&mut h));
    h.finish()
}

/// What the desktop's icons are made of now: the accent and the clear style (what the user's tuning said when it was last
/// read or changed).
static ACCENT: Mutex<Option<[f32; 3]>> = Mutex::new(None);
static CLEAR: Mutex<ClearStyle> = Mutex::new(ClearStyle::Frost);

/// The engine of the desktop's programs, one a process. It uses the dedicated card only when the GPU preset would start a
/// program on it now (gpu.toml: on mains power by default). `MEMRIUM_ICONS_CPU=1` keeps the drawing on the processor;
/// `MEMRIUM_ICONS_ANY_GPU=1` takes any card (to compare the two).
pub fn engine() -> &'static Engine {
    static ENGINE: OnceLock<Engine> = OnceLock::new();
    ENGINE.get_or_init(|| {
        let set = |name| std::env::var_os(name).is_some();
        let card = if set("MEMRIUM_ICONS_CPU") {
            Card::Never
        } else if set("MEMRIUM_ICONS_ANY_GPU") {
            Card::Any
        } else {
            Card::DedicatedWhen(|| crate::gpu::wants_discrete(crate::gpu::load_mode(), None, crate::gpu::on_ac()))
        };
        Engine::new(Settings { card, note: |text| eprintln!("[icons] {text}") })
    })
}

/// The colour of the tinted looks: the accent of the desktop, until another is set.
pub fn tint() -> [f32; 3] {
    *ACCENT.lock().unwrap().get_or_insert_with(|| chebrium::theme::Appearance::load().accent)
}

/// Draw the tinted looks in `c` from now on. (A `Renderer` that is there already keeps its own `tint`.)
pub fn set_tint(c: [f32; 3]) {
    *ACCENT.lock().unwrap() = Some(c);
}

/// The clear style the settings of the clear looks are worked out for.
pub fn clear_style() -> ClearStyle {
    *CLEAR.lock().unwrap()
}

pub fn set_clear_style(style: ClearStyle) {
    *CLEAR.lock().unwrap() = style;
}

/// What the clear and tinted looks are made of now.
pub fn palette() -> Palette {
    Palette { tint: tint(), clear: clear_style(), sharp: true }
}

/// `Palette::props` of the desktop's palette.
pub fn effective_props(node: &Node, app: Appearance) -> Props {
    palette().props(node, app)
}

/// `Palette::set_props` of the desktop's palette.
pub fn set_node_props(node: &mut Node, app: Appearance, p: Props) {
    palette().set_props(node, app, p)
}

/// `Palette::background` of the desktop's palette.
pub fn background_for(doc: &IconDoc, app: Appearance) -> Background {
    palette().background(doc, app)
}

/// `Palette::set_background` of the desktop's palette.
pub fn set_background(doc: &mut IconDoc, app: Appearance, b: Background) {
    palette().set_background(doc, app, b)
}

/// Where the user's tuning of the glass is kept, for the editor, the theme and the next session.
fn tune_path() -> std::path::PathBuf {
    chebrium::paths::config_dir().join("icon-glass")
}

/// The user's tuning of the glass (the reference where there is none). The clear style follows it from now on.
pub fn load_tune() -> GlassTune {
    let tune = GlassTune::from_text(&std::fs::read_to_string(tune_path()).unwrap_or_default());
    set_clear_style(tune.clear_style());
    tune
}

/// Keeps the tuning.
pub fn save_tune(tune: &GlassTune) {
    let path = tune_path();
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let _ = std::fs::write(path, tune.to_text());
}

impl Renderer {
    #[allow(clippy::new_without_default)]
    pub fn new() -> Renderer {
        let mut r = sommerso_engine::iconrender::Renderer::new(engine());
        r.tint = tint();
        Renderer { engine: r, redraw: false, sizes: None }
    }

    /// See the engine's.
    pub fn full_samples(n: usize) -> u32 {
        sommerso_engine::iconrender::Renderer::full_samples(n)
    }

    /// See the engine's.
    pub fn placement(doc: &IconDoc, app: Appearance, id: u32) -> Option<(f32, [f32; 2], bool)> {
        sommerso_engine::iconrender::Renderer::placement(doc, app, id)
    }
}

impl Deref for Renderer {
    type Target = sommerso_engine::iconrender::Renderer;
    fn deref(&self) -> &Self::Target {
        &self.engine
    }
}

impl DerefMut for Renderer {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.engine
    }
}

/// `Engine::wait_for_card` of the desktop's engine.
pub fn wait_for_card(limit: std::time::Duration) -> bool {
    engine().wait_for_card(limit)
}

// ----------------------------------------------------------------------------------------------- the icon theme

pub const THEME_NAME: &str = "Memrium-Icons";
const THEME_SIZES: [u32; 4] = [48, 64, 128, 256];

/// The sizes in the two steps of a redrawing the shell waits for (a new accent, another clear style): first those the
/// shell shows nearly everywhere (its icons are 128 pixels and smaller ones made of that), which is a quarter of the work,
/// then the big one, which only icons drawn larger than that use. The shell is told after each step.
fn theme_size_steps() -> [&'static [u32]; 2] {
    let (quick, big) = THEME_SIZES.split_at(3);
    [quick, big]
}

/// Where the theme is written: `~/.local/share/icons/Memrium-Icons`.
pub fn theme_dir() -> std::path::PathBuf {
    let base = std::env::var("XDG_DATA_HOME").map(std::path::PathBuf::from).unwrap_or_else(|_| std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".local/share"));
    base.join("icons").join(THEME_NAME)
}

/// The file the shell watches: it is touched whenever the theme was written, so that the shell reads the icons again.
pub fn marker_path() -> std::path::PathBuf {
    theme_dir().join(".rebuilt")
}

pub fn touch_marker() {
    let _ = std::fs::create_dir_all(theme_dir());
    let at = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let _ = std::fs::write(marker_path(), at.to_string());
}

/// The looks the theme is written in, each as a theme of its own: the look and the end of the theme's name. The default
/// look is `Memrium-Icons` itself.
pub const THEME_LOOKS: [(Appearance, &str); 7] = [
    (Appearance::Default, ""),
    (Appearance::Dark, "-Dark"),
    (Appearance::ClearLight, "-Clear-Light"),
    (Appearance::ClearDark, "-Clear-Dark"),
    (Appearance::TintedLight, "-Tinted-Light"),
    (Appearance::TintedDark, "-Tinted-Dark"),
    (Appearance::TintedLight, ICON_TINT_SUFFIX),
];

/// The theme of the tinted look in which every icon has a colour of its own (its own), not the shell's accent.
pub const ICON_TINT_SUFFIX: &str = "-Tinted-Icon";

/// Tinted looks that follow the shell's accent (the one tinted by the icons does not).
fn follows_accent(look: Appearance, suffix: &str) -> bool {
    look.is_tinted() && suffix != ICON_TINT_SUFFIX
}

/// The folder of the theme of one look, next to `base`.
fn look_dir(base: &std::path::Path, suffix: &str) -> std::path::PathBuf {
    let name = base.file_name().map_or(String::new(), |n| n.to_string_lossy().to_string());
    base.with_file_name(format!("{name}{suffix}"))
}

/// Every folder the editor writes themes into, for removing them.
pub fn theme_dirs() -> Vec<std::path::PathBuf> {
    THEME_LOOKS.iter().map(|(_, suffix)| look_dir(&theme_dir(), suffix)).collect()
}

fn write_index(out: &std::path::Path, source: &str) -> Result<(), String> {
    let name = out.file_name().map_or(THEME_NAME.to_string(), |n| n.to_string_lossy().to_string());
    let each = || IconContext::THEMED.iter().flat_map(|c| THEME_SIZES.iter().map(move |s| (*c, *s)));
    let dirs = each().map(|(c, s)| format!("{s}x{s}/{}", c.dir())).collect::<Vec<_>>().join(",");
    let sections: String = each().map(|(c, s)| format!("[{s}x{s}/{}]\nContext={}\nSize={s}\nType=Fixed\n\n", c.dir(), c.theme_context())).collect();
    let index = format!("[Icon Theme]\nName={name}\nComment=Application icons made with Sommerso\nInherits={source},hicolor\n\nDirectories={dirs}\n\n{sections}");
    let path = out.join("index.theme");
    if std::fs::read(&path).is_ok_and(|have| have == index.as_bytes()) {
        return Ok(());
    }
    put_file(&path, index.as_bytes())
}

/// The end of the name of a file that is still being written (left behind only by a program that was killed: `prune` clears
/// them away).
const PART: &str = ".part";

/// A name beside `path` for what will take its place, this thread's alone.
fn part_of(path: &std::path::Path) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let name = path.file_name().map_or(String::new(), |n| n.to_string_lossy().to_string());
    path.with_file_name(format!(".{name}.{}-{}{PART}", std::process::id(), NEXT.fetch_add(1, Relaxed)))
}

/// Put what is at `part` in the place of `path` in one step: a program that reads the theme meanwhile sees the old one or
/// the new one, never a half or nothing.
fn swap_in(part: &std::path::Path, path: &std::path::Path) -> Result<(), String> {
    std::fs::rename(part, path).map_err(|e| {
        let _ = std::fs::remove_file(part);
        format!("{}: {e}", path.display())
    })
}

/// Write a file of a theme in one step (see `swap_in`). A link of that name is replaced, not written through.
fn put_file(path: &std::path::Path, bytes: &[u8]) -> Result<(), String> {
    let part = part_of(path);
    std::fs::write(&part, bytes).map_err(|e| {
        let _ = std::fs::remove_file(&part);
        format!("{}: {e}", path.display())
    })?;
    swap_in(&part, path)
}

/// The right to write into the themes, held by one build at a time, whatever program it runs in (the editor, the shell
/// drawing the tinted looks in a new accent): let go when dropped, or when the program ends.
struct ThemeLock(#[allow(dead_code)] std::fs::File);

/// Wait for the right to write into the themes next to `out`; an error when `cancel` says so first.
fn lock_themes(out: &std::path::Path, cancel: &dyn Fn() -> bool) -> Result<ThemeLock, String> {
    use std::os::fd::AsRawFd;
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let path = out.join(".lock");
    let file = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    loop {
        // SAFETY: the descriptor is the open file's
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0 {
            return Ok(ThemeLock(file));
        }
        let e = std::io::Error::last_os_error();
        match e.raw_os_error() {
            Some(libc::EWOULDBLOCK) | Some(libc::EINTR) => {}
            // (a file system without locks: go on without)
            _ => return Ok(ThemeLock(file)),
        }
        if cancel() {
            return Err("cancelled".into());
        }
        std::thread::sleep(std::time::Duration::from_millis(30));
    }
}

/// What a build did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Built {
    /// the pictures drawn now, and those that were there already, drawn from the very same
    pub drawn: usize,
    pub kept: usize,
    /// links made or turned, and files of icons that are gone removed
    pub links: usize,
    pub removed: usize,
    /// the icons that could not be drawn, and why: their old pictures stay
    pub failed: Vec<(String, String)>,
}

impl Built {
    pub fn pictures(&self) -> usize {
        self.drawn + self.kept
    }

    /// Whether anything in the themes is not as it was.
    pub fn changed(&self) -> bool {
        self.drawn + self.links + self.removed > 0
    }

    fn add(&mut self, o: Built) {
        self.drawn += o.drawn;
        self.kept += o.kept;
        self.links += o.links;
        self.removed += o.removed;
        self.failed.extend(o.failed);
    }
}

/// Tell the programs that the themes changed: the shell by the marker, and the others (GTK, Qt) by the time of each theme's
/// own folder, which is all that they look at (the icon theme specification).
fn announce() {
    let now = std::time::SystemTime::now();
    for dir in theme_dirs().into_iter().flat_map(|d| [live_dir(&d), d]) {
        if let Ok(f) = std::fs::File::open(&dir) {
            let _ = f.set_modified(now);
        }
    }
    touch_marker();
}

/// The end of the name of the theme that holds the clear looks without their plate (`Memrium-Icons-Clear-Light-Live`): the
/// shell draws the plate of those icons itself, as live glass that bends and frosts what is really behind them. It inherits
/// the clear theme, so an icon without a document comes from there as it is.
pub const LIVE_SUFFIX: &str = "-Live";

/// The looks whose plate the shell draws live.
pub fn is_live_look(look: Appearance) -> bool {
    matches!(look, Appearance::ClearLight | Appearance::ClearDark)
}

/// The theme of the live version of a look, next to its theme `look_out`.
fn live_dir(look_out: &std::path::Path) -> std::path::PathBuf {
    let name = look_out.file_name().map_or(String::new(), |n| n.to_string_lossy().to_string());
    look_out.with_file_name(format!("{name}{LIVE_SUFFIX}"))
}

/// How the shell draws the plate of a live icon of `size` px: the side of the plate and its corner radius, negative for the
/// continuous corners of a squircle (as `glass.wgsl`'s `sd_shape` takes it). None: the icons have no plate.
pub fn live_plate(tune: &GlassTune, size: f32) -> Option<(f32, f32)> {
    let side = size * plate_fit();
    let half = side / 2.0;
    let r = match tune.plate {
        Shape::None => return None,
        Shape::Circle => half,
        Shape::Rounded => (0.44 * tune.corner).clamp(0.04, 1.0) * half,
        // a superellipse of exponent k reaches 0.5^(1/k) of its half along the diagonal; the shell's continuous corner (a
        // cube-root curve of radius r) reaches 1 - (1 - 0.5^(1/3)) r there: the radius that meets the same point
        Shape::Squircle => -squircle_radius((2.0 + 3.0 / tune.corner.max(0.2)).min(14.0), half),
        Shape::Super => -squircle_radius((5.0 / tune.corner.max(0.4)).clamp(2.5, 12.0), half),
    };
    Some((side, r))
}

fn squircle_radius(k: f32, half: f32) -> f32 {
    let diag = 0.5f32.powf(1.0 / k);
    ((1.0 - diag) / (1.0 - 0.5f32.powf(1.0 / 3.0)) * half).clamp(0.05 * half, half)
}

/// One look of an icon to be written into the folder of a theme; `bare`: without its plate, for the live version.
struct Page {
    look: Appearance,
    bare: bool,
    out: std::path::PathBuf,
}

/// The pages of a look whose theme is `look_out`: its own, and its live version's (which stands next to it).
fn pages_of(look: Appearance, look_out: &std::path::Path) -> Vec<Page> {
    let mut pages = vec![Page { look, bare: false, out: look_out.to_path_buf() }];
    if is_live_look(look) {
        pages.push(Page { look, bare: true, out: live_dir(look_out) });
    }
    pages
}

/// One icon drawn in the looks `pages`, written into their theme folders in every size of the theme. Each size is drawn on
/// its own pixels (a smaller copy shrunk from a big picture is soft: its edges fall between the pixels). A picture that is
/// there already, drawn from the very same, is left as it is.
fn write_pages(renderer: &mut Renderer, doc: &IconDoc, pages: &[Page]) -> Result<Built, String> {
    let plain = {
        let mut d = doc.clone();
        d.name.clear();
        crate::icondoc::encode(&d)
    };
    let own = hash_of(&[&|h| plain.hash(h), &|h| code_mark().hash(h), &|h| format!("{:?}", renderer.tune).hash(h), &|h| (renderer.flat, renderer.sharp_tint).hash(h)]);
    let accent = renderer.palette().tint;
    let (mut wants, mut to, mut built) = (Vec::new(), Vec::new(), Built::default());
    for page in pages {
        let by_icon = page.out.file_name().is_some_and(|n| n.to_string_lossy().ends_with(ICON_TINT_SUFFIX));
        let tint = by_icon.then(|| renderer.icon_colour(doc));
        // (the accent is in the pictures of the tinted looks only, and of a look drawn from one of them)
        let accent = (page.look.is_tinted() || doc.source(page.look).0.is_tinted()).then_some(tint.unwrap_or(accent));
        for &n in renderer.sizes.unwrap_or(&THEME_SIZES) {
            let path = page.out.join(format!("{n}x{n}/{}/{}.png", doc.context.dir(), doc.name));
            let mark = hash_of(&[&|h| own.hash(h), &|h| (page.look.label(), page.bare, n, accent.map(|c| c.map(f32::to_bits))).hash(h)]);
            // (an icon that was another name for one of the others is a link: its mark is that one's)
            if !renderer.redraw && !path.is_symlink() && marked(&path) == Some(mark) {
                built.kept += 1;
                continue;
            }
            wants.push(Want { look: page.look, bare: page.bare, n, tint });
            to.push((path, mark));
        }
    }
    for (img, (path, mark)) in renderer.render_many(doc, &wants).into_iter().zip(to) {
        let mut png = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png).map_err(|e| e.to_string())?;
        put_mark(&mut png, mark);
        put_file(&path, &png)?;
        built.drawn += 1;
    }
    Ok(built)
}

/// What the pictures of a theme are drawn by: a hash of the renderer's own source, so that a renderer that was changed
/// draws them all again.
fn code_mark() -> u64 {
    static MARK: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MARK.get_or_init(|| {
        let code = (sommerso_engine::SOURCES, include_str!("iconrender.rs"));
        hash_of(&[&|h| code.hash(h)])
    })
}

/// The name of the PNG text field that keeps the mark of what a picture was drawn from.
const MARK_KEY: &[u8] = b"memrium-mark\0";
/// The field as it lies in the file (length, type, name, 16 hex digits, checksum), and the end of a PNG after it.
const MARK_LEN: usize = 12 + MARK_KEY.len() + 16;
const PNG_END: [u8; 12] = [0, 0, 0, 0, b'I', b'E', b'N', b'D', 0xAE, 0x42, 0x60, 0x82];

fn mark_field(mark: u64) -> Vec<u8> {
    let mut f = Vec::with_capacity(MARK_LEN);
    f.extend_from_slice(&((MARK_KEY.len() + 16) as u32).to_be_bytes());
    f.extend_from_slice(b"tEXt");
    f.extend_from_slice(MARK_KEY);
    f.extend_from_slice(format!("{mark:016x}").as_bytes());
    let mut crc = flate2::Crc::new();
    crc.update(&f[4..]);
    f.extend_from_slice(&crc.sum().to_be_bytes());
    f
}

/// Put `mark` into a finished PNG as its last field: a file cut short while it was written has none.
fn put_mark(png: &mut Vec<u8>, mark: u64) {
    if png.ends_with(&PNG_END) {
        png.truncate(png.len() - PNG_END.len());
        png.extend_from_slice(&mark_field(mark));
        png.extend_from_slice(&PNG_END);
    }
}

/// The mark of the PNG at `path`, if it is whole and has one.
fn marked(path: &std::path::Path) -> Option<u64> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).ok()?;
    f.seek(SeekFrom::End(-((MARK_LEN + PNG_END.len()) as i64))).ok()?;
    let mut end = [0u8; MARK_LEN + PNG_END.len()];
    f.read_exact(&mut end).ok()?;
    let digits = end.get(8 + MARK_KEY.len()..8 + MARK_KEY.len() + 16)?;
    let mark = u64::from_str_radix(std::str::from_utf8(digits).ok()?, 16).ok()?;
    (end[..MARK_LEN] == mark_field(mark)[..] && end[MARK_LEN..] == PNG_END).then_some(mark)
}

/// The documents to draw, and the icons that are only another name for one of those (a document that is the same as an
/// earlier one but for its name: `(name, name of the one it is a copy of)`). Each picture is drawn once, and the other
/// names are links to it in the theme, as Papirus has them.
fn split_aliases(docs: &[IconDoc]) -> (Vec<IconDoc>, Vec<Alias>) {
    let mut seen: HashMap<Vec<u8>, String> = HashMap::new();
    let (mut unique, mut aliases) = (Vec::new(), Vec::new());
    for d in docs {
        let mut same = d.clone();
        same.name.clear();
        let key = crate::icondoc::encode(&same);
        match seen.get(&key) {
            // (the context is a part of the document, so a copy is in the same folder of the theme)
            Some(first) => aliases.push((d.name.clone(), first.clone(), d.context)),
            None => {
                seen.insert(key, d.name.clone());
                unique.push(d.clone());
            }
        }
    }
    (unique, aliases)
}

/// Make each alias a link, in the theme folder `dir`, to the picture it is another name for (the same folder, so the link is
/// the bare file name and the theme can be moved). One that is right already is left alone. Returns how many were made.
fn link_aliases(aliases: &[Alias], dir: &std::path::Path) -> usize {
    let mut made = 0;
    for &size in &THEME_SIZES {
        for (alias, of, context) in aliases {
            let link = dir.join(format!("{size}x{size}/{}/{alias}.png", context.dir()));
            let to = format!("{of}.png");
            if std::fs::read_link(&link).is_ok_and(|have| have.as_os_str() == to.as_str()) {
                continue;
            }
            let part = part_of(&link);
            match std::os::unix::fs::symlink(&to, &part).map_err(|e| e.to_string()).and_then(|()| swap_in(&part, &link)) {
                Ok(()) => made += 1,
                Err(e) => eprintln!("[icons] linking {alias}: {e}"),
            }
        }
    }
    made
}

/// An icon that is another name for a picture of the theme: (its name, the name of that picture, the folder of both).
type Alias = (String, String, IconContext);

/// The theme whose icons the documents replace, and whose links they follow.
const SOURCE: &str = "Papirus";

/// The links of the theme `source` for the icons of `context`, read once.
pub fn pack_links(source: &str, context: IconContext) -> std::sync::Arc<crate::apps::PackLinks> {
    type Cache = std::sync::Mutex<HashMap<(String, &'static str), std::sync::Arc<crate::apps::PackLinks>>>;
    static CACHE: std::sync::OnceLock<Cache> = std::sync::OnceLock::new();
    let mut cache = CACHE.get_or_init(Default::default).lock().unwrap();
    cache.entry((source.to_string(), context.dir())).or_insert_with(|| std::sync::Arc::new(crate::apps::PackLinks::load(source, context.dir()))).clone()
}

/// One icon for all the names the source theme has for it: besides the copies in `aliases`, every name that is linked
/// with a document's name and has no document of its own becomes a link to that document's picture. When several
/// documents are names of one family, the one named as the drawing itself takes the others.
fn family_aliases(docs: &[IconDoc], aliases: &[Alias], links: &dyn Fn(IconContext) -> std::sync::Arc<crate::apps::PackLinks>) -> Vec<Alias> {
    let mut taken: std::collections::HashSet<(&str, String)> = docs.iter().map(|d| (d.context.dir(), d.name.clone())).collect();
    let mut by_rank: Vec<&IconDoc> = docs.iter().collect();
    by_rank.sort_by_cached_key(|d| (links(d.context).canonical(&d.name) != d.name, d.name.clone()));
    let mut all = aliases.to_vec();
    for d in by_rank {
        let of = aliases.iter().find(|a| a.0 == d.name && a.2 == d.context).map_or(&d.name, |a| &a.1);
        for name in links(d.context).family(&d.name) {
            if taken.insert((d.context.dir(), name.to_string())) {
                all.push((name.to_string(), of.clone(), d.context));
            }
        }
    }
    all
}

/// Make the folders of every size and context in the theme folder `out`.
fn make_dirs(out: &std::path::Path) -> Result<(), String> {
    for &size in &THEME_SIZES {
        for c in IconContext::THEMED {
            std::fs::create_dir_all(out.join(format!("{size}x{size}/{}", c.dir()))).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

fn prepare(out: &std::path::Path, source: &str) -> Result<(), String> {
    make_dirs(out)?;
    if !out.join("index.theme").exists() {
        write_index(out, source)?;
    }
    Ok(())
}

/// Do `work` for every document on all the cores but one, each thread with a renderer of its own (on the processor only
/// when `cpu`, in the sizes `sizes` only when some are given), and add up what it returns. A document the renderer trips over
/// is noted and the others go on; an error of `work` (the disk) ends it all. `cancel` and `progress` are called
/// on this thread only, while the others draw.
fn for_each_doc(docs: &[IconDoc], tune: GlassTune, cpu: bool, sizes: Option<&'static [u32]>, redraw: bool, cancel: &dyn Fn() -> bool, progress: &dyn Fn(usize, usize), work: impl Fn(&mut Renderer, &IconDoc) -> Result<Built, String> + Sync) -> Result<Built, String> {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).saturating_sub(1).clamp(1, docs.len().max(1));
    let (next, done, alive) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(threads));
    let built = std::sync::Mutex::new(Built::default());
    // (the 3D objects first: they take the longest by far, and one begun last would be waited for alone)
    let mut order: Vec<&IconDoc> = docs.iter().collect();
    order.sort_by_key(|d| !d.layers().iter().any(|l| matches!(&l.kind, Kind::Layer(l) if crate::solid::Solid::is(&l.svg))));
    let stop = AtomicBool::new(false);
    let failed = std::sync::Mutex::new(None::<String>);
    let mut cancelled = false;
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let fresh = || {
                    let mut r = Renderer { sizes, redraw, ..Renderer::new() };
                    (r.tune, r.cpu, r.share_card) = (tune, cpu, true);
                    r
                };
                let mut renderer = fresh();
                while !stop.load(Relaxed) {
                    let i = next.fetch_add(1, Relaxed);
                    let Some(&doc) = order.get(i) else { break };
                    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(&mut renderer, doc))) {
                        Ok(Ok(b)) => {
                            renderer.forget_layers();
                            built.lock().unwrap().add(b);
                        }
                        Ok(Err(e)) => {
                            failed.lock().unwrap().get_or_insert(e);
                            stop.store(true, Relaxed);
                        }
                        Err(why) => {
                            let why = why.downcast_ref::<String>().cloned().or_else(|| why.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "the renderer failed".into());
                            eprintln!("[icons] {} could not be drawn: {why}", doc.name);
                            built.lock().unwrap().failed.push((doc.name.clone(), why));
                            // (whatever it was in the middle of is thrown away with it)
                            renderer = fresh();
                        }
                    }
                    done.fetch_add(1, Relaxed);
                }
                alive.fetch_sub(1, Relaxed);
            });
        }
        let mut shown = 0;
        loop {
            let d = done.load(Relaxed);
            if d != shown {
                shown = d;
                progress(d, docs.len());
            }
            if alive.load(Relaxed) == 0 {
                break;
            }
            if !cancelled && cancel() {
                cancelled = true;
                stop.store(true, Relaxed);
            }
            std::thread::sleep(std::time::Duration::from_millis(15));
        }
    });
    if cancelled {
        return Err("cancelled".into());
    }
    match failed.into_inner().unwrap() {
        Some(e) => Err(e),
        None => {
            let mut built = built.into_inner().unwrap();
            built.failed.sort();
            Ok(built)
        }
    }
}

/// Write the pictures of one icon into the themes of all the looks (a quick version of `build_theme`, for the live preview
/// while editing), and tell the shell.
/// Make the calling thread (and the threads it starts from now on, which take its priority) the last to get the processor:
/// work done in the background that must not slow down what is being done by hand.
pub fn lower_priority() {
    // (on Linux the "niceness" is the thread's own, and a new thread is given its maker's)
    unsafe {
        let tid = libc::syscall(libc::SYS_gettid) as libc::id_t;
        libc::setpriority(libc::PRIO_PROCESS, tid, 19);
    }
}

pub fn build_one(doc: &IconDoc, tune: GlassTune, source: &str, notify: bool) -> Result<(), String> {
    // the other names of this icon that have no document of their own (none when the drawing they are links to has one:
    // they are that document's)
    let links = pack_links(source, doc.context);
    let canon = links.canonical(&doc.name);
    let owned = |name: &str| crate::icondoc::doc_path(name).exists();
    let family: Vec<Alias> = if canon != doc.name && owned(canon) { Vec::new() } else { links.family(&doc.name).into_iter().filter(|n| *n != doc.name && !owned(n)).map(|n| (n.to_string(), doc.name.clone(), doc.context)).collect() };
    let family = &family;
    let _lock = lock_themes(&theme_dir(), &|| false)?;
    // each look on a thread of its own
    let results: Vec<Result<Built, String>> = std::thread::scope(|s| {
        let jobs: Vec<_> = THEME_LOOKS
            .iter()
            .map(|&(look, suffix)| {
                s.spawn(move || {
                    let mut renderer = Renderer::new();
                    renderer.tune = tune;
                    renderer.share_card = true;
                    let out = look_dir(&theme_dir(), suffix);
                    prepare(&out, source)?;
                    if is_live_look(look) {
                        prepare(&live_dir(&out), &out.file_name().map_or(String::new(), |n| n.to_string_lossy().to_string()))?;
                    }
                    let mut built = write_pages(&mut renderer, doc, &pages_of(look, &out))?;
                    built.links += link_aliases(family, &out);
                    if is_live_look(look) {
                        built.links += link_aliases(family, &live_dir(&out));
                    }
                    Ok(built)
                })
            })
            .collect();
        jobs.into_iter().map(|j| j.join().unwrap_or_else(|_| Err("drawing a look failed".into()))).collect()
    });
    for r in results {
        r?;
    }
    // (asked for after the last of several icons: any of them may be the one that changed)
    if notify {
        announce();
    }
    Ok(())
}

/// Write the icon themes: for each look a theme with a PNG of every size for each document, named after the icon it
/// replaces. `out` is the theme of the default look; the others are next to it. The themes inherit `source`, so every icon
/// without a document comes from there. What is there already and drawn from the very same stays, so a build that was cancelled
/// goes on where it stopped; `redraw` draws everything anew (after the system's fonts changed, which nothing here can see).
pub fn build_theme(docs: &[IconDoc], source: &str, out: &std::path::Path, redraw: bool, cancel: &dyn Fn() -> bool, progress: &dyn Fn(usize, usize)) -> Result<Built, String> {
    let _lock = lock_themes(out, cancel)?;
    for (_, suffix) in THEME_LOOKS {
        prepare(&look_dir(out, suffix), source)?;
    }
    for (look, suffix) in THEME_LOOKS {
        if is_live_look(look) {
            let base = look_dir(out, suffix);
            prepare(&live_dir(&base), &base.file_name().map_or(String::new(), |n| n.to_string_lossy().to_string()))?;
        }
    }
    let (unique, copies) = split_aliases(docs);
    let aliases = family_aliases(docs, &copies, &|c| pack_links(source, c));
    let pages: Vec<Page> = THEME_LOOKS.iter().flat_map(|&(look, suffix)| pages_of(look, &look_dir(out, suffix))).collect();
    let mut built = for_each_doc(&unique, load_tune(), false, None, redraw, cancel, progress, |renderer, doc| {
        write_pages(renderer, doc, &pages)
    })?;
    for (look, suffix) in THEME_LOOKS {
        built.links += link_aliases(&aliases, &look_dir(out, suffix));
        if is_live_look(look) {
            built.links += link_aliases(&aliases, &live_dir(&look_dir(out, suffix)));
        }
        write_index(&look_dir(out, suffix), source)?;
        if is_live_look(look) {
            let base = look_dir(out, suffix);
            write_index(&live_dir(&base), &base.file_name().map_or(String::new(), |n| n.to_string_lossy().to_string()))?;
        }
    }
    built.removed = prune(out, docs, &aliases);
    stamp_tint(out, tint());
    if built.changed() {
        announce();
    }
    Ok(built)
}

/// The file in the theme of a tinted look that keeps the accent its pictures were drawn in.
fn tint_stamp(look_out: &std::path::Path) -> std::path::PathBuf {
    look_out.join(".tint")
}

fn tint_text(c: [f32; 3]) -> String {
    format!("{:.4} {:.4} {:.4}", c[0], c[1], c[2])
}

fn stamp_tint(out: &std::path::Path, c: [f32; 3]) {
    for (look, suffix) in THEME_LOOKS {
        if follows_accent(look, suffix) {
            let _ = std::fs::write(tint_stamp(&look_dir(out, suffix)), tint_text(c));
        }
    }
}

/// The shell's accent is now `accent`: when the tinted looks of the theme were drawn in another one, draw them again in the
/// background and tell the shell. The colour is baked into their pictures, so without this they keep the accent of the
/// last build. A new accent while drawing (the picker sends one on every step of a drag) starts the work over.
pub fn follow_accent(accent: [f32; 3]) {
    use std::sync::mpsc::{channel, Sender};
    static WORKER: std::sync::OnceLock<std::sync::Mutex<Sender<[f32; 3]>>> = std::sync::OnceLock::new();
    let out = theme_dir();
    let built = THEME_LOOKS.iter().filter(|(look, s)| follows_accent(*look, s)).all(|(_, suffix)| look_dir(&out, suffix).join("index.theme").is_file());
    let current = THEME_LOOKS.iter().filter(|(look, s)| follows_accent(*look, s)).all(|(_, suffix)| std::fs::read_to_string(tint_stamp(&look_dir(&out, suffix))).is_ok_and(|t| t == tint_text(accent)));
    if !built || current {
        return;
    }
    let worker = WORKER.get_or_init(|| {
        let (tx, rx) = channel::<[f32; 3]>();
        std::thread::spawn(move || {
            let Ok(mut want) = rx.recv() else { return };
            loop {
                // wait until the accent has stayed still for a moment
                while let Ok(c) = rx.recv_timeout(std::time::Duration::from_millis(800)) {
                    want = c;
                }
                let newer = std::cell::Cell::new(None);
                let cancel = || {
                    while let Ok(c) = rx.try_recv() {
                        newer.set(Some(c));
                    }
                    newer.get().is_some()
                };
                let done = retint(want, &cancel);
                if let Some(c) = newer.get() {
                    want = c;
                    continue;
                }
                if let Err(e) = done {
                    eprintln!("[icons] redrawing the tinted looks: {e}");
                }
                match rx.recv() {
                    Ok(c) => want = c,
                    Err(_) => return,
                }
            }
        });
        std::sync::Mutex::new(tx)
    });
    let _ = worker.lock().unwrap().send(accent);
}

/// Draw the clear looks in `style` from now on: the tuning keeps it, and the clear themes (and their live versions) are
/// drawn again in the background (the processor's work, a few seconds); the shell is told when they are there. A newer
/// choice while drawing starts the work over.
pub fn set_clear(style: ClearStyle) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static GEN: AtomicU64 = AtomicU64::new(0);
    let mut t = load_tune();
    t.clear = style;
    t.colour_clear = style == ClearStyle::Colour;
    save_tune(&t);
    set_clear_style(style);
    let out = theme_dir();
    if !THEME_LOOKS.iter().filter(|(look, _)| is_live_look(*look)).all(|(_, suffix)| look_dir(&out, suffix).join("index.theme").is_file()) {
        return;
    }
    let gen = GEN.fetch_add(1, Ordering::SeqCst) + 1;
    std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(400));
        let cancel = || GEN.load(Ordering::SeqCst) != gen;
        if cancel() {
            return;
        }
        let all = saved_docs();
        let (docs, copies) = split_aliases(&all);
        let aliases = family_aliases(&all, &copies, &|c| pack_links(SOURCE, c));
        let pages: Vec<Page> = THEME_LOOKS.iter().filter(|(look, _)| is_live_look(*look)).flat_map(|&(look, suffix)| pages_of(look, &look_dir(&out, suffix))).collect();
        let _lock = match lock_themes(&out, &cancel) {
            Ok(lock) => lock,
            Err(_) if cancel() => return,
            Err(e) => return eprintln!("[icons] redrawing the clear looks: {e}"),
        };
        for page in pages.iter().filter(|p| p.bare) {
            if let Err(e) = prepare(&page.out, &page.out.file_name().map_or(String::new(), |n| n.to_string_lossy().trim_end_matches(LIVE_SUFFIX).to_string())) {
                return eprintln!("[icons] redrawing the clear looks: {e}");
            }
        }
        for sizes in theme_size_steps() {
            let done = for_each_doc(&docs, load_tune(), true, Some(sizes), false, &cancel, &|_, _| {}, |renderer, doc| {
                write_pages(renderer, doc, &pages)
            });
            match done {
                Ok(_) if !cancel() => {
                    for (look, suffix) in THEME_LOOKS.iter().filter(|(look, _)| is_live_look(*look)) {
                        let _ = look;
                        link_aliases(&aliases, &look_dir(&out, suffix));
                        link_aliases(&aliases, &live_dir(&look_dir(&out, suffix)));
                    }
                    announce()
                }
                Ok(_) => return,
                Err(e) => return eprintln!("[icons] redrawing the clear looks: {e}"),
            }
        }
    });
}

/// Draw the tinted looks of every saved document again in `accent`, into the themes the editor wrote.
fn retint(accent: [f32; 3], cancel: &dyn Fn() -> bool) -> Result<(), String> {
    set_tint(accent);
    let out = theme_dir();
    let _lock = lock_themes(&out, cancel)?;
    let all = saved_docs();
    let (docs, copies) = split_aliases(&all);
    let aliases = family_aliases(&all, &copies, &|c| pack_links(SOURCE, c));
    for (look, suffix) in THEME_LOOKS {
        if follows_accent(look, suffix) {
            make_dirs(&look_dir(&out, suffix))?;
        }
    }
    // (the shell runs this: a core is left for it, and the processor draws, so that the shell never holds the dedicated card
    // open and keeps it awake)
    let pages: Vec<Page> = THEME_LOOKS.iter().filter(|(look, suffix)| follows_accent(*look, suffix)).map(|&(look, suffix)| Page { look, bare: false, out: look_dir(&out, suffix) }).collect();
    let steps = theme_size_steps();
    for (k, sizes) in steps.into_iter().enumerate() {
        for_each_doc(&docs, load_tune(), true, Some(sizes), false, cancel, &|_, _| {}, |renderer, doc| {
            write_pages(renderer, doc, &pages)
        })?;
        for (look, suffix) in THEME_LOOKS {
            if follows_accent(look, suffix) {
                link_aliases(&aliases, &look_dir(&out, suffix));
            }
        }
        // (the last step tells the shell below, once the stamp is written)
        if k + 1 < steps.len() {
            announce();
        }
    }
    prune(&out, &all, &aliases);
    stamp_tint(&out, accent);
    announce();
    Ok(())
}

/// Remove from the themes of every look (and their live versions) the pictures of icons that no longer have a document:
/// left behind, they would stay in the colours and the accent they were drawn in, instead of the pack's own icon.
fn prune(out: &std::path::Path, docs: &[IconDoc], aliases: &[Alias]) -> usize {
    let mut removed = 0;
    let mut names: std::collections::HashSet<(&str, &str)> = docs.iter().map(|d| (d.context.dir(), d.name.as_str())).collect();
    names.extend(aliases.iter().map(|a| (a.2.dir(), a.0.as_str())));
    for (look, suffix) in THEME_LOOKS {
        let dir = look_dir(out, suffix);
        let mut dirs = vec![dir.clone()];
        if is_live_look(look) {
            dirs.push(live_dir(&dir));
        }
        for d in dirs {
            for (&size, c) in THEME_SIZES.iter().flat_map(|s| IconContext::THEMED.iter().map(move |c| (s, c))) {
                let Ok(rd) = std::fs::read_dir(d.join(format!("{size}x{size}/{}", c.dir()))) else { continue };
                for e in rd.flatten() {
                    let p = e.path();
                    let gone = p.extension().is_some_and(|x| x == "png") && p.file_stem().is_some_and(|n| !names.contains(&(c.dir(), n.to_string_lossy().as_ref())));
                    // (and what a build that was killed left half written: the lock is held, so nobody is writing it now)
                    let left = p.file_name().is_some_and(|n| n.to_string_lossy().ends_with(PART));
                    if (gone || left) && std::fs::remove_file(&p).is_ok() {
                        removed += gone as usize;
                    }
                }
            }
        }
    }
    removed
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::RgbaImage;

    fn bare() -> Renderer {
        let mut r = Renderer::new();
        r.tune.plate = Shape::None;
        r.tune.dress = false;
        r
    }

    fn px(img: &RgbaImage, x: u32, y: u32) -> [u8; 4] {
        img.get_pixel(x, y).0
    }

    const ICON: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 64 64">
 <rect id="back" x="8" y="8" width="48" height="48" fill="#ff0000"/>
 <g id="pair"><circle cx="32" cy="32" r="14" fill="#0000ff"/><circle cx="46" cy="18" r="6" fill="#00ff00"/></g>
</svg>"##;

    #[test]
    fn copies_of_a_document_are_drawn_once_and_the_other_names_are_links() {
        let one = import_svg("one", ICON).unwrap();
        let other = IconDoc { name: "other".into(), ..one.clone() };
        let mut different = one.clone();
        different.name = "different".into();
        different.bases[1] = Base::Look(Appearance::Default);
        let docs = vec![one.clone(), other, different];
        let (unique, aliases) = split_aliases(&docs);
        assert_eq!(unique.iter().map(|d| d.name.as_str()).collect::<Vec<_>>(), ["one", "different"]);
        assert_eq!(aliases, [("other".to_string(), "one".to_string(), IconContext::App)]);
        // the links: a bare file name beside the picture; and drawing a name that was a link does not write through it
        let dir = std::env::temp_dir().join(format!("memrium-alias-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for &s in &THEME_SIZES {
            std::fs::create_dir_all(dir.join(format!("{s}x{s}/apps"))).unwrap();
            std::fs::write(dir.join(format!("{s}x{s}/apps/one.png")), b"one").unwrap();
            std::fs::write(dir.join(format!("{s}x{s}/apps/other.png")), b"an old copy").unwrap();
        }
        link_aliases(&aliases, &dir);
        let link = dir.join("64x64/apps/other.png");
        assert_eq!(std::fs::read_link(&link).unwrap(), std::path::PathBuf::from("one.png"));
        assert_eq!(std::fs::read(&link).unwrap(), b"one");
        // (one that is right already is not touched)
        assert_eq!(link_aliases(&aliases, &dir), 0);
        let mut r = bare();
        let page = [Page { look: Appearance::Default, bare: false, out: dir.clone() }];
        write_pages(&mut r, &docs[1], &page).unwrap();
        assert_eq!(std::fs::read(dir.join("64x64/apps/one.png")).unwrap(), b"one", "the picture it was a link to is untouched");
        assert!(!link.symlink_metadata().unwrap().file_type().is_symlink(), "and it is a picture of its own now");
        // one of another icon the renderer trips over does not stop the rest
        let pages = || [Page { look: Appearance::Default, bare: false, out: dir.clone() }];
        let built = for_each_doc(&docs, r.tune, true, None, true, &|| false, &|_, _| {}, |r, d| {
            assert!(d.name != "different", "tripped");
            write_pages(r, d, &pages())
        })
        .unwrap();
        assert_eq!((built.drawn, built.failed), (2 * THEME_SIZES.len(), vec![("different".to_string(), "tripped".to_string())]));
        // nothing half written is left, and a second builder waits for the first
        assert!(std::fs::read_dir(dir.join("64x64/apps")).unwrap().flatten().all(|e| !e.file_name().to_string_lossy().ends_with(PART)));
        let held = lock_themes(&dir, &|| false).unwrap();
        assert!(lock_themes(&dir, &|| true).is_err());
        drop(held);
        assert!(lock_themes(&dir, &|| true).is_ok());
        // drawn from the same again it is left alone; from something else, or cut short, it is drawn anew
        let whole = std::fs::read(&link).unwrap();
        assert!(marked(&link).is_some() && image::load_from_memory(&whole).is_ok());
        let when = || std::fs::metadata(&link).unwrap().modified().unwrap();
        let first = when();
        write_pages(&mut r, &docs[1], &page).unwrap();
        assert_eq!(when(), first);
        std::fs::write(&link, &whole[..whole.len() - 3]).unwrap();
        write_pages(&mut r, &docs[1], &page).unwrap();
        assert_eq!(std::fs::read(&link).unwrap(), whole);
        r.tune.shadow += 0.5;
        write_pages(&mut r, &docs[1], &page).unwrap();
        assert_ne!(marked(&link), Some(u64::from_str_radix(std::str::from_utf8(&whole[whole.len() - 32..whole.len() - 16]).unwrap(), 16).unwrap()));

        // the other names the source theme has for a document become links to it, those with a document of their own not
        let theme = dir.join("pack");
        std::fs::create_dir_all(theme.join("64x64/apps")).unwrap();
        std::fs::write(theme.join("64x64/apps/one.svg"), "<svg/>").unwrap();
        for (link, to) in [("org.one", "one.svg"), ("one-beta", "org.one.svg"), ("two", "one.svg")] {
            std::os::unix::fs::symlink(to, theme.join(format!("64x64/apps/{link}.svg"))).unwrap();
        }
        let links = std::sync::Arc::new(crate::apps::PackLinks::in_theme(&theme, "apps"));
        assert_eq!(links.family("org.one"), ["one", "one-beta", "org.one", "two"]);
        let docs = [IconDoc::new("org.one"), IconDoc::new("two")];
        let family = family_aliases(&docs, &[], &|_| links.clone());
        let names: Vec<(&str, &str)> = family.iter().map(|a| (a.0.as_str(), a.1.as_str())).collect();
        assert_eq!(names, [("one", "org.one"), ("one-beta", "org.one")]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_live_version_of_a_clear_icon_has_no_plate_and_the_shell_knows_its_shape() {
        let doc = import_svg("t", ICON).unwrap();
        let mut r = Renderer::new();
        let plated = r.render(&doc, Appearance::ClearLight, 64);
        r.bare = true;
        let live = r.render(&doc, Appearance::ClearLight, 64);
        // (4, 32): on the plate, left of the layers
        assert!(px(&plated, 4, 32)[3] > 30, "the (see-through) plate is painted in: {:?}", px(&plated, 4, 32));
        assert!(px(&live, 4, 32)[3] < 10, "no plate in the live version (only a breath of the layers' shadow): {:?}", px(&live, 4, 32));
        assert!(px(&live, 32, 32)[3] > 100, "the layers are kept: {:?}", px(&live, 32, 32));
        let (side, radius) = live_plate(&GlassTune::default(), 100.0).unwrap();
        assert!((side - 100.0 * plate_fit()).abs() < 1e-3);
        assert!(radius < 0.0 && -radius > 10.0 && -radius < side / 2.0, "a squircle's continuous corner: {radius}");
        assert!(live_plate(&GlassTune { plate: Shape::None, ..GlassTune::default() }, 100.0).is_none());
    }
}
