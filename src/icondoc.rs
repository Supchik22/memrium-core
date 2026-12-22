//! The engine's documents (`sommerso_engine::icondoc`), and the library of them the desktop's icons are drawn from.

pub use sommerso_engine::icondoc::*;

use std::path::{Path, PathBuf};

/// The files of the library; of an icon that is there in both formats, the new one.
fn library_files() -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(docs_dir()) else { return Vec::new() };
    let is_new = |p: &Path| p.extension().is_some_and(|e| e == crate::sommerso::EXTENSION);
    rd.flatten().map(|e| e.path()).filter(|p| is_document(p) && (is_new(p) || !newer(p).exists())).collect()
}

/// The `.sommerso` file beside a `.memicon` one.
fn newer(old: &Path) -> PathBuf {
    old.with_extension(crate::sommerso::EXTENSION)
}

/// Where the documents are kept: `~/.local/share/memrium/icons`.
pub fn docs_dir() -> PathBuf {
    let base = std::env::var("XDG_DATA_HOME").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".local/share"));
    base.join("memrium/icons")
}

/// The file of the document of icon `name`.
pub fn doc_path(name: &str) -> PathBuf {
    let safe: String = name.chars().map(|c| if c.is_alphanumeric() || matches!(c, '-' | '_' | '.') { c } else { '_' }).collect();
    let old = docs_dir().join(format!("{safe}.memicon"));
    // (the library is still in the old format; what was moved to the new one stays in it)
    Some(newer(&old)).filter(|n| n.exists()).unwrap_or(old)
}

/// Saves the document of a picture that a tool drew (the `examples/*_icon.rs` programs), but never over a file that is not
/// what the tool wrote last time: one edited in the editor since, or made by hand, is left alone and the new drawing goes
/// to `icons-proposed/<name>.memicon` (beside the documents' folder, where the editor does not look). Every file the tool writes is remembered by its hash in
/// `icons-generated.txt` (beside the documents' folder). Setting `MEMRIUM_FORCE_SAVE=1` overwrites anyway, after the old file
/// is copied to `icons-backup/`. Returns whether the document was written in place.
pub fn save_generated(doc: &IconDoc) -> Result<bool, String> {
    fn fnv(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf29ce484222325u64, |h, b| (h ^ *b as u64).wrapping_mul(0x100000001b3))
    }
    let path = doc_path(&doc.name);
    let dir = docs_dir();
    let base = dir.parent().map(Path::to_path_buf).unwrap_or_else(|| dir.clone());
    let manifest = base.join("icons-generated.txt");
    let file = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let mut lines: Vec<String> = std::fs::read_to_string(&manifest).unwrap_or_default().lines().map(str::to_string).collect();
    let known = lines.iter().find_map(|l| l.strip_prefix(&format!("{file} "))).and_then(|h| u64::from_str_radix(h.trim(), 16).ok());
    let on_disk = std::fs::read(&path).ok();
    let force = std::env::var("MEMRIUM_FORCE_SAVE").is_ok_and(|v| v == "1");
    let mine = on_disk.as_ref().is_none_or(|b| known == Some(fnv(b)));
    if !mine && !force {
        save(&base.join("icons-proposed").join(&file), doc)?;
        return Ok(false);
    }
    if let (Some(old), true) = (&on_disk, force && !mine) {
        let bk = base.join("icons-backup");
        std::fs::create_dir_all(&bk).map_err(|e| e.to_string())?;
        std::fs::write(bk.join(format!("{file}.{}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0))), old).map_err(|e| e.to_string())?;
    }
    save(&path, doc)?;
    let written = std::fs::read(&path).map_err(|e| e.to_string())?;
    lines.retain(|l| !l.starts_with(&format!("{file} ")));
    lines.push(format!("{file} {:x}", fnv(&written)));
    std::fs::write(&manifest, lines.join("\n") + "\n").map_err(|e| e.to_string())?;
    Ok(true)
}

/// The names of the icons that have a document.
pub fn saved_names() -> Vec<String> {
    library_files().iter().filter_map(|p| load(p).ok().map(|d| d.name)).collect()
}

/// Every saved document.
pub fn saved_docs() -> Vec<IconDoc> {
    let mut docs: Vec<IconDoc> = library_files().iter().filter_map(|p| load(p).ok()).collect();
    docs.sort_by(|a, b| a.name.cmp(&b.name));
    docs
}
