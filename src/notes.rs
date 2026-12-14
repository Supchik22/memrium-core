//! Looking through the notes (the Markdown files Notes keeps) without the app: for the shell's search.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::SystemTime;

/// Where the notes are: `$MEMRIUM_NOTES_DIR`, else `~/Notes`.
pub fn root() -> PathBuf {
    if let Some(d) = std::env::var_os("MEMRIUM_NOTES_DIR") {
        return PathBuf::from(d);
    }
    std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("/tmp")).join("Notes")
}

#[derive(Clone, Debug, PartialEq)]
pub struct Found {
    pub path: PathBuf,
    pub title: String,
    /// the words round the first match in the text
    pub snippet: String,
}

struct Kept {
    modified: SystemTime,
    /// the lines as they read, marks and links to attachments left out
    lines: Vec<String>,
}

static CACHE: Mutex<Option<HashMap<PathBuf, Kept>>> = Mutex::new(None);

/// A line without its Markdown marks; a picture, an attached file or a recording has no words.
fn readable(line: &str) -> String {
    let mut line = line.to_string();
    while let Some(a) = line.find("[Voice ") {
        let Some(b) = line[a..].find(".wav)") else { break };
        line.replace_range(a..a + b + 5, "");
    }
    let mut t = line.trim();
    if t.starts_with("![") || (t.starts_with('[') && t.contains("](") && t.ends_with(')')) {
        return String::new();
    }
    t = t.trim_start_matches('#').trim_start_matches('>').trim_start();
    for p in ["- [ ] ", "- [x] ", "- [X] ", "- ", "* ", "+ "] {
        if let Some(rest) = t.strip_prefix(p) {
            t = rest;
            break;
        }
    }
    t.replace("**", "").replace("~~", "").replace("==", "").replace('`', "").trim().to_string()
}

/// The note files: in the folder and one level of folders under it (not the hidden ones, so no deleted notes).
fn files(root: &Path) -> Vec<(PathBuf, SystemTime)> {
    let mut out = Vec::new();
    let mut dirs = vec![root.to_path_buf()];
    let hidden = |p: &Path| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with('.'));
    if let Ok(rd) = std::fs::read_dir(root) {
        dirs.extend(rd.flatten().map(|e| e.path()).filter(|p| p.is_dir() && !hidden(p)));
    }
    for d in dirs {
        let Ok(rd) = std::fs::read_dir(d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            if !hidden(&p) && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("md") || x.eq_ignore_ascii_case("markdown")) {
                if let Ok(m) = e.metadata().and_then(|m| m.modified()) {
                    out.push((p, m));
                }
            }
        }
    }
    out
}

/// The notes under `root` that have every word of `query`, those with it in the title first, then the newest.
pub fn search_in(root: &Path, query: &str, limit: usize) -> Vec<Found> {
    let words: Vec<String> = query.to_lowercase().split_whitespace().map(String::from).collect();
    if words.is_empty() {
        return Vec::new();
    }
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let cache = cache.get_or_insert_with(HashMap::new);
    let mut found: Vec<(bool, SystemTime, Found)> = Vec::new();
    for (path, modified) in files(root) {
        if cache.get(&path).map_or(true, |k| k.modified != modified) {
            // (a very large file is not a note anybody wrote)
            if std::fs::metadata(&path).map_or(true, |m| m.len() > 1 << 20) {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&path) else { continue };
            let lines = text.lines().map(readable).filter(|l| !l.is_empty()).collect();
            cache.insert(path.clone(), Kept { modified, lines });
        }
        let lines = &cache[&path].lines;
        let Some(title) = lines.first() else { continue };
        let all = lines.join("\n").to_lowercase();
        if !words.iter().all(|w| all.contains(w.as_str())) {
            continue;
        }
        let in_title = words.iter().all(|w| title.to_lowercase().contains(w.as_str()));
        let line = lines.iter().skip(1).find(|l| l.to_lowercase().contains(words[0].as_str())).or_else(|| lines.get(1)).cloned().unwrap_or_default();
        // start a little before the match, so that it is seen
        let at = line.to_lowercase().find(words[0].as_str()).map_or(0, |b| line.to_lowercase()[..b].chars().count());
        let skip = at.saturating_sub(24);
        let mut snippet: String = line.chars().skip(skip).take(80).collect();
        if skip > 0 {
            snippet.insert(0, '…');
        }
        found.push((in_title, modified, Found { path, title: title.clone(), snippet }));
    }
    found.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
    found.into_iter().take(limit).map(|f| f.2).collect()
}

/// Where what is saved from the web goes.
const CLIPPINGS: &str = "Clippings";

#[derive(Debug, PartialEq)]
pub enum Clipped {
    New(PathBuf),
    /// the page had a note already: the words went onto its end
    Added(PathBuf),
    /// there is a note of the page and nothing to add to it
    Kept(PathBuf),
}

/// An address as it is written into a note: without the place within the page (a route of a page that is a program of
/// its own, `#/…`, is kept), and so that Markdown readers keep it whole.
fn address(url: &str) -> String {
    let url = match url.split_once('#') {
        Some((page, place)) if !place.starts_with(['/', '!']) => page,
        _ => url,
    };
    url.replace(' ', "%20").replace('(', "%28").replace(')', "%29")
}

/// What the notes have of one page.
#[derive(Debug, PartialEq, Clone)]
pub struct Page {
    pub path: PathBuf,
    pub title: String,
    /// the passages quoted from it, a line each
    pub quotes: Vec<String>,
}

/// The note a page was saved into, if it was.
pub fn of_page_in(root: &Path, url: &str) -> Option<Page> {
    if !url.starts_with("http") && !url.starts_with("file:") {
        return None;
    }
    let link = format!("]({})", address(url));
    files(root).into_iter().find_map(|(path, ..)| {
        let text = std::fs::read_to_string(&path).ok()?;
        if !text.lines().any(|l| l.starts_with('[') && l.ends_with(&link)) {
            return None;
        }
        let named = text.lines().map(readable).find(|l| !l.is_empty());
        let title = named.unwrap_or_else(|| path.file_stem().unwrap_or_default().to_string_lossy().into_owned());
        let quotes = text.lines().filter_map(|l| l.strip_prefix('>')).map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect();
        Some(Page { path, title, quotes })
    })
}

pub fn of_page(url: &str) -> Option<Page> {
    of_page_in(&root(), url)
}

/// Save a page, or a passage of it, as a note: its name, its address, and the passage quoted. All that is taken from one
/// page goes into one note.
pub fn clip_in(root: &Path, title: &str, url: &str, passage: &str) -> std::io::Result<Clipped> {
    let address = address(url);
    let site = url.split("://").nth(1).unwrap_or(url).split('/').next().unwrap_or(url).trim_start_matches("www.").to_string();
    let source = format!("[{site}]({address})");
    let quoted: String = passage.trim().lines().map(|l| if l.trim().is_empty() { ">\n".to_string() } else { format!("> {}\n", l.trim()) }).collect();
    // the page's note, if it has one
    let had = files(root).into_iter().map(|f| f.0).find(|p| std::fs::read_to_string(p).is_ok_and(|t| t.lines().any(|l| l == source)));
    if let Some(path) = had {
        let text = std::fs::read_to_string(&path)?;
        if quoted.is_empty() || text.contains(&quoted) {
            return Ok(Clipped::Kept(path));
        }
        std::fs::write(&path, format!("{}\n\n{quoted}", text.trim_end()))?;
        return Ok(Clipped::Added(path));
    }
    let title: String = title.split_whitespace().collect::<Vec<_>>().join(" ");
    let title = if title.is_empty() { site.clone() } else { title };
    let name: String = title.chars().map(|c| if matches!(c, '/' | '\\' | ':' | '\0') { ' ' } else { c }).collect();
    let name: String = name.trim().trim_start_matches('.').chars().take(80).collect();
    let name = if name.trim().is_empty() { "Clipping".to_string() } else { name.trim().to_string() };
    let dir = root.join(CLIPPINGS);
    std::fs::create_dir_all(&dir)?;
    let path = (1..).map(|n| dir.join(if n == 1 { format!("{name}.md") } else { format!("{name} {n}.md") })).find(|p| !p.exists()).unwrap_or_else(|| dir.join("Clipping.md"));
    let body = if quoted.is_empty() { String::new() } else { format!("\n{quoted}") };
    std::fs::write(&path, format!("# {title}\n\n{source}\n{body}"))?;
    Ok(Clipped::New(path))
}

pub fn clip(title: &str, url: &str, passage: &str) -> std::io::Result<Clipped> {
    clip_in(&root(), title, url, passage)
}

pub fn search(query: &str, limit: usize) -> Vec<Found> {
    search_in(&root(), query, limit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_taken_from_a_page_goes_into_one_note() {
        let d = std::env::temp_dir().join(format!("memrium-myelin-clip-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let url = "https://www.example.org/a_(b)";
        let Clipped::New(path) = clip_in(&d, "A page: of things", url, "first\n\nsecond").unwrap() else { panic!() };
        assert_eq!(path, d.join("Clippings/A page  of things.md"));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "# A page: of things\n\n[example.org](https://www.example.org/a_%28b%29)\n\n> first\n>\n> second\n");
        assert_eq!(clip_in(&d, "A page", url, "third").unwrap(), Clipped::Added(path.clone()));
        assert_eq!(clip_in(&d, "A page", url, "third").unwrap(), Clipped::Kept(path.clone()));
        assert_eq!(clip_in(&d, "A page", url, "").unwrap(), Clipped::Kept(path.clone()));
        assert!(std::fs::read_to_string(&path).unwrap().ends_with("> second\n\n> third\n"));
        let page = of_page_in(&d, "https://www.example.org/a_(b)#part").unwrap();
        assert_eq!((page.title.as_str(), page.quotes), ("A page: of things", vec!["first".to_string(), "second".into(), "third".into()]));
        assert_eq!(of_page_in(&d, "https://www.example.org/other"), None);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn words_find_notes_and_the_title_counts_first() {
        let d = std::env::temp_dir().join(format!("memrium-myelin-search-{}", std::process::id()));
        std::fs::create_dir_all(d.join("Home")).unwrap();
        std::fs::create_dir_all(d.join(".trash")).unwrap();
        std::fs::write(d.join("a.md"), "# Trip\n\n- [ ] buy **milk** for the road\n![p](.attachments/milkphoto.png)\n").unwrap();
        std::fs::write(d.join("Home/b.md"), "# Milk and bread\n").unwrap();
        std::fs::write(d.join(".trash/c.md"), "# milk\n").unwrap();
        let f = search_in(&d, "MILK", 5);
        assert_eq!(f.iter().map(|f| f.title.as_str()).collect::<Vec<_>>(), ["Milk and bread", "Trip"]);
        assert_eq!(f[1].snippet, "buy milk for the road");
        assert!(search_in(&d, "milkphoto", 5).is_empty());
        assert_eq!(search_in(&d, "road trip", 5).len(), 1);
        let _ = std::fs::remove_dir_all(&d);
    }
}

/// The note files of a folder, with when each was written.
pub fn list(root: &Path) -> Vec<(PathBuf, SystemTime)> {
    files(root)
}
