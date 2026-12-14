//! Memrium Web seen from the rest of the desktop: the open tabs, the pages visited, and a way to ask the running
//! browser for one of them.

use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tab {
    pub id: u32,
    pub title: String,
    pub url: String,
    pub front: bool,
    /// what its process takes, megabytes (0: not known)
    #[serde(default)]
    pub memory: u32,
    #[serde(default)]
    pub asleep: bool,
    /// the desktop it belongs to, when tabs are kept by desktop
    #[serde(default)]
    pub desk: Option<u8>,
}

/// A page the browser remembers.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Visit {
    pub url: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub last: u64,
    #[serde(default)]
    pub visits: u32,
}

fn runtime() -> Option<PathBuf> {
    std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from)
}

fn data() -> Option<PathBuf> {
    let base = std::env::var_os("XDG_DATA_HOME").map(PathBuf::from).filter(|p| p.is_absolute());
    base.or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share"))).map(|p| p.join("memrium/web"))
}

/// The browser's side: the list of its tabs, for whoever asks.
pub fn publish(tabs: &[Tab]) {
    let Some(dir) = runtime() else { return };
    let (tmp, file) = (dir.join("memrium-web-tabs.new"), dir.join("memrium-web-tabs.json"));
    if let Ok(text) = serde_json::to_vec(tabs) {
        use std::os::unix::fs::OpenOptionsExt;
        let done = std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(&tmp).and_then(|mut f| f.write_all(&text));
        if done.and_then(|()| std::fs::rename(&tmp, &file)).is_err() {
            eprintln!("memrium-web: the list of tabs was not written");
        }
    }
}

/// The browser's side: `heard` gets every line another program says to it, on a thread of its own.
pub fn listen(heard: impl Fn(String) + Send + 'static) -> std::io::Result<()> {
    let path = runtime().ok_or_else(|| std::io::Error::other("no XDG_RUNTIME_DIR"))?.join("memrium-web.sock");
    listen_at(&path, heard)
}

fn listen_at(path: &Path, heard: impl Fn(String) + Send + 'static) -> std::io::Result<()> {
    // (one left behind by a browser that is gone; a running one is never replaced: only the first window listens)
    let _ = std::fs::remove_file(path);
    let socket = UnixListener::bind(path)?;
    std::thread::spawn(move || {
        for stream in socket.incoming().flatten() {
            let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
            for line in BufReader::new(stream).lines().map_while(Result::ok) {
                heard(line);
            }
        }
    });
    Ok(())
}

/// Says a line to the running browser (`tab 5`, `open https://…`). False when none is running.
pub fn ask(line: &str) -> bool {
    runtime().is_some_and(|d| ask_at(&d.join("memrium-web.sock"), line))
}

fn ask_at(path: &Path, line: &str) -> bool {
    UnixStream::connect(path).and_then(|mut s| writeln!(s, "{}", line.replace('\n', " "))).is_ok()
}

/// The shell's side: the desktop shown is now `n`.
pub fn set_desk(n: u8) {
    if let Some(dir) = runtime() {
        let _ = std::fs::write(dir.join("memrium-desk"), n.to_string());
    }
    ask(&format!("desk {n}"));
}

/// The desktop the shell last said it shows.
pub fn desk() -> u8 {
    runtime().and_then(|d| std::fs::read_to_string(d.join("memrium-desk")).ok()).and_then(|s| s.trim().parse().ok()).unwrap_or(0)
}

/// The tabs of the running browser; none when it is not running.
pub fn tabs() -> Vec<Tab> {
    let Some(dir) = runtime() else { return Vec::new() };
    if UnixStream::connect(dir.join("memrium-web.sock")).is_err() {
        return Vec::new();
    }
    std::fs::read(dir.join("memrium-web-tabs.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
}

/// Every word of `query` in the title or the address.
fn fits(query: &str, title: &str, url: &str) -> bool {
    let (t, u) = (title.to_lowercase(), url.to_lowercase());
    let mut words = query.split_whitespace().map(str::to_lowercase).peekable();
    words.peek().is_some() && words.all(|w| t.contains(&w) || u.contains(&w))
}

/// The open tabs that answer `query`, and the pages visited (not open now), the most visited first.
pub fn search(query: &str, most_tabs: usize, most_visits: usize) -> (Vec<Tab>, Vec<Visit>) {
    let visits: Vec<Visit> = data().and_then(|d| std::fs::read(d.join("history.json")).ok()).and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    pick(query, tabs(), visits, most_tabs, most_visits)
}

fn pick(query: &str, mut tabs: Vec<Tab>, mut visits: Vec<Visit>, most_tabs: usize, most_visits: usize) -> (Vec<Tab>, Vec<Visit>) {
    let open: std::collections::HashSet<String> = tabs.iter().map(|t| t.url.clone()).collect();
    tabs.retain(|t| fits(query, &t.title, &t.url));
    tabs.truncate(most_tabs);
    visits.retain(|v| !open.contains(&v.url) && fits(query, &v.title, &v.url));
    visits.sort_by_key(|v| std::cmp::Reverse((v.visits, v.last)));
    visits.truncate(most_visits);
    (tabs, visits)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn visit(url: &str, title: &str, visits: u32) -> Visit {
        Visit { url: url.into(), title: title.into(), last: 0, visits }
    }

    #[test]
    fn open_tabs_come_before_the_same_page_in_history() {
        let tabs = vec![Tab { id: 3, title: "Nix manual".into(), url: "https://nixos.org/manual".into(), front: true, memory: 0, asleep: false, desk: None }];
        let visits = vec![visit("https://nixos.org/manual", "Nix manual", 9), visit("https://nixos.org/wiki", "NixOS Wiki", 1), visit("https://search.nixos.org", "NixOS Search", 5)];
        let (t, v) = pick("nix", tabs, visits, 3, 3);
        assert_eq!(t.len(), 1);
        assert_eq!(v.iter().map(|v| v.title.as_str()).collect::<Vec<_>>(), ["NixOS Search", "NixOS Wiki"]);
        assert_eq!(pick("wiki nix", Vec::new(), vec![visit("https://nixos.org/wiki", "NixOS Wiki", 1)], 3, 3).1.len(), 1);
        assert!(pick("  ", Vec::new(), vec![visit("a", "b", 1)], 3, 3).1.is_empty());
    }

    #[test]
    fn a_line_said_is_heard() {
        let path = std::env::temp_dir().join(format!("memrium-webtabs-{}.sock", std::process::id()));
        let (say, heard) = std::sync::mpsc::channel();
        listen_at(&path, move |l| drop(say.send(l))).unwrap();
        assert!(ask_at(&path, "tab 5"));
        assert_eq!(heard.recv_timeout(std::time::Duration::from_secs(2)).unwrap(), "tab 5");
        let _ = std::fs::remove_file(path);
    }
}
