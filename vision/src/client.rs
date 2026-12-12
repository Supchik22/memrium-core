//! The light side: asks the helper program (`memrium_vision`, see `serve`) instead of running the networks here. A
//! program that uses only this module (and the types) is not built with the networks in it: the linker drops them. The
//! shell does so, which also means a model that crashes does not take the desktop with it.
//!
//! `program` is the helper's path (`memrium_core::fsops::own_program("memrium_vision")`). Every call blocks: use a
//! worker thread.

use crate::cutout::Cutout;
use crate::ocr::Line;
use crate::semsearch::{Hit, Kind, Why};
use crate::wire;
use serde_json::{json, Value};
use std::os::unix::ffi::OsStringExt;
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

/// A running helper. Dropping it ends it, and frees what its models took.
pub struct Helper {
    child: Child,
    to: Option<ChildStdin>,
    from: ChildStdout,
}

impl Helper {
    pub fn start(program: &std::path::Path) -> Result<Helper, String> {
        let mut child = Command::new(program)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| format!("could not start {}: {e}", program.display()))?;
        match (child.stdin.take(), child.stdout.take()) {
            (Some(to), Some(from)) => Ok(Helper { child, to: Some(to), from }),
            _ => Err("no pipes to the helper".into()),
        }
    }

    fn call(&mut self, head: Value, data: &[u8]) -> Result<(Value, Vec<u8>), String> {
        let to = self.to.as_mut().ok_or("the helper is closed")?;
        let gone = |e: std::io::Error| format!("memrium_vision stopped: {e}");
        wire::send(to, &head, data).map_err(gone)?;
        let (answer, data) = wire::recv(&mut self.from).map_err(gone)?;
        match answer.get("error").and_then(Value::as_str) {
            Some(e) => Err(e.to_string()),
            None => Ok((answer, data)),
        }
    }

    /// The text in a picture (straight RGBA).
    pub fn read(&mut self, rgba: &[u8], w: usize, h: usize) -> Result<Vec<Line>, String> {
        let (answer, _) = self.call(json!({"cmd": "read", "w": w, "h": h}), rgba)?;
        let nums = |v: &Value| -> Vec<f32> { v.as_array().map(|a| a.iter().filter_map(|n| n.as_f64().map(|n| n as f32)).collect()).unwrap_or_default() };
        Ok(answer["lines"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|l| {
                let rect = nums(&l["rect"]).try_into().ok()?;
                let spans = l["spans"].as_array()?.iter().filter_map(|s| nums(s).try_into().ok()).collect();
                Some(Line { rect, text: l["text"].as_str()?.to_string(), spans, score: l["score"].as_f64().unwrap_or(0.0) as f32 })
            })
            .collect())
    }

    /// Hand over the picture that objects are then lifted out of.
    pub fn picture(&mut self, rgba: &[u8], w: usize, h: usize) -> Result<(), String> {
        self.call(json!({"cmd": "picture", "w": w, "h": h}), rgba).map(|_| ())
    }

    /// The object under a point of that picture, at most `max_area` of it.
    pub fn lift(&mut self, at: [f32; 2], max_area: f32) -> Result<Option<Cutout>, String> {
        let (a, data) = self.call(json!({"cmd": "lift", "at": at, "max_area": max_area}), &[])?;
        if a.get("none").is_some() {
            return Ok(None);
        }
        let n = |v: &Value| v.as_u64().unwrap_or(0) as u32;
        let image = image::RgbaImage::from_raw(n(&a["w"]), n(&a["h"]), data).ok_or("a broken answer from memrium_vision")?;
        Ok(Some(Cutout { image, origin: [n(&a["origin"][0]), n(&a["origin"][1])], score: a["score"].as_f64().unwrap_or(0.0) as f32 }))
    }

    pub fn search(&mut self, query: &str) -> Result<Vec<Hit>, String> {
        let (answer, _) = self.call(json!({"cmd": "search", "q": query}), &[])?;
        Ok(answer["hits"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|h| {
                let path: Vec<u8> = h["path"].as_array()?.iter().filter_map(|b| b.as_u64().map(|b| b as u8)).collect();
                let kind = match h["kind"].as_str()? {
                    "photo" => Kind::Photo,
                    "screenshot" => Kind::Screenshot,
                    _ => Kind::Document,
                };
                let why = match h["words"].as_str() {
                    Some(w) => Why::Words(w.to_string()),
                    None => Why::Meaning(h["meaning"].as_f64().unwrap_or(0.0) as f32),
                };
                Some(Hit { path: PathBuf::from(std::ffi::OsString::from_vec(path)), kind, score: h["score"].as_f64().unwrap_or(0.0) as f32, why })
            })
            .collect())
    }
}

impl Drop for Helper {
    fn drop(&mut self) {
        // the end of its input is its signal to leave
        self.to = None;
        let _ = self.child.wait();
    }
}

/// How long the search helper is kept after the last query: its text model is some 135 MB.
const KEEP: Duration = Duration::from_secs(5 * 60);

/// Search by meaning for a search field: ask as the user types, read the answer when it has come.
pub struct Searcher {
    tx: Mutex<mpsc::Sender<String>>,
    done: Arc<Mutex<(String, Vec<Hit>)>>,
    generation: Arc<AtomicU64>,
}

impl Searcher {
    pub fn new(program: PathBuf) -> Arc<Searcher> {
        let (tx, rx) = mpsc::channel::<String>();
        let done = Arc::new(Mutex::new((String::new(), Vec::new())));
        let generation = Arc::new(AtomicU64::new(0));
        let (d, g) = (done.clone(), generation.clone());
        std::thread::Builder::new()
            .name("semantic-search".into())
            .spawn(move || {
                let mut helper: Option<Helper> = None;
                loop {
                    let mut q = match rx.recv_timeout(KEEP) {
                        Ok(q) => q,
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            helper = None;
                            continue;
                        }
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    };
                    // only the latest query matters
                    while let Ok(next) = rx.try_recv() {
                        q = next;
                    }
                    if helper.is_none() {
                        helper = Helper::start(&program).map_err(|e| eprintln!("semantic search: {e}")).ok();
                    }
                    let hits = match helper.as_mut().map(|h| h.search(&q)) {
                        Some(Ok(hits)) => hits,
                        Some(Err(e)) => {
                            // (started afresh next time)
                            eprintln!("semantic search: {e}");
                            helper = None;
                            Vec::new()
                        }
                        None => Vec::new(),
                    };
                    if let Ok(mut d) = d.lock() {
                        *d = (q, hits);
                    }
                    g.fetch_add(1, Ordering::Relaxed);
                }
            })
            .ok();
        Arc::new(Searcher { tx: Mutex::new(tx), done, generation })
    }

    /// Ask for `query` (answered in the background).
    pub fn ask(&self, query: &str) {
        if let Ok(tx) = self.tx.lock() {
            let _ = tx.send(query.to_string());
        }
    }

    /// What was found for `query`, if that is the latest answer.
    pub fn results(&self, query: &str) -> Option<Vec<Hit>> {
        let d = self.done.lock().ok()?;
        (d.0 == query).then(|| d.1.clone())
    }

    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Relaxed)
    }
}
