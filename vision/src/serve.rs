//! The heavy side, run by the `memrium_vision` program: answers requests until its input ends. Models are loaded on the
//! first request that needs them and kept while it runs.

use crate::semsearch::{self, Clip, Index, Kind, Why};
use crate::{cutout, ocr, wire};
use serde_json::{json, Value};
use std::io::Write;
use std::os::unix::ffi::OsStrExt;

#[derive(Default)]
struct State {
    reader: Option<ocr::Reader>,
    segmenter: Option<cutout::Segmenter>,
    /// the picture objects are lifted out of
    picture: Option<(Vec<u8>, cutout::Embedding)>,
    /// None: not tried yet; Some(None): it would not load
    clip: Option<Option<Clip>>,
    index: Index,
    stamp: Option<std::time::SystemTime>,
}

impl State {
    fn answer(&mut self, head: &Value, data: Vec<u8>) -> Result<(Value, Vec<u8>), String> {
        let n = |v: &Value| v.as_u64().unwrap_or(0) as usize;
        let size = || -> Result<(usize, usize), String> {
            let (w, h) = (n(&head["w"]), n(&head["h"]));
            (w > 0 && h > 0 && w.checked_mul(h).and_then(|p| p.checked_mul(4)) == Some(data.len())).then_some((w, h)).ok_or_else(|| "a picture of the wrong size".into())
        };
        match head["cmd"].as_str().unwrap_or("") {
            "read" => {
                let (w, h) = size()?;
                if !cutout::onnxruntime() {
                    return Err("onnxruntime is not installed".into());
                }
                if self.reader.is_none() {
                    if !ocr::models_present() {
                        ocr::fetch_models()?;
                    }
                    self.reader = Some(ocr::Reader::load(&ocr::model_dir())?);
                }
                let Some(reader) = &self.reader else { return Err("no reader".into()) };
                let lines: Vec<Value> = reader.read(&data, w, h)?.iter().map(|l| json!({"rect": l.rect, "text": l.text, "spans": l.spans, "score": l.score})).collect();
                Ok((json!({ "lines": lines }), Vec::new()))
            }
            "picture" => {
                let (w, h) = size()?;
                if !cutout::models_present() {
                    return Err("the object models are not downloaded (open a picture and Alt-drag once)".into());
                }
                if self.segmenter.is_none() {
                    self.segmenter = Some(cutout::Segmenter::load(&cutout::model_dir())?);
                }
                let Some(seg) = &self.segmenter else { return Err("no segmenter".into()) };
                let emb = seg.embed(&data, w, h)?;
                self.picture = Some((data, emb));
                Ok((json!({}), Vec::new()))
            }
            "lift" => {
                let (Some(seg), Some((rgba, emb))) = (&self.segmenter, &self.picture) else { return Err("no picture given".into()) };
                let f = |v: &Value| v.as_f64().unwrap_or(0.0) as f32;
                match seg.cut_within(emb, rgba, [f(&head["at"][0]), f(&head["at"][1])], f(&head["max_area"]))? {
                    None => Ok((json!({"none": true}), Vec::new())),
                    Some(c) => Ok((json!({"w": c.image.width(), "h": c.image.height(), "origin": c.origin, "score": c.score}), c.image.into_raw())),
                }
            }
            "search" => {
                let q = head["q"].as_str().unwrap_or("");
                let now = std::fs::metadata(semsearch::index_path()).and_then(|m| m.modified()).ok();
                if now != self.stamp {
                    self.index = Index::load(&semsearch::index_path());
                    self.stamp = now;
                }
                if self.clip.is_none() && semsearch::models_present() {
                    self.clip = Some(Clip::load(false).map_err(|e| eprintln!("semantic search: {e}")).ok());
                }
                let qvec = self.clip.as_ref().and_then(Option::as_ref).and_then(|c| c.embed_text(q).ok());
                let hits: Vec<Value> = self
                    .index
                    .search(qvec.as_deref(), q, 6)
                    .into_iter()
                    .map(|h| {
                        let kind = match h.kind {
                            Kind::Photo => "photo",
                            Kind::Screenshot => "screenshot",
                            Kind::Document => "document",
                        };
                        let mut v = json!({"path": h.path.as_os_str().as_bytes(), "kind": kind, "score": h.score});
                        match h.why {
                            Why::Words(w) => v["words"] = json!(w),
                            Why::Meaning(m) => v["meaning"] = json!(m),
                        }
                        v
                    })
                    .collect();
                Ok((json!({ "hits": hits }), Vec::new()))
            }
            other => Err(format!("unknown request {other:?}")),
        }
    }
}

/// The program's whole work.
pub fn run() {
    // before anything starts a thread (see `cutout::preload`)
    cutout::preload();
    // the answers go out on a copy of stdout; stdout itself then leads to stderr, so that nothing a library prints can
    // get between them
    // SAFETY: dup and dup2 of the standard descriptors, before any other thread exists
    let mut out = unsafe {
        use std::os::fd::FromRawFd;
        let fd = libc::dup(1);
        if fd < 0 || libc::dup2(2, 1) < 0 {
            eprintln!("memrium_vision: cannot set up its output");
            return;
        }
        std::fs::File::from_raw_fd(fd)
    };
    let mut input = std::io::stdin().lock();
    let mut state = State::default();
    while let Ok((head, data)) = wire::recv(&mut input) {
        let (answer, data) = state.answer(&head, data).unwrap_or_else(|e| (json!({ "error": e }), Vec::new()));
        if wire::send(&mut out, &answer, &data).and_then(|()| out.flush()).is_err() {
            break;
        }
    }
}
