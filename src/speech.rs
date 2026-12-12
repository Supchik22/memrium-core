//! Speech to text on this computer (whisper.cpp), for dictation in the shell and voice notes in Notes. Nothing leaves
//! the machine. The model (whisper "small", 466 MB, many languages) lives in `~/.local/share/memrium/models/whisper`;
//! `MEMRIUM_WHISPER` names the `whisper-cli` program when it is not on PATH.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const MODEL: &str = "ggml-small.bin";
const MODEL_URL: &str = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin";

fn home() -> PathBuf {
    std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default()
}

pub fn model_path() -> PathBuf {
    home().join(".local/share/memrium/models/whisper").join(MODEL)
}

fn whisper() -> String {
    if let Some(w) = std::env::var("MEMRIUM_WHISPER").ok().filter(|w| !w.is_empty()) {
        return w;
    }
    // a copy kept for Memrium (a Nix store link at ~/.local/share/memrium/whisper-cpp) when it is not on PATH
    let kept = home().join(".local/share/memrium/whisper-cpp/bin/whisper-cli");
    let on_path = std::env::var_os("PATH").is_some_and(|p| std::env::split_paths(&p).any(|d| d.join("whisper-cli").exists()));
    if !on_path && kept.exists() {
        return kept.to_string_lossy().into_owned();
    }
    "whisper-cli".into()
}

/// Fetch the model (takes minutes): done once, when it is first needed.
pub fn download() -> Result<(), String> {
    let path = model_path();
    std::fs::create_dir_all(path.parent().ok_or("no folder")?).map_err(|e| e.to_string())?;
    let part = path.with_extension("part");
    let ok = Command::new("curl").args(["-sL", "--fail", "-o"]).arg(&part).arg(MODEL_URL).status().map_err(|e| e.to_string())?.success();
    if !ok {
        return Err("the download failed".into());
    }
    std::fs::rename(&part, &path).map_err(|e| e.to_string())
}

/// The language to expect where there is no keyboard setup to go by: `MEMRIUM_DICTATE_LANG`, else the first of the
/// locale's settings that is not English, else whisper's own guess.
pub fn locale_language() -> String {
    if let Ok(l) = std::env::var("MEMRIUM_DICTATE_LANG") {
        return l;
    }
    ["LC_ALL", "LC_MESSAGES", "LANG", "LC_TIME", "LC_NUMERIC"]
        .iter()
        .filter_map(|k| std::env::var(k).ok())
        .filter_map(|v| v.get(..2).map(str::to_string))
        .find(|l| l.chars().all(|c| c.is_ascii_lowercase()) && l != "en")
        .unwrap_or_else(|| "auto".into())
}

/// The words in a recording (16 kHz mono WAV). `context` shortens what whisper looks at for a short phrase (much
/// faster); `None` for a long recording.
pub fn transcribe(wav: &Path, lang: &str, context: Option<u32>) -> Result<String, String> {
    // from silence whisper makes words up: a recording with nothing loud in it has none
    if std::fs::read(wav).is_ok_and(|bytes| is_quiet(bytes.get(44..).unwrap_or_default())) {
        return Ok(String::new());
    }
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(2, 10);
    let mut c = Command::new(whisper());
    c.arg("-m").arg(model_path()).args(["-l", lang, "-nt", "-np", "-t", &threads.to_string()]);
    if let Some(ctx) = context {
        c.args(["-ac", &ctx.to_string()]);
    }
    match c.arg("-f").arg(wav).stdin(Stdio::null()).output() {
        Ok(o) if o.status.success() => Ok(clean(&String::from_utf8_lossy(&o.stdout))),
        Ok(o) => Err(String::from_utf8_lossy(&o.stderr).lines().last().unwrap_or("whisper failed").to_string()),
        Err(e) => Err(format!("whisper-cli is not installed ({e})")),
    }
}

/// No tenth of a second of these 16-bit samples is as loud as quiet speech.
fn is_quiet(samples: &[u8]) -> bool {
    samples.chunks(3200).all(|w| {
        let sum: f64 = w.chunks_exact(2).map(|b| (i16::from_le_bytes([b[0], b[1]]) as f64 / 32768.0).powi(2)).sum();
        (sum / (w.len() / 2).max(1) as f64).sqrt() < 0.012
    })
}

/// The words, without the marks whisper puts for silence or music.
fn clean(s: &str) -> String {
    let mut t = s.split_whitespace().collect::<Vec<_>>().join(" ");
    for mark in ["[BLANK_AUDIO]", "[MUSIC]", "(music)", "(Музика)", "(музика)", "[Музика]"] {
        t = t.replace(mark, "");
    }
    t.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_is_not_read() {
        assert!(is_quiet(&[0; 32000]));
        let loud: Vec<u8> = (0..1600).flat_map(|i| (if i % 20 < 10 { 4000i16 } else { -4000 }).to_le_bytes()).collect();
        assert!(!is_quiet(&[vec![0; 6400], loud].concat()));
    }
}
