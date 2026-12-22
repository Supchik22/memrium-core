//! Talking to `memrium_plugins`, the host of extensions (see ../../PLUGINS.md): what a program asks and what it draws.
//! One request and one answer a connection, each a line of JSON, over a socket in the runtime folder.

use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::time::Duration;

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Line {
    Plain,
    Single,
    Double,
    Dashed,
    Wavy,
    DashDot,
}

/// Colours are the theme's.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tint {
    Ink,
    Muted,
    Accent,
}

/// A word, or a part of one, with its marks.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Piece {
    pub id: u32,
    pub text: String,
    pub line: Line,
    pub above: Option<String>,
    pub tint: Tint,
    /// no space before it
    pub joined: bool,
    pub clickable: bool,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum Content {
    Column,
    Row,
    Card,
    Heading(String),
    Text(String),
    Annotated(Vec<Piece>),
    Table(Vec<Vec<String>>),
    Button { label: String, enabled: bool, chosen: bool },
    Choice { label: String, items: Vec<(String, String)>, chosen: Option<String> },
    Field { label: String, value: String },
    Toggle { label: String, on: bool },
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Node {
    pub id: u32,
    pub content: Content,
    /// places in `View::nodes`
    pub children: Vec<u32>,
}

/// The first node is the root.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
pub struct View {
    pub nodes: Vec<Node>,
    /// written by a newer version: shown, never changed
    #[serde(default)]
    pub read_only: bool,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum Event {
    Pressed(u32),
    PiecePressed { node: u32, piece: u32 },
    Chosen { node: u32, value: String },
    Typed { node: u32, value: String },
    Toggled { node: u32, on: bool },
}

/// Something an extension offers to do with a selection.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Action {
    pub plugin: String,
    pub id: String,
    pub label: String,
}

/// One line of a launcher extension's answer.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Hit {
    pub plugin: String,
    pub id: String,
    pub title: String,
    pub subtitle: Option<String>,
    pub icon: Option<String>,
}

/// What picking a hit does; the program does it.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum Outcome {
    Nothing,
    Copy(String),
    /// an address of a host the extension may reach
    Open(String),
}

/// A command a browser extension puts in the menu.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Command {
    pub plugin: String,
    /// the extension's name
    pub name: String,
    pub id: String,
    pub label: String,
    pub key: Option<String>,
    pub needs_card: bool,
    /// it may ask to let the assistant run commands; whether the person let it
    pub may_command: bool,
    pub commands_on: bool,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Mark {
    pub colour: String,
    pub text: String,
}

/// What happened in the browser, for an extension.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum Input {
    Command(String),
    Area { title: String, url: String },
    AreaFailed(String),
    Answer(Result<String, String>),
    Marked(u32),
    Event(Event),
    Closed,
}

/// A question for the person's assistant.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Question {
    pub instructions: String,
    pub message: String,
    pub with_page: bool,
}

/// What an extension has the browser do (only what its permissions cover gets through).
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum Effect {
    TakeArea,
    RetakeArea,
    Ask(Question),
    Mark(Vec<Mark>),
    ClearMarks,
    Close,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Turn {
    pub state: String,
    pub view: Option<View>,
    pub effects: Vec<Effect>,
    pub copied: Option<String>,
}

/// What an extension shows of a file in Quick Look (what the host let through of it).
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
pub struct Looked {
    pub plugin: String,
    /// a picture file the host made for this answer: read it, then remove it
    pub picture: Option<PathBuf>,
    pub text: Option<Vec<String>>,
    pub markdown: Option<String>,
    pub facts: Vec<(String, String)>,
}

/// How long the assistant may take, seconds.
pub const PATIENCE: u64 = 240;

#[derive(Serialize, Deserialize, Clone, Debug)]
pub enum Ask {
    /// what the launcher sources offer for what was typed
    Search { query: String },
    Activate { plugin: String, id: String },
    /// what can be done with a selection in a note
    Actions,
    Run { plugin: String, action: String, selection: String },
    Show { plugin: String, block: String },
    Handle { plugin: String, block: String, event: Event },
    /// what browser extensions put in the menu
    Commands,
    Browser { plugin: String, state: String, input: Input },
    /// the question of a `Effect::Ask`, with the picture and the page's text the browser kept
    Assist { plugin: String, question: Question, picture: PathBuf, page: Option<PathBuf> },
    /// the person's switch: may this extension's assistant run commands
    AllowCommands { plugin: String, on: bool },
    /// Quick Look on `path`: the extension that names its kind shows it
    Look { path: PathBuf, mime: String },
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum Answer {
    Actions(Vec<Action>),
    Hits(Vec<Hit>),
    Outcome(Outcome),
    /// the text of a new block
    Block(String),
    /// `block`: the whole new text of the block; none: the note stays as it is
    Shown { block: Option<String>, view: View, copied: Option<String> },
    Commands(Vec<Command>),
    Turn(Turn),
    Said(Result<String, String>),
    Looked(Looked),
    Done,
    /// there is no such extension, or it is switched off
    Absent(String),
    Failed(String),
}

pub fn socket() -> Option<PathBuf> {
    Some(PathBuf::from(std::env::var_os("XDG_RUNTIME_DIR")?).join("memrium-plugins.sock"))
}

fn exchange(stream: UnixStream, ask: &Ask) -> Result<Answer, String> {
    let said = |e: std::io::Error| e.to_string();
    let patience = if matches!(ask, Ask::Assist { .. }) { PATIENCE + 20 } else { 20 };
    stream.set_read_timeout(Some(Duration::from_secs(patience))).map_err(said)?;
    let mut out = &stream;
    let line = serde_json::to_string(ask).map_err(|e| e.to_string())?;
    writeln!(out, "{line}").map_err(said)?;
    let mut answer = String::new();
    BufReader::new(&stream).read_line(&mut answer).map_err(said)?;
    serde_json::from_str(&answer).map_err(|e| e.to_string())
}

/// Asks the host listening at `path`.
pub fn ask_at(path: &std::path::Path, ask: &Ask) -> Result<Answer, String> {
    exchange(UnixStream::connect(path).map_err(|e| e.to_string())?, ask)
}

/// Asks the host, starting it when it is not running. It blocks: call it off the drawing thread.
pub fn ask(ask: &Ask) -> Result<Answer, String> {
    let path = socket().ok_or("there is no runtime folder")?;
    if let Ok(s) = UnixStream::connect(&path) {
        return exchange(s, ask);
    }
    std::process::Command::new(crate::fsops::own_program("memrium_plugins")).arg("serve").stdin(std::process::Stdio::null()).spawn().map_err(|e| e.to_string())?;
    for _ in 0..100 {
        std::thread::sleep(Duration::from_millis(30));
        if let Ok(s) = UnixStream::connect(&path) {
            return exchange(s, ask);
        }
    }
    Err("the extension host did not start".into())
}

/// Whether a Quick Look extension that names a kind of file (`types` of its manifest: extensions such as `ics`, MIME
/// types such as `text/calendar`, or a family such as `audio/*`) names this one.
pub fn claims(types: &[String], name: &str, mime: &str) -> bool {
    let ext = name.rsplit_once('.').map(|(_, e)| e.to_lowercase()).unwrap_or_default();
    let mime = mime.to_lowercase();
    types.iter().any(|t| {
        let t = t.to_lowercase();
        match t.strip_suffix("/*") {
            Some(family) => mime.split('/').next() == Some(family),
            None if t.contains('/') => mime == t,
            None => !ext.is_empty() && ext == t,
        }
    })
}

/// The kinds of file the installed Quick Look extensions name, read from their manifests without starting the host.
fn quicklook_kinds() -> Vec<Vec<String>> {
    let base = std::env::var_os("XDG_DATA_HOME").map(PathBuf::from).unwrap_or_else(|| crate::fsops::home().join(".local/share"));
    let Ok(dirs) = std::fs::read_dir(base.join("memrium/plugins")) else { return Vec::new() };
    dirs.flatten()
        .filter_map(|d| {
            let m: toml::Value = std::fs::read_to_string(d.path().join("plugin.toml")).ok()?.parse().ok()?;
            let list = |key: &str| m.get(key).and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect::<Vec<_>>()).unwrap_or_default();
            list("extends").iter().any(|e| e == "quicklook").then(|| list("types"))
        })
        .collect()
}

/// What an installed extension shows of the file at `path`, when one names its kind. It blocks (the host may start and
/// the extension may take a moment): call it off the drawing thread. None: no one names it, or it did not answer.
pub fn look(path: &std::path::Path, mime: &str) -> Option<Looked> {
    let name = path.file_name()?.to_string_lossy().into_owned();
    if !quicklook_kinds().iter().any(|t| claims(t, &name, mime)) {
        return None;
    }
    match ask(&Ask::Look { path: path.to_path_buf(), mime: mime.to_string() }) {
        Ok(Answer::Looked(l)) => Some(l),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::claims;

    #[test]
    fn a_kind_is_named_by_extension_type_or_family() {
        let t = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(claims(&t(&["ics"]), "Plan.ICS", "text/calendar"));
        assert!(claims(&t(&["text/calendar"]), "plan", "text/calendar"));
        assert!(claims(&t(&["audio/*"]), "a.xyz", "audio/flac"));
        assert!(!claims(&t(&["audio/*"]), "a.xyz", "video/mp4"));
        assert!(!claims(&t(&["ics"]), "ics", "text/plain"), "a file called ics has no extension");
        assert!(!claims(&t(&[]), "a.ics", "text/calendar"));
    }
}
