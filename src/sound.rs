//! The desktop's sound as a graph: what plays and listens, the devices, and the wires between them. Read from
//! `pw-dump` (which can go on telling of changes), driven with `wpctl`, `pw-metadata` and `pw-link`.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::io::BufReader;
use std::process::{Command, Stdio};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// a program that plays
    Playing,
    /// a microphone or another source
    Source,
    /// speakers, headphones
    Sink,
    /// a program that records
    Recording,
}

impl Kind {
    /// Whether sound comes out of it (a wire starts here) or goes into it.
    pub fn gives(self) -> bool {
        matches!(self, Kind::Playing | Kind::Source)
    }

    pub fn is_stream(self) -> bool {
        matches!(self, Kind::Playing | Kind::Recording)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub id: u32,
    pub serial: u64,
    pub kind: Kind,
    /// PipeWire's own name (what `default.audio.sink` says)
    pub key: String,
    pub name: String,
    pub detail: String,
    /// as loud as the slider shows it (1.0: full): the loudest of the channels
    pub volume: f32,
    /// each channel, on the slider's scale (empty: not said)
    pub levels: Vec<f32>,
    pub muted: bool,
    /// sound goes through it now
    pub running: bool,
    /// a page of Memrium Web
    pub web: bool,
    /// a program's names for itself that an icon may be found by, the likeliest first
    pub hints: Vec<String>,
    /// the sound card it is an output of, and its number among that card's HDMI/DisplayPort outputs
    pub hdmi: Option<(u32, u32)>,
    pub tech: Tech,
}

/// What else PipeWire knows of a node.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tech {
    /// the format running now (or the one it would run in): samples, per second, channels
    pub format: String,
    pub rate: u32,
    pub channels: u32,
    /// milliseconds of sound a program asks to have ready
    pub latency: Option<f32>,
    /// the sound card, and the node's number among the card's ends
    pub card: Option<u32>,
    pub end: Option<u32>,
    /// for a program: how it speaks to PipeWire, its executable, what it calls what it plays
    pub api: String,
    pub binary: String,
    pub media: String,
    /// the program's process number as it says (inside a sandbox it is the sandbox's own, not ours), and the id it
    /// gives itself (a Flatpak's, a portal's)
    pub pid: u32,
    pub app_id: String,
    /// what a device says it is (`headphones`, `speaker`, `microphone`, `hdmi`...), the icon it names, and whether it
    /// is one made in software (a virtual cable or microphone) and not a piece of hardware
    pub form: String,
    pub icon: String,
    pub virt: bool,
}

/// A sound card.
#[derive(Clone, Debug, Default)]
pub struct Card {
    pub vendor: String,
    pub product: String,
    /// "usb", "pci", "bluetooth"
    pub bus: String,
    pub codec: String,
    /// (end, what is in use there: "Speakers", "Headphones")
    routes: Vec<(u32, String)>,
}

#[derive(Clone, Debug, PartialEq)]
struct Port {
    node: u32,
    out: bool,
    channel: String,
    /// a device's copy of what it plays
    monitor: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Graph {
    pub nodes: BTreeMap<u32, Node>,
    ports: BTreeMap<u32, Port>,
    /// id -> (from node, to node)
    pub links: BTreeMap<u32, (u32, u32)>,
    /// id -> (from port, to port)
    link_ports: BTreeMap<u32, (u32, u32)>,
    pub default_sink: String,
    pub default_source: String,
    /// (card, HDMI output) with nothing plugged into it
    empty: std::collections::BTreeSet<(u32, u32)>,
    pub cards: BTreeMap<u32, Card>,
}

fn number(v: &Value) -> Option<u64> {
    v.as_u64().or_else(|| v.as_str()?.parse().ok())
}

impl Graph {
    /// Takes a list of `pw-dump`: whole objects, new or changed, and those gone (with nothing in them).
    pub fn apply(&mut self, list: &Value) {
        for o in list.as_array().into_iter().flatten() {
            let Some(id) = o["id"].as_u64().map(|i| i as u32) else { continue };
            let kind = o["type"].as_str().unwrap_or("");
            if kind.is_empty() || (o.get("info").is_some_and(Value::is_null)) {
                self.nodes.remove(&id);
                self.ports.remove(&id);
                self.links.remove(&id);
                self.link_ports.remove(&id);
                continue;
            }
            let info = &o["info"];
            let props = &info["props"];
            match kind.rsplit(':').next().unwrap_or("") {
                "Node" => self.node(id, info, props),
                "Port" => {
                    if let Some(node) = number(&props["node.id"]) {
                        let port = Port { node: node as u32, out: info["direction"].as_str() == Some("output"), channel: props["audio.channel"].as_str().unwrap_or("").to_string(), monitor: props["port.monitor"].as_bool() == Some(true) || props["port.monitor"].as_str() == Some("true") };
                        self.ports.insert(id, port);
                    }
                }
                "Link" => {
                    if let (Some(a), Some(b)) = (number(&info["output-node-id"]), number(&info["input-node-id"])) {
                        self.links.insert(id, (a as u32, b as u32));
                    }
                    if let (Some(a), Some(b)) = (number(&info["output-port-id"]), number(&info["input-port-id"])) {
                        self.link_ports.insert(id, (a as u32, b as u32));
                    }
                }
                "Device" => {
                    let text = |k: &str| props[k].as_str().unwrap_or("").to_string();
                    let routes = info["params"]["Route"].as_array().into_iter().flatten().filter_map(|r| Some((number(&r["device"])? as u32, r["description"].as_str()?.to_string()))).collect();
                    self.cards.insert(id, Card { vendor: text("device.vendor.name"), product: text("device.product.name"), bus: text("device.bus"), codec: text("api.bluez5.codec"), routes });
                    for r in info["params"]["EnumRoute"].as_array().into_iter().flatten() {
                        let Some(n) = r["name"].as_str().and_then(|n| n.strip_prefix("hdmi-output-")?.parse::<u32>().ok()) else { continue };
                        if r["available"].as_str() == Some("no") {
                            self.empty.insert((id, n));
                        } else {
                            self.empty.remove(&(id, n));
                        }
                    }
                }
                "Metadata" => {
                    for m in o["metadata"].as_array().into_iter().flatten() {
                        let name = m["value"]["name"].as_str().unwrap_or("").to_string();
                        match m["key"].as_str() {
                            Some("default.audio.sink") => self.default_sink = name,
                            Some("default.audio.source") => self.default_source = name,
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
    }

    fn node(&mut self, id: u32, info: &Value, props: &Value) {
        let text = |k: &str| props[k].as_str().unwrap_or("").to_string();
        let kind = match props["media.class"].as_str() {
            Some("Stream/Output/Audio") => Kind::Playing,
            Some("Stream/Input/Audio") => Kind::Recording,
            Some("Audio/Sink" | "Audio/Sink/Virtual") => Kind::Sink,
            Some("Audio/Source" | "Audio/Source/Virtual") => Kind::Source,
            _ => return,
        };
        // (the Mixer's own level meters are not programs that record)
        if text("node.name") == "memrium-meter" {
            return;
        }
        // (the streams inside a loopback or a filter are its own wiring, not programs)
        if kind.is_stream() && !text("node.link-group").is_empty() && !(text("node.name").starts_with("memrium-block.") && kind == Kind::Playing) {
            return;
        }
        let first = |keys: &[&str]| keys.iter().map(|k| text(k)).find(|v| !v.is_empty()).unwrap_or_default();
        let mut name = if kind.is_stream() { first(&["application.name", "node.description", "node.name"]) } else { first(&["node.description", "node.nick", "node.name"]) };
        // a card in the "Pro Audio" profile has every output by itself, all with the card's name and a number
        let alsa = text("alsa.id");
        let hdmi_at = alsa.strip_prefix("HDMI ").and_then(|n| n.trim().parse::<u32>().ok());
        if text("node.name").contains(".pro-") && !alsa.is_empty() {
            name = match hdmi_at {
                Some(n) => format!("HDMI / DisplayPort {}", n + 1),
                None => format!("{name} · {alsa}"),
            };
        }
        let hdmi = if kind == Kind::Sink { number(&props["device.id"]).map(|d| d as u32).zip(hdmi_at) } else { None };
        let detail = if kind.is_stream() { text("media.name") } else { String::new() };
        let old = self.nodes.get(&id);
        let (mut volume, mut muted) = old.map_or((1.0, false), |n| (n.volume, n.muted));
        let mut levels = old.map_or_else(Vec::new, |n| n.levels.clone());
        for p in info["params"]["Props"].as_array().into_iter().flatten() {
            if let Some(all) = p["channelVolumes"].as_array().filter(|a| !a.is_empty()) {
                // PipeWire keeps the power; a slider goes by its cube root
                levels = all.iter().filter_map(Value::as_f64).map(|v| v.cbrt() as f32).collect();
                volume = levels.iter().copied().fold(0.0, f32::max);
            }
            if let Some(m) = p["mute"].as_bool() {
                muted = m;
            }
        }
        let web = text("application.process.binary") == "WPEWebProcess";
        let mut hints: Vec<String> = if kind.is_stream() { ["application.icon-name", "application.id", "application.process.binary", "application.name", "node.name"].iter().map(|k| text(k)).filter(|v| !v.is_empty()).collect() } else { Vec::new() };
        if web {
            hints = vec!["memrium-web".into()];
        }
        let serial = number(&props["object.serial"]).unwrap_or(u64::from(id));
        let running = info["state"].as_str() == Some("running");
        // what runs now; a sleeping device says only what it can do
        let params = &info["params"];
        let now = params["Format"].get(0).or_else(|| params["EnumFormat"].get(0));
        let one = |v: &Value| if v.is_object() { v["default"].clone() } else { v.clone() };
        let of = |k: &str| now.map_or(Value::Null, |f| one(&f[k]));
        let latency = text("node.latency").split_once('/').and_then(|(a, b)| Some(a.parse::<f32>().ok()? * 1000.0 / b.parse::<f32>().ok().filter(|b| *b > 0.0)?));
        let tech = Tech {
            format: of("format").as_str().unwrap_or("").to_string(),
            rate: number(&of("rate")).unwrap_or(0) as u32,
            channels: number(&of("channels")).or_else(|| number(&props["audio.channels"])).unwrap_or(0) as u32,
            latency,
            card: number(&props["device.id"]).map(|d| d as u32),
            end: number(&props["card.profile.device"]).map(|d| d as u32),
            api: text("client.api"),
            binary: text("application.process.binary"),
            media: text("media.name"),
            pid: number(&props["application.process.id"]).unwrap_or(0) as u32,
            form: text("device.form-factor"),
            icon: text("device.icon-name"),
            virt: props["node.virtual"].as_bool().unwrap_or(false) || props["media.class"].as_str().is_some_and(|c| c.ends_with("/Virtual")) || (!kind.is_stream() && props["device.id"].is_null() && text("api.alsa.path").is_empty() && text("api.bluez5.address").is_empty() && text("alsa.id").is_empty()),
            app_id: first(&["application.id", "pipewire.access.portal.app_id", "pipewire.access.portal.root"]),
        };
        self.nodes.insert(id, Node { id, serial, kind, key: text("node.name"), name, detail, volume, levels, muted, running, web, hints, hdmi, tech });
    }

    /// What a device's card is in use for there ("Headphones"), if the card says.
    pub fn route(&self, n: &Node) -> Option<&str> {
        let card = self.cards.get(&n.tech.card?)?;
        card.routes.iter().find(|r| Some(r.0) == n.tech.end).map(|r| r.1.as_str())
    }

    /// An HDMI or DisplayPort output with no screen on it.
    pub fn unplugged(&self, n: &Node) -> bool {
        n.hdmi.is_some_and(|at| self.empty.contains(&at))
    }

    pub fn is_default(&self, n: &Node) -> bool {
        match n.kind {
            Kind::Sink => n.key == self.default_sink,
            Kind::Source => n.key == self.default_source,
            _ => false,
        }
    }

    /// Who is wired to whom, each pair once. (What a program records off a speaker's own copy is left out.)
    pub fn wires(&self) -> Vec<(u32, u32)> {
        let mut out: Vec<(u32, u32)> = self.links.values().copied().filter(|(a, b)| self.nodes.get(a).is_some_and(|n| n.kind.gives()) && self.nodes.get(b).is_some_and(|n| !n.kind.gives())).collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// The wires of a program channel by channel: (program, device, "FL").
    pub fn channel_wires(&self) -> Vec<(u32, u32, String)> {
        let mut out: Vec<(u32, u32, String)> = self
            .links
            .iter()
            .filter(|(_, (a, b))| self.nodes.get(a).is_some_and(|n| n.kind.gives()) && self.nodes.get(b).is_some_and(|n| !n.kind.gives()))
            .filter_map(|(id, (a, b))| Some((*a, *b, self.ports.get(&self.link_ports.get(id)?.0)?.channel.clone())))
            .collect();
        out.sort();
        out.dedup();
        out
    }

    /// Every wire with the channel at each end: (from, its channel, to, its channel).
    pub fn port_wires(&self) -> Vec<(u32, String, u32, String)> {
        let channel = |port: u32| self.ports.get(&port).map(|p| p.channel.clone());
        let mut out: Vec<(u32, String, u32, String)> = self
            .links
            .iter()
            .filter(|(_, (a, b))| self.nodes.get(a).is_some_and(|n| n.kind.gives()) && self.nodes.get(b).is_some_and(|n| !n.kind.gives()))
            .filter_map(|(id, (a, b))| {
                let ports = self.link_ports.get(id)?;
                Some((*a, channel(ports.0)?, *b, channel(ports.1)?))
            })
            .collect();
        out.sort();
        out.dedup();
        out
    }

    /// The port pairs that wire `from` to `to`, each end all of it or one channel of it.
    fn between(&self, from: u32, from_channel: Option<&str>, to: u32, to_channel: Option<&str>) -> Vec<(u32, u32)> {
        if from_channel.is_none() && to_channel.is_none() {
            return self.pairs(from, to);
        }
        let side = |node: u32, out: bool, only: Option<&str>| self.ports.iter().filter(|(_, p)| p.node == node && p.out == out && !p.monitor && only.is_none_or(|c| p.channel == c)).map(|(id, _)| *id).collect::<Vec<_>>();
        let (outs, ins) = (side(from, true, from_channel), side(to, false, to_channel));
        outs.iter().flat_map(|o| ins.iter().map(move |i| (*o, *i))).collect()
    }

    /// The port pairs that wire `from` to `to`: channel to channel, one channel to all, the rest in order.
    fn pairs(&self, from: u32, to: u32) -> Vec<(u32, u32)> {
        let side = |node: u32, out: bool| self.ports.iter().filter(|(_, p)| p.node == node && p.out == out && !p.monitor).map(|(id, p)| (*id, p.channel.as_str())).collect::<Vec<_>>();
        let (outs, ins) = (side(from, true), side(to, false));
        ins.iter().enumerate().filter_map(|(i, (to_port, channel))| {
            let o = outs.iter().find(|o| o.1 == *channel).or_else(|| if outs.len() == 1 { outs.first() } else { outs.get(i) })?;
            Some((o.0, *to_port))
        }).collect()
    }
}

fn run(program: &str, args: &[String]) {
    let child = Command::new(program).args(args).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn();
    match child {
        Ok(mut c) => {
            let _ = c.wait();
        }
        Err(e) => eprintln!("sound: {program}: {e}"),
    }
}

/// The graph as it is now.
pub fn snapshot() -> Graph {
    let mut g = Graph::default();
    if let Ok(out) = Command::new("pw-dump").stderr(Stdio::null()).output() {
        if let Ok(list) = serde_json::from_slice(&out.stdout) {
            g.apply(&list);
        }
    }
    g
}

/// Calls `told` with the graph now and after every change, until it answers false. Blocks: give it a thread.
pub fn watch(mut told: impl FnMut(&Graph) -> bool) -> std::io::Result<()> {
    let mut child = Command::new("pw-dump").arg("--monitor").stdout(Stdio::piped()).stderr(Stdio::null()).spawn()?;
    let out = BufReader::new(child.stdout.take().expect("piped"));
    let mut g = Graph::default();
    for list in serde_json::Deserializer::from_reader(out).into_iter::<Value>() {
        let Ok(list) = list else { break };
        g.apply(&list);
        if !told(&g) {
            break;
        }
    }
    let _ = child.kill();
    let _ = child.wait();
    Ok(())
}

pub fn set_volume(node: u32, volume: f32) {
    run("wpctl", &["set-volume".into(), node.to_string(), format!("{:.3}", volume.clamp(0.0, 1.5))]);
}

pub fn set_mute(node: u32, muted: bool) {
    run("wpctl", &["set-mute".into(), node.to_string(), u8::from(muted).to_string()]);
}

pub fn set_default(node: u32) {
    run("wpctl", &["set-default".into(), node.to_string()]);
}

/// Sends a program's sound to `device` (or has it listen to it), and nowhere else.
pub fn move_stream(g: &Graph, stream: u32, device: u32) {
    let Some(serial) = g.nodes.get(&device).map(|n| n.serial) else { return };
    run("pw-metadata", &["-n".into(), "default".into(), stream.to_string(), "target.object".into(), serial.to_string(), "Spa:Id".into()]);
}

/// One more wire, beside those there are.
pub fn connect(g: &Graph, from: u32, to: u32) {
    for (a, b) in g.pairs(from, to) {
        run("pw-link", &[a.to_string(), b.to_string()]);
    }
}

pub fn disconnect(g: &Graph, from: u32, to: u32) {
    for (id, _) in g.links.iter().filter(|(_, ends)| **ends == (from, to)) {
        run("pw-link", &["-d".into(), id.to_string()]);
    }
}

/// The loudness of the two channels of a stereo program or device by themselves.
pub fn set_channels(node: u32, left: f32, right: f32) {
    // PipeWire keeps the power, the cube of what a slider shows
    let power = |v: f32| v.clamp(0.0, 1.5).powi(3);
    run("pw-cli", &["set-param".into(), node.to_string(), "Props".into(), format!("{{ channelVolumes: [ {:.6}, {:.6} ] }}", power(left), power(right))]);
}

/// Wires one channel ("FL", "FR") of a program to the same channel of `device`; unless `also`, away from where it was.
pub fn move_channel(g: &Graph, stream: u32, channel: &str, device: u32, also: bool) {
    let Some(out) = g.ports.iter().find(|(_, p)| p.node == stream && p.out && !p.monitor && p.channel == channel).map(|p| *p.0) else { return };
    let ins: Vec<(u32, &str)> = g.ports.iter().filter(|(_, p)| p.node == device && !p.out && !p.monitor).map(|(id, p)| (*id, p.channel.as_str())).collect();
    let Some(to) = ins.iter().find(|i| i.1 == channel).or_else(|| ins.first()).map(|i| i.0) else { return };
    if !also {
        for (id, _) in g.link_ports.iter().filter(|(id, ends)| ends.0 == out && ends.1 != to && g.links.get(id).is_some_and(|l| g.nodes.contains_key(&l.1))) {
            run("pw-link", &["-d".into(), id.to_string()]);
        }
    }
    run("pw-link", &[out.to_string(), to.to_string()]);
}

/// Takes one channel of a program off `device`.
pub fn cut_channel(g: &Graph, stream: u32, channel: &str, device: u32) {
    for (id, ends) in g.link_ports.iter().filter(|(id, _)| g.links.get(id) == Some(&(stream, device))) {
        if g.ports.get(&ends.0).is_some_and(|p| p.channel == channel) {
            run("pw-link", &["-d".into(), id.to_string()]);
        }
    }
}

/// One more wire between two ends, each all of a node or one channel of it.
pub fn link(g: &Graph, from: u32, from_channel: Option<&str>, to: u32, to_channel: Option<&str>) {
    for (a, b) in g.between(from, from_channel, to, to_channel) {
        run("pw-link", &[a.to_string(), b.to_string()]);
    }
}

/// Takes such a wire away.
pub fn unlink(g: &Graph, from: u32, from_channel: Option<&str>, to: u32, to_channel: Option<&str>) {
    let ends: Vec<u32> = g.ports.iter().filter(|(_, p)| (p.node == from && p.out && from_channel.is_none_or(|c| p.channel == c)) || (p.node == to && !p.out && to_channel.is_none_or(|c| p.channel == c))).map(|(id, _)| *id).collect();
    for (id, (o, i)) in &g.link_ports {
        if g.links.get(id) == Some(&(from, to)) && ends.contains(o) && ends.contains(i) {
            run("pw-link", &["-d".into(), id.to_string()]);
        }
    }
}

/// Puts a program whose channels went different ways back on one `device`.
pub fn join(g: &Graph, stream: u32, device: u32) {
    for (_, to) in g.wires().into_iter().filter(|w| w.0 == stream && w.1 != device) {
        disconnect(g, stream, to);
    }
    connect(g, stream, device);
}

/// A page of Memrium Web that makes sound: its sandbox hides which stream is whose, so the browser writes down its
/// sounding tabs in the order they began, and streams are matched to them in the order they appeared.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WebTab {
    pub tab: u32,
    pub title: String,
    /// where the browser keeps the site's icon (empty: it has none)
    #[serde(default)]
    pub icon: String,
}

#[derive(Default, Serialize, Deserialize)]
struct WebTabs {
    browser: u32,
    tabs: Vec<WebTab>,
}

fn web_file() -> Option<std::path::PathBuf> {
    Some(std::path::PathBuf::from(std::env::var_os("XDG_RUNTIME_DIR")?).join("memrium-web-audio.json"))
}

/// The browser says which of its tabs sound.
pub fn tell_web_tabs(tabs: &[WebTab]) {
    let all = WebTabs { browser: std::process::id(), tabs: tabs.to_vec() };
    if let (Some(path), Ok(text)) = (web_file(), serde_json::to_string(&all)) {
        let _ = std::fs::write(path, text);
    }
}

pub fn web_tabs() -> Vec<WebTab> {
    let read = web_file().and_then(|p| std::fs::read_to_string(p).ok()).and_then(|t| serde_json::from_str::<WebTabs>(&t).ok()).unwrap_or_default();
    // (a browser that is gone left its list behind)
    if std::path::Path::new(&format!("/proc/{}", read.browser)).exists() {
        read.tabs
    } else {
        Vec::new()
    }
}

/// Which stream is which tab: with one sounding tab every stream of the browser is its (a page may have several);
/// else the newest streams go with the newest of the tabs.
pub fn match_web(g: &Graph, tabs: &[WebTab]) -> BTreeMap<u32, WebTab> {
    let mut streams: Vec<&Node> = g.nodes.values().filter(|n| n.web && n.kind == Kind::Playing).collect();
    streams.sort_by_key(|n| n.serial);
    if let [one] = tabs {
        return streams.iter().map(|n| (n.id, one.clone())).collect();
    }
    streams.iter().rev().zip(tabs.iter().rev()).map(|(n, t)| (n.id, t.clone())).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn node(id: u32, class: &str, name: &str, extra: Value) -> Value {
        let mut props = json!({"media.class": class, "node.name": name, "object.serial": id + 100});
        props.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        json!({"id": id, "type": "PipeWire:Interface:Node", "info": {"state": "running", "props": props, "params": {"Props": [{"channelVolumes": [0.125, 0.125], "mute": false}]}}})
    }

    fn port(id: u32, node: u32, dir: &str, ch: &str) -> Value {
        json!({"id": id, "type": "PipeWire:Interface:Port", "info": {"direction": dir, "props": {"node.id": node, "audio.channel": ch}}})
    }

    #[test]
    fn a_dump_becomes_a_graph() {
        let mut g = Graph::default();
        g.apply(&json!([
            node(1, "Stream/Output/Audio", "WebKit", json!({"application.name": "WebKit", "application.process.binary": "WPEWebProcess"})),
            node(2, "Audio/Sink", "speakers", json!({"node.description": "Speakers"})),
            node(3, "Stream/Input/Audio", "loop", json!({"node.link-group": "x"})),
            port(10, 1, "output", "MONO"), port(11, 2, "input", "FL"), port(12, 2, "input", "FR"),
            {"id": 20, "type": "PipeWire:Interface:Link", "info": {"output-node-id": 1, "input-node-id": 2}},
            {"id": 30, "type": "PipeWire:Interface:Metadata", "metadata": [{"key": "default.audio.sink", "value": {"name": "speakers"}}]},
        ]));
        assert_eq!(g.nodes.len(), 2);
        assert_eq!(g.nodes[&1].volume, 0.5);
        assert!(g.is_default(&g.nodes[&2]) && g.nodes[&1].web);
        assert_eq!(g.wires(), [(1, 2)]);
        assert_eq!(g.pairs(1, 2), [(10, 11), (10, 12)]);
        let tabs = [WebTab { tab: 5, title: "old".into(), icon: String::new() }, WebTab { tab: 6, title: "new".into(), icon: String::new() }];
        assert_eq!(match_web(&g, &tabs)[&1].tab, 6);
        g.apply(&json!([
            node(4, "Audio/Sink", "card.pro-output-7", json!({"node.description": "Built-in Audio Pro 7", "alsa.id": "HDMI 1", "device.id": 64})),
            {"id": 64, "type": "PipeWire:Interface:Device", "info": {"params": {"EnumRoute": [{"name": "hdmi-output-1", "available": "no"}]}}},
        ]));
        assert!(g.nodes[&4].name == "HDMI / DisplayPort 2" && g.unplugged(&g.nodes[&4]) && !g.unplugged(&g.nodes[&2]));
        g.apply(&json!([{"id": 4, "info": null}]));
        let mut usb = node(5, "Audio/Sink", "usb", json!({"device.id": 70, "card.profile.device": 3, "node.latency": "480/48000"}));
        usb["info"]["params"]["EnumFormat"] = json!([{"format": {"default": "S24LE"}, "rate": 48000, "channels": 2}]);
        g.apply(&json!([usb, {"id": 70, "type": "PipeWire:Interface:Device", "info": {"props": {"device.bus": "usb"}, "params": {"Route": [{"device": 3, "description": "Headphones"}]}}}]));
        let n = &g.nodes[&5];
        assert_eq!((n.tech.format.as_str(), n.tech.rate, n.tech.latency, g.route(n)), ("S24LE", 48000, Some(10.0), Some("Headphones")));
        g.apply(&json!([{"id": 5, "info": null}]));
        g.apply(&json!([{"id": 20, "info": null}, {"id": 1, "info": null}]));
        assert!(g.wires().is_empty() && g.nodes.len() == 1);
    }
}


/// A short test sound, a note in the left speaker and then a higher one in the right, played at `device` only.
pub fn test_tone(g: &Graph, device: u32) {
    let Some(serial) = g.nodes.get(&device).map(|n| n.serial) else { return };
    let rate = 48_000u32;
    let mut pcm: Vec<i16> = Vec::new();
    for (left, hz) in [(true, 523.25f32), (false, 659.25f32)] {
        let n = (rate as f32 * 0.45) as usize;
        for i in 0..n {
            let t = i as f32 / rate as f32;
            let fade = (i.min(n - i) as f32 / (rate as f32 * 0.03)).min(1.0);
            let v = ((t * hz * std::f32::consts::TAU).sin() * 0.28 * fade * f32::from(i16::MAX)) as i16;
            pcm.extend(if left { [v, 0] } else { [0, v] });
        }
    }
    let mut wav = Vec::new();
    let bytes = (pcm.len() * 2) as u32;
    wav.extend(b"RIFF");
    wav.extend((36 + bytes).to_le_bytes());
    wav.extend(b"WAVEfmt ");
    wav.extend(16u32.to_le_bytes());
    wav.extend(1u16.to_le_bytes());
    wav.extend(2u16.to_le_bytes());
    wav.extend(rate.to_le_bytes());
    wav.extend((rate * 4).to_le_bytes());
    wav.extend(4u16.to_le_bytes());
    wav.extend(16u16.to_le_bytes());
    wav.extend(b"data");
    wav.extend(bytes.to_le_bytes());
    for v in pcm {
        wav.extend(v.to_le_bytes());
    }
    let dir = std::env::var_os("XDG_CACHE_HOME").map(std::path::PathBuf::from).or_else(|| std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".cache"))).unwrap_or_else(std::env::temp_dir).join("memrium");
    let _ = std::fs::create_dir_all(&dir);
    let file = dir.join("mixer-test.wav");
    if std::fs::write(&file, wav).is_ok() {
        run("pw-play", &["--target".into(), serial.to_string(), file.to_string_lossy().into_owned()]);
    }
}
