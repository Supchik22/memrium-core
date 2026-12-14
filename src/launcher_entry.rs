//! What a program shows on its icon in a dock: the `com.canonical.Unity.LauncherEntry` signal, which Plasma, the
//! Memrium Dock and others listen for. Firefox, Telegram and more say it too.

use std::collections::HashMap;
use std::sync::mpsc::{channel, Sender};
use std::sync::OnceLock;
use zbus::zvariant::Value;

pub const INTERFACE: &str = "com.canonical.Unity.LauncherEntry";

/// Says what the icon of `app` (its desktop entry, without `.desktop`) shows: how far something is (0..1) and a count.
/// Returns at once; a thread of its own talks to the bus.
pub fn tell(app: &str, progress: Option<f32>, count: u32) {
    static SAY: OnceLock<Sender<(String, Option<f32>, u32)>> = OnceLock::new();
    let say = SAY.get_or_init(|| {
        let (say, said) = channel::<(String, Option<f32>, u32)>();
        std::thread::spawn(move || {
            let Ok(bus) = zbus::blocking::Connection::session() else { return };
            for (app, progress, count) in said {
                let mut what: HashMap<&str, Value> = HashMap::new();
                what.insert("progress", Value::from(f64::from(progress.unwrap_or(0.0))));
                what.insert("progress-visible", Value::from(progress.is_some()));
                what.insert("count", Value::from(i64::from(count)));
                what.insert("count-visible", Value::from(count > 0));
                if let Err(e) = bus.emit_signal(None::<&str>, "/com/memrium/launcherentry", INTERFACE, "Update", &(format!("application://{app}.desktop"), what)) {
                    eprintln!("the Dock was not told: {e}");
                }
            }
        });
        say
    });
    let _ = say.send((app.to_string(), progress, count));
}
