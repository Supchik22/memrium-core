//! The drives of the machine as UDisks tells of them: health (SMART, which needs no password to read), a drive's own
//! self-test and the check of a file system that is not mounted. Memrium Monitor shows it; the shell watches it and
//! says when something goes wrong.

use std::collections::HashMap;
use zbus::blocking::{Connection, Proxy};
use zbus::zvariant::{ObjectPath, OwnedObjectPath, OwnedValue, Value};

const UDISKS: &str = "org.freedesktop.UDisks2";
const DRIVE: &str = "org.freedesktop.UDisks2.Drive";
const NVME: &str = "org.freedesktop.UDisks2.NVMe.Controller";
const ATA: &str = "org.freedesktop.UDisks2.Drive.Ata";
const BLOCK: &str = "org.freedesktop.UDisks2.Block";
const FILESYSTEM: &str = "org.freedesktop.UDisks2.Filesystem";
const PARTITION: &str = "org.freedesktop.UDisks2.Partition";
const MANAGER: &str = "org.freedesktop.UDisks2.Manager";

type Props = HashMap<String, OwnedValue>;
type Objects = HashMap<OwnedObjectPath, HashMap<String, Props>>;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Health {
    pub nvme: bool,
    pub celsius: Option<f32>,
    /// the temperature the drive itself calls too high
    pub hot_at: Option<f32>,
    pub hours: u64,
    /// how much of its rated life is used up, % (may pass 100)
    pub worn: Option<u8>,
    /// spare blocks left, %, and the share under which the drive calls it too few
    pub spare: Option<(u8, u8)>,
    pub media_errors: Option<u64>,
    pub bad_sectors: Option<i64>,
    pub written: Option<u64>,
    pub unsafe_shutdowns: Option<u64>,
    /// the drive's own critical warnings
    pub warnings: Vec<String>,
    /// an ATA drive that says it is about to fail
    pub failing: bool,
    /// how the last self-test went ("success", "inprogress", ... ; empty: none)
    pub test: String,
    /// % of a running self-test still to go
    pub test_left: i32,
}

#[derive(Clone, Debug, Default)]
pub struct Part {
    pub path: String,
    pub device: String,
    pub label: String,
    pub fs: String,
    pub size: u64,
    pub mounted: Vec<String>,
    pub removable: bool,
    /// why it cannot be checked at all (a missing tool), if it cannot
    pub no_check: Option<String>,
}

impl Part {
    /// A check needs the file system unmounted; a removable one is unmounted for it and mounted again.
    pub fn can_check_now(&self) -> bool {
        self.no_check.is_none() && (self.mounted.is_empty() || self.removable)
    }
}

#[derive(Clone, Debug, Default)]
pub struct Disk {
    pub path: String,
    pub name: String,
    pub serial: String,
    pub size: u64,
    pub removable: bool,
    /// None: the drive tells nothing of itself (most USB sticks)
    pub health: Option<Health>,
    pub parts: Vec<Part>,
}

/// Something wrong with a drive. `key` stays the same while it is the same trouble.
#[derive(Clone, Debug, PartialEq)]
pub struct Problem {
    pub key: String,
    pub text: String,
    /// the data is at risk (else: keep an eye on it)
    pub grave: bool,
}

pub fn problems(h: &Health) -> Vec<Problem> {
    let mut out = Vec::new();
    let mut add = |key: String, text: String, grave| out.push(Problem { key, text, grave });
    if h.failing {
        add("failing".into(), "The drive says it is about to fail".into(), true);
    }
    for w in &h.warnings {
        add(format!("warning:{w}"), format!("The drive warns: {}", w.replace('_', " ")), true);
    }
    if let Some(n) = h.media_errors.filter(|n| *n > 0) {
        add(format!("media:{n}"), format!("{n} media errors: some data could not be read or written"), true);
    }
    if let Some(n) = h.bad_sectors.filter(|n| *n > 0) {
        add(format!("sectors:{n}"), format!("{n} bad sectors"), true);
    }
    if h.spare.is_some_and(|(left, least)| left < least) {
        add("spare".into(), "Spare blocks are running out".into(), true);
    }
    if h.test.starts_with("error") || h.test.contains("fail") || h.test.contains("fatal") {
        add("test".into(), "The last self-test failed".into(), true);
    }
    if h.worn.is_some_and(|p| p >= 90) {
        add("worn".into(), "The rated life is almost used up".into(), false);
    }
    if let (Some(t), Some(hot)) = (h.celsius, h.hot_at) {
        if t >= hot {
            add("hot".into(), format!("Too hot: {t:.0} °C"), false);
        }
    }
    out
}

fn text(p: &Props, name: &str) -> String {
    p.get(name).and_then(|v| v.downcast_ref::<&str>().ok().map(str::to_string)).unwrap_or_default()
}

fn flag(p: &Props, name: &str) -> bool {
    p.get(name).and_then(|v| v.downcast_ref::<bool>().ok()).unwrap_or(false)
}

/// Any whole number, whatever its width.
fn number(p: &Props, name: &str) -> Option<i64> {
    let v: &Value = p.get(name)?;
    match v {
        Value::U8(n) => Some(*n as i64),
        Value::U16(n) => Some(*n as i64),
        Value::I32(n) => Some(*n as i64),
        Value::U32(n) => Some(*n as i64),
        Value::I64(n) => Some(*n),
        Value::U64(n) => Some((*n).min(i64::MAX as u64) as i64),
        Value::F64(n) => Some(*n as i64),
        _ => None,
    }
}

fn celsius(kelvin: Option<i64>) -> Option<f32> {
    kelvin.filter(|k| *k > 0).map(|k| k as f32 - 273.15)
}

/// A path as UDisks writes it: bytes ending in a zero.
fn c_path(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes.strip_suffix(&[0]).unwrap_or(bytes)).into_owned()
}

fn proxy<'a>(conn: &Connection, path: &'a str, interface: &'a str) -> zbus::Result<Proxy<'a>> {
    Proxy::new(conn, UDISKS, path, interface)
}

fn nvme_health(conn: &Connection, path: &str, p: &Props) -> Health {
    let more: Props = proxy(conn, path, NVME).and_then(|x| x.call("SmartGetAttributes", &(HashMap::<&str, Value>::new(),))).unwrap_or_default();
    Health {
        nvme: true,
        celsius: celsius(number(p, "SmartTemperature")),
        hot_at: celsius(number(&more, "wctemp")),
        hours: number(p, "SmartPowerOnHours").unwrap_or(0).max(0) as u64,
        worn: number(&more, "percent_used").map(|n| n.clamp(0, 255) as u8),
        spare: number(&more, "avail_spare").zip(number(&more, "spare_thresh")).map(|(a, b)| (a as u8, b as u8)),
        media_errors: number(&more, "media_errors").map(|n| n as u64),
        written: number(&more, "total_data_written").map(|n| n as u64),
        unsafe_shutdowns: number(&more, "unsafe_shutdowns").map(|n| n as u64),
        warnings: p.get("SmartCriticalWarning").and_then(|v| v.try_clone().ok()).and_then(|v| Vec::<String>::try_from(v).ok()).unwrap_or_default(),
        test: text(p, "SmartSelftestStatus"),
        test_left: number(p, "SmartSelftestPercentRemaining").unwrap_or(-1) as i32,
        ..Health::default()
    }
}

fn ata_health(p: &Props) -> Option<Health> {
    // never read yet: nothing to say
    if !flag(p, "SmartSupported") || number(p, "SmartUpdated").unwrap_or(0) == 0 {
        return None;
    }
    Some(Health {
        celsius: celsius(number(p, "SmartTemperature")),
        hours: (number(p, "SmartPowerOnSeconds").unwrap_or(0).max(0) / 3600) as u64,
        bad_sectors: number(p, "SmartNumBadSectors").filter(|n| *n >= 0),
        failing: flag(p, "SmartFailing"),
        test: text(p, "SmartSelftestStatus"),
        test_left: number(p, "SmartSelftestPercentRemaining").unwrap_or(-1) as i32,
        ..Health::default()
    })
}

/// Every drive with its file systems.
pub fn read() -> Result<Vec<Disk>, String> {
    let err = |e: zbus::Error| format!("UDisks does not answer: {e}");
    let conn = Connection::system().map_err(err)?;
    let objects: Objects = Proxy::new(&conn, UDISKS, "/org/freedesktop/UDisks2", "org.freedesktop.DBus.ObjectManager").and_then(|p| p.call("GetManagedObjects", &())).map_err(err)?;
    let manager = proxy(&conn, "/org/freedesktop/UDisks2/Manager", MANAGER).map_err(err)?;
    let mut checkable: HashMap<String, Option<String>> = HashMap::new();
    let mut disks: Vec<Disk> = Vec::new();
    for (path, faces) in &objects {
        let Some(d) = faces.get(DRIVE) else { continue };
        let health = match (faces.get(NVME), faces.get(ATA)) {
            (Some(p), _) => Some(nvme_health(&conn, path.as_str(), p)),
            (None, Some(p)) => ata_health(p),
            _ => None,
        };
        let name = format!("{} {}", text(d, "Vendor"), text(d, "Model")).trim().to_string();
        disks.push(Disk { path: path.to_string(), name, serial: text(d, "Serial"), size: number(d, "Size").unwrap_or(0).max(0) as u64, removable: flag(d, "Removable") || flag(d, "MediaRemovable") || text(d, "ConnectionBus") == "usb", health, parts: Vec::new() });
    }
    for (path, faces) in &objects {
        let Some(b) = faces.get(BLOCK) else { continue };
        let drive = b.get("Drive").and_then(|v| v.downcast_ref::<ObjectPath>().ok().map(|p| p.to_string())).unwrap_or_default();
        let Some(disk) = disks.iter_mut().find(|d| d.path == drive) else { continue };
        let size = number(b, "Size").unwrap_or(0).max(0) as u64;
        if !faces.contains_key(PARTITION) {
            disk.size = disk.size.max(size);
        }
        let Some(f) = faces.get(FILESYSTEM) else { continue };
        if flag(b, "HintIgnore") {
            continue;
        }
        let fs = text(b, "IdType");
        let no_check = checkable
            .entry(fs.clone())
            .or_insert_with(|| match manager.call::<_, _, (bool, String)>("CanCheck", &(fs.as_str(),)) {
                Ok((true, _)) => None,
                Ok((false, tool)) => Some(format!("needs {tool}")),
                Err(_) => Some("cannot be checked".into()),
            })
            .clone();
        let bytes = |v: Option<&OwnedValue>| v.and_then(|v| v.try_clone().ok());
        let device = bytes(b.get("PreferredDevice")).and_then(|v| Vec::<u8>::try_from(v).ok()).map(|v| c_path(&v)).unwrap_or_default();
        let mounted = bytes(f.get("MountPoints")).and_then(|v| Vec::<Vec<u8>>::try_from(v).ok()).unwrap_or_default().iter().map(|v| c_path(v)).collect::<Vec<_>>();
        // only what the system does not hold is unmounted for a check
        let removable = disk.removable && !flag(b, "HintSystem");
        disk.parts.push(Part { path: path.to_string(), device, label: text(b, "IdLabel"), fs, size, mounted, removable, no_check });
    }
    for d in &mut disks {
        d.parts.sort_by(|a, b| a.device.cmp(&b.device));
    }
    disks.sort_by(|a, b| (a.removable, &a.name).cmp(&(b.removable, &b.name)));
    Ok(disks)
}

fn options() -> HashMap<&'static str, Value<'static>> {
    HashMap::new()
}

/// Start the drive's short self-test (a couple of minutes; it works on meanwhile). May ask for a password.
pub fn self_test(disk: &str, nvme: bool) -> Result<(), String> {
    let conn = Connection::system().map_err(|e| e.to_string())?;
    proxy(&conn, disk, if nvme { NVME } else { ATA }).and_then(|p| p.call::<_, _, ()>("SmartSelftestStart", &("short", options()))).map_err(|e| e.to_string())
}

/// Check a file system, changing nothing: `Ok(true)` it is sound. Takes minutes on a large one; may ask for a password.
pub fn check(part: &Part) -> Result<bool, String> {
    let conn = Connection::system().map_err(|e| e.to_string())?;
    let fs = proxy(&conn, &part.path, FILESYSTEM).map_err(|e| e.to_string())?;
    let again = !part.mounted.is_empty();
    if again {
        fs.call::<_, _, ()>("Unmount", &(options(),)).map_err(|e| format!("It is in use: {e}"))?;
    }
    let sound = fs.call::<_, _, bool>("Check", &(options(),)).map_err(|e| e.to_string());
    if again {
        let back = fs.call::<_, _, String>("Mount", &(options(),));
        if let (Ok(_), Err(e)) = (&sound, back) {
            return Err(format!("Checked, but not mounted again: {e}"));
        }
    }
    sound
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sound_drive_has_nothing_to_report() {
        let h = Health { celsius: Some(36.0), hot_at: Some(75.0), worn: Some(9), spare: Some((100, 10)), media_errors: Some(0), unsafe_shutdowns: Some(91), test: "success".into(), ..Health::default() };
        assert!(problems(&h).is_empty(), "{:?}", problems(&h));
    }

    #[test]
    fn trouble_is_named_and_new_errors_are_new_trouble() {
        let mut h = Health { media_errors: Some(2), worn: Some(95), test: "known_seg_fail".into(), ..Health::default() };
        let keys: Vec<String> = problems(&h).into_iter().map(|p| p.key).collect();
        assert_eq!(keys, ["media:2", "test", "worn"]);
        h.media_errors = Some(3);
        assert_eq!(problems(&h)[0].key, "media:3");
    }

    #[test]
    fn udisks_paths_lose_their_zero() {
        assert_eq!(c_path(b"/boot\0"), "/boot");
    }
}
