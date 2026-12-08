//! A systemd scope of its own for every program the desktop starts, so that hibernation can give its memory back.
//!
//! It has to be made at the start: memory stays charged to the cgroup it was taken in, so moving a running program into a
//! new one afterwards lets it be frozen but not pushed out to swap.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const CGROUPS: &str = "/sys/fs/cgroup";

/// The cgroup (v2) of a process, as a directory.
pub fn cgroup_of(pid: u32) -> Option<PathBuf> {
    let text = std::fs::read_to_string(format!("/proc/{pid}/cgroup")).ok()?;
    let path = text.lines().find_map(|l| l.strip_prefix("0::"))?;
    Some(Path::new(CGROUPS).join(path.trim_start_matches('/')))
}

/// Ask the user's systemd for a scope holding `pids`, and wait until they are in it. It also moves processes of the login
/// session's own scope, which a plain write to `cgroup.procs` may not.
pub fn start(unit: &str, pids: &[u32]) -> Result<PathBuf, String> {
    let alive: Vec<u32> = pids.iter().copied().filter(|p| Path::new(&format!("/proc/{p}")).exists()).collect();
    let Some(&first) = alive.first() else { return Err("its processes are gone".into()) };
    let mut cmd = std::process::Command::new("busctl");
    cmd.args(["--user", "--timeout=5", "call", "org.freedesktop.systemd1", "/org/freedesktop/systemd1", "org.freedesktop.systemd1.Manager", "StartTransientUnit", "ssa(sv)a(sa(sv))"]);
    cmd.args([unit, "fail", "3", "PIDs", "au", &alive.len().to_string()]).args(alive.iter().map(u32::to_string));
    cmd.args(["MemoryAccounting", "b", "true", "CollectMode", "s", "inactive-or-failed", "0"]);
    let out = cmd.output().map_err(|e| format!("busctl: {e}"))?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
    }
    let until = Instant::now() + Duration::from_secs(3);
    while Instant::now() < until {
        if let Some(cg) = cgroup_of(first).filter(|c| c.file_name().is_some_and(|n| n == unit)) {
            return Ok(cg);
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    Err("systemd did not move the processes".into())
}

/// `app-memrium-<id>-<pid>.scope`, the id escaped the way systemd (and the portal, which reads it back) expects.
fn unit_name(app_id: &str, pid: u32) -> String {
    let mut id = String::new();
    for b in app_id.trim_end_matches(".desktop").bytes().take(120) {
        if b.is_ascii_alphanumeric() || b == b'.' || b == b'_' {
            id.push(b as char);
        } else {
            id.push_str(&format!("\\x{b:02x}"));
        }
    }
    format!("app-memrium-{id}-{pid}.scope")
}

/// Put a program that was just started into its scope, in the background, and let it go on (`gate`, its stdin, is closed
/// then): all of its memory is taken there, and what it starts is born there. Without systemd it just goes on.
pub fn adopt(pid: u32, app_id: &str, gate: std::process::ChildStdin) {
    let unit = unit_name(app_id, pid);
    std::thread::spawn(move || {
        if let Err(e) = start(&unit, &[pid]) {
            eprintln!("scope: {unit}: {e}");
        }
        drop(gate);
    });
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_dash_in_an_id_does_not_split_the_unit_name() {
        assert_eq!(super::unit_name("org.kde.kate-x.desktop", 7), "app-memrium-org.kde.kate\\x2dx-7.scope");
    }
}
