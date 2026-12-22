//! The folders the user chose for Documents, Downloads, Pictures and the rest, as the freedesktop *XDG user directories*
//! have them: `~/.config/user-dirs.dirs` (`XDG_DOWNLOAD_DIR="$HOME/Загрузки"`). A program that wants "the downloads
//! folder" asks here instead of writing `~/Downloads`, so it lands where the user keeps it and is named as they named it.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// The well-known folders (the order is the sidebar's).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Dir {
    Desktop,
    Documents,
    Download,
    Pictures,
    Music,
    Videos,
    PublicShare,
    Templates,
}

impl Dir {
    pub const ALL: [Dir; 8] = [Dir::Desktop, Dir::Documents, Dir::Download, Dir::Pictures, Dir::Music, Dir::Videos, Dir::PublicShare, Dir::Templates];

    fn key(self) -> &'static str {
        match self {
            Dir::Desktop => "XDG_DESKTOP_DIR",
            Dir::Documents => "XDG_DOCUMENTS_DIR",
            Dir::Download => "XDG_DOWNLOAD_DIR",
            Dir::Pictures => "XDG_PICTURES_DIR",
            Dir::Music => "XDG_MUSIC_DIR",
            Dir::Videos => "XDG_VIDEOS_DIR",
            Dir::PublicShare => "XDG_PUBLICSHARE_DIR",
            Dir::Templates => "XDG_TEMPLATES_DIR",
        }
    }

    /// The name used when nothing is configured (`~/Downloads`).
    pub fn default_name(self) -> &'static str {
        match self {
            Dir::Desktop => "Desktop",
            Dir::Documents => "Documents",
            Dir::Download => "Downloads",
            Dir::Pictures => "Pictures",
            Dir::Music => "Music",
            Dir::Videos => "Videos",
            Dir::PublicShare => "Public",
            Dir::Templates => "Templates",
        }
    }

    /// The icon-theme name of the folder.
    pub fn icon_name(self) -> &'static str {
        match self {
            Dir::Desktop => "user-desktop",
            Dir::Documents => "folder-documents",
            Dir::Download => "folder-download",
            Dir::Pictures => "folder-pictures",
            Dir::Music => "folder-music",
            Dir::Videos => "folder-videos",
            Dir::PublicShare => "folder-publicshare",
            Dir::Templates => "folder-templates",
        }
    }
}

/// What a `user-dirs.dirs` text says: the configured folder of each kind that has one. A line that names the home
/// folder itself turns that folder off, as the specification says; `$HOME` and `~` are filled in.
pub fn parse(text: &str, home: &Path) -> Vec<(Dir, PathBuf)> {
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        let Some((key, value)) = line.split_once('=') else { continue };
        let Some(dir) = Dir::ALL.into_iter().find(|d| d.key() == key.trim()) else { continue };
        let value = value.trim().trim_matches('"');
        let value = value.replace("\\\"", "\"").replace("\\\\", "\\");
        let path = if let Some(rest) = value.strip_prefix("$HOME") {
            home.join(rest.trim_start_matches('/'))
        } else if let Some(rest) = value.strip_prefix("~/") {
            home.join(rest)
        } else if value.starts_with('/') {
            PathBuf::from(&value)
        } else {
            continue;
        };
        if path == home || value.is_empty() {
            continue;
        }
        out.push((dir, path));
    }
    out
}

fn config_home(home: &Path) -> PathBuf {
    std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from).filter(|p| p.is_absolute()).unwrap_or_else(|| home.join(".config"))
}

fn table() -> &'static Vec<(Dir, PathBuf)> {
    static T: OnceLock<Vec<(Dir, PathBuf)>> = OnceLock::new();
    T.get_or_init(|| {
        let home = crate::fsops::home();
        std::fs::read_to_string(config_home(&home).join("user-dirs.dirs")).map(|t| parse(&t, &home)).unwrap_or_default()
    })
}

/// Where the user keeps this kind of file: the configured folder, else `~/<default name>`.
pub fn path(d: Dir) -> PathBuf {
    table().iter().find(|(k, _)| *k == d).map(|(_, p)| p.clone()).unwrap_or_else(|| crate::fsops::home().join(d.default_name()))
}

/// The kind of well-known folder `p` is (the folder itself, not something inside it).
pub fn kind_of(p: &Path) -> Option<Dir> {
    Dir::ALL.into_iter().find(|d| path(*d) == p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_users_own_folders_are_read_from_the_file() {
        let home = Path::new("/home/ann");
        let text = "# comment\nXDG_DOWNLOAD_DIR=\"$HOME/Завантаження\"\nXDG_DOCUMENTS_DIR=\"/data/docs\"\nXDG_MUSIC_DIR=\"$HOME/\"\nXDG_VIDEOS_DIR=\"relative\"\nXDG_PICTURES_DIR=\"$HOME/Фото\"\n";
        let got = parse(text, home);
        assert!(got.contains(&(Dir::Download, PathBuf::from("/home/ann/Завантаження"))));
        assert!(got.contains(&(Dir::Documents, PathBuf::from("/data/docs"))));
        assert!(got.contains(&(Dir::Pictures, PathBuf::from("/home/ann/Фото"))));
        // the home folder itself means "off"; a relative path is no path
        assert!(!got.iter().any(|(d, _)| matches!(d, Dir::Music | Dir::Videos)));
    }
}
