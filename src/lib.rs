//! Memrium core: what programs share with the shell, without the shell.
//!
//! A program that needs to know the installed apps, open a file with the right program, make a thumbnail, read an
//! archive or an icon document links this crate, not `memrium-de`: nothing here needs a Wayland server, the compositor's
//! state or its renderer. The shell re-exports these modules (`memrium_de::apps` is `memrium_core::apps`). The rule, and
//! the map of the rest: docs/ARCHITECTURE.md.

// (the engine of the editor, a crate of its own: crates/sommerso-engine)
pub use sommerso_engine::{appleicon, colour, solid, sommerso, svgedit};

pub mod apprules;
pub mod apps;
pub mod appscope;
pub mod archive;
pub mod disks;
pub mod files;
pub mod fsops;
pub mod gpu;
pub mod icondoc;
pub mod iconrender;
pub mod launcher_entry;
pub mod menu;
pub mod mimeapps;
pub mod notes;
pub mod remind;
pub mod recent;
pub mod softapps;
pub mod sound;
pub mod speech;
pub mod sysmon;
pub mod thumbcache;
pub mod thumbs;
pub mod userdirs;
pub mod video;
pub mod wallpapers;
pub mod webtabs;
pub mod plugins;
