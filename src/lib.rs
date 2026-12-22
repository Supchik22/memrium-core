//! Memrium core: what programs share with the shell, without the shell.
//!
//! A program that needs to know the installed apps, open a file with the right program, make a thumbnail, read an
//! archive or an icon document links this crate, not `memrium-de`: nothing here needs a Wayland server, the compositor's
//! state or its renderer. The shell re-exports these modules (`memrium_de::apps` is `memrium_core::apps`). The rule, and
//! the map of the rest: docs/ARCHITECTURE.md.

pub mod appleicon;
pub mod apprules;
pub mod apps;
pub mod appscope;
pub mod archive;
pub mod colour;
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
pub mod sommerso;
pub mod solid;
pub mod sound;
pub mod speech;
pub mod svgedit;
pub mod sysmon;
pub mod thumbcache;
pub mod thumbs;
pub mod userdirs;
pub mod video;
pub mod wallpapers;
pub mod webtabs;
pub mod plugins;
