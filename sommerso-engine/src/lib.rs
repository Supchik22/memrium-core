//! The engine of Sommerso, the picture and icon editor: a document of layers (glass, vectors, pictures, 3D objects) is read,
//! drawn on the graphics card or the processor, and written, with no window and nothing of a desktop.
//!
//! ```no_run
//! use sommerso_engine::{icondoc::{self, Appearance}, iconrender::Renderer};
//! let doc = icondoc::load(std::path::Path::new("icon.sommerso"))?;
//! let picture = Renderer::new().render(&doc, Appearance::Dark, 512);
//! # Ok::<(), String>(())
//! ```

pub mod appleicon;
pub mod colour;
pub mod icondoc;
pub mod iconrender;
pub mod solid;
pub mod sommerso;
pub mod svgedit;

/// What the pictures are drawn by, for a program that keeps pictures and wants to know when they are out of date.
pub const SOURCES: [&str; 9] = [
    include_str!("iconrender.rs"),
    include_str!("iconrender/gpu.rs"),
    include_str!("iconrender/glass.wgsl"),
    include_str!("icondoc.rs"),
    include_str!("svgedit.rs"),
    include_str!("solid/mod.rs"),
    include_str!("solid/mesh.rs"),
    include_str!("solid/trace.rs"),
    include_str!("solid/kernel.rs"),
];
