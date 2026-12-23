//! The engine of Sommerso, the picture and icon editor: a document of layers (glass, vectors, pictures, 3D objects) is read,
//! drawn on the graphics card or the processor, and written, with no window and nothing of a desktop.
//!
//! ```no_run
//! use sommerso_engine::{icondoc::{self, Appearance}, iconrender::Renderer, Engine};
//! let engine = Engine::default();
//! let doc = icondoc::load(std::path::Path::new("icon.sommerso"))?;
//! let picture = Renderer::new(&engine).render(&doc, Appearance::Dark, 512);
//! # Ok::<(), sommerso_engine::Error>(())
//! ```

pub mod appleicon;
pub mod colour;
pub mod engine;
mod error;
pub mod icondoc;
pub mod iconrender;
mod photo;
pub mod solid;
pub mod live;
pub mod sommerso;
pub mod svgedit;

pub use engine::{Card, Engine, Settings, Stop};
pub use error::Error;

/// What the pictures are drawn by, for a program that keeps pictures and wants to know when they are out of date.
pub const SOURCES: [&str; 13] = [
    include_str!("iconrender.rs"),
    include_str!("engine.rs"),
    include_str!("iconrender/looks.rs"),
    include_str!("iconrender/tune.rs"),
    include_str!("iconrender/gpu.rs"),
    include_str!("iconrender/glass.wgsl"),
    include_str!("icondoc.rs"),
    include_str!("svgedit.rs"),
    include_str!("photo.rs"),
    include_str!("solid/mod.rs"),
    include_str!("solid/mesh.rs"),
    include_str!("solid/trace.rs"),
    include_str!("solid/kernel.rs"),
];
