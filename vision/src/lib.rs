//! What Memrium sees in pictures. A program that must not carry the networks uses `client`, which asks the
//! `memrium_vision` program (this crate's binary, `serve`). Everything runs on this computer: `cutout` lifts an object out of a photo, `ocr` reads the
//! text in a picture, `semsearch` finds files by what is in them. Users: the viewer (Alt+drag, Live Text), the shell (the
//! Copilot key, the index of pictures, the launcher's search) and `memrium_semindex`.

pub mod client;
pub mod cutout;
pub mod ocr;
pub mod semsearch;
pub mod serve;
mod wire;
