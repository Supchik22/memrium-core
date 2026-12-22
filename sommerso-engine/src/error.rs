//! What can go wrong with a file.

use std::fmt;

/// Why a document, a picture or a model could not be read or written. Shown, it is a sentence for the user.
#[derive(Debug)]
pub enum Error {
    /// the file could not be read or written: which one or what for, and what the system said
    Io(String, std::io::Error),
    /// it is not a file of this kind at all
    Foreign(String),
    /// it is one, but broken
    Damaged(String),
    /// a newer version of Sommerso made it: saved by this one it would lose what is new
    Newer,
    /// it holds more than is read
    TooBig(String),
    /// it is whole, but holds something that is not supported
    Unsupported(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(what, e) if what.is_empty() => write!(f, "{e}"),
            Error::Io(what, e) => write!(f, "{what}: {e}"),
            Error::Newer => f.write_str("this document was made by a newer Sommerso"),
            Error::Foreign(t) | Error::Damaged(t) | Error::TooBig(t) | Error::Unsupported(t) => f.write_str(t),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(_, e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Error {
        Error::Io(String::new(), e)
    }
}

/// For programs that pass on their errors as text.
impl From<Error> for String {
    fn from(e: Error) -> String {
        e.to_string()
    }
}

pub(crate) fn damaged(text: impl Into<String>) -> Error {
    Error::Damaged(text.into())
}
