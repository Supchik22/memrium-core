//! How the helper and its callers talk, over the helper's stdin and stdout: a message is a JSON header and a block of
//! bytes (pixels), each preceded by its length (u32, little endian).

use serde_json::Value;
use std::io::{Read, Write};

/// Larger than any screen's RGBA (8K is 133 MB): a length above it means the stream is broken.
const MOST: usize = 256 << 20;

pub fn send(to: &mut impl Write, head: &Value, data: &[u8]) -> std::io::Result<()> {
    let head = head.to_string();
    for part in [head.as_bytes(), data] {
        to.write_all(&(part.len() as u32).to_le_bytes())?;
        to.write_all(part)?;
    }
    to.flush()
}

fn block(from: &mut impl Read) -> std::io::Result<Vec<u8>> {
    let mut len = [0u8; 4];
    from.read_exact(&mut len)?;
    let len = u32::from_le_bytes(len) as usize;
    if len > MOST {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "message too long"));
    }
    let mut out = vec![0; len];
    from.read_exact(&mut out)?;
    Ok(out)
}

pub fn recv(from: &mut impl Read) -> std::io::Result<(Value, Vec<u8>)> {
    let head = block(from)?;
    let data = block(from)?;
    Ok((serde_json::from_slice(&head)?, data))
}
