//! Raw DV (`.dv`) output: a plain concatenation of DIF frames (120000 bytes per 525-60
//! frame, 144000 per 625-50 frame), as produced by `dvrf_core::dif::build_frame`.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

/// Writer for raw DIF streams.
pub struct DvWriter<W: Write = BufWriter<File>> {
    inner: W,
    frames: u64,
}

impl DvWriter<BufWriter<File>> {
    /// Create (truncate) a `.dv` file.
    pub fn create(path: impl AsRef<Path>) -> io::Result<Self> {
        Ok(Self::new(BufWriter::with_capacity(1 << 20, File::create(path)?)))
    }
}

impl<W: Write> DvWriter<W> {
    pub fn new(inner: W) -> Self {
        DvWriter { inner, frames: 0 }
    }

    /// Append one DIF frame (must be 120000 or 144000 bytes).
    pub fn write_frame(&mut self, frame: &[u8]) -> io::Result<()> {
        if frame.len() != 120_000 && frame.len() != 144_000 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("DIF frame must be 120000 or 144000 bytes, got {}", frame.len()),
            ));
        }
        self.inner.write_all(frame)?;
        self.frames += 1;
        Ok(())
    }

    /// Frames written so far.
    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// Flush and return the underlying writer.
    pub fn finish(mut self) -> io::Result<W> {
        self.inner.flush()?;
        Ok(self.inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_frames() {
        let mut w = DvWriter::new(Vec::new());
        w.write_frame(&vec![1u8; 120_000]).unwrap();
        w.write_frame(&vec![2u8; 144_000]).unwrap();
        assert!(w.write_frame(&[0u8; 80]).is_err());
        assert_eq!(w.frames(), 2);
        let v = w.finish().unwrap();
        assert_eq!(v.len(), 264_000);
    }
}
