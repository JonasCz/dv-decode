//! `.m2t` writer: HD2 tracks in, an MPEG-2 transport stream file out.
//!
//! Thin wrapper around [`dvrf_core::hdv::Hd2Pipeline`] (ECC unit assembly, outer RS,
//! sync-block demux, TS mux with PCR from tape position).

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use dvrf_core::hdv::{Hd2Pipeline, Hd2TrackIn, TsMuxConfig};

/// Streaming `.m2t` writer.
pub struct M2tWriter<W: Write = BufWriter<File>> {
    inner: W,
    pipe: Hd2Pipeline,
    bytes: u64,
}

impl M2tWriter<BufWriter<File>> {
    /// Create (truncate) an `.m2t` file for a 1080i/60 recording.
    pub fn create(path: impl AsRef<Path>, cfg: TsMuxConfig) -> io::Result<Self> {
        Ok(Self::new(BufWriter::with_capacity(1 << 20, File::create(path)?), cfg))
    }
}

impl<W: Write> M2tWriter<W> {
    pub fn new(inner: W, cfg: TsMuxConfig) -> Self {
        M2tWriter { inner, pipe: Hd2Pipeline::new(cfg), bytes: 0 }
    }

    /// Feed one decoded track (139 rows with per-row validity).
    pub fn push_track(&mut self, t: Hd2TrackIn) -> io::Result<()> {
        let out = self.pipe.push_track(t);
        self.bytes += out.len() as u64;
        self.inner.write_all(&out)
    }

    /// Flush the last ECC unit and all queued packets; returns the pipeline (statistics).
    pub fn finish(mut self) -> io::Result<Hd2Pipeline> {
        let out = self.pipe.finish();
        self.bytes += out.len() as u64;
        self.inner.write_all(&out)?;
        self.inner.flush()?;
        Ok(self.pipe)
    }

    /// TS bytes written so far.
    pub fn bytes_written(&self) -> u64 {
        self.bytes
    }

    /// Access to the pipeline (statistics).
    pub fn pipeline(&self) -> &Hd2Pipeline {
        &self.pipe
    }
}
