//! Raw sample file sources. All sources yield normalized `f32` (full scale = ±1.0).

use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleFormat {
    /// signed 16-bit little endian
    S16,
    /// unsigned 8-bit (offset binary)
    U8,
    /// signed 8-bit
    S8,
    /// 32-bit float little endian
    F32,
}

impl SampleFormat {
    pub fn bytes(&self) -> usize {
        match self {
            SampleFormat::S16 => 2,
            SampleFormat::U8 | SampleFormat::S8 => 1,
            SampleFormat::F32 => 4,
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.to_ascii_lowercase().as_str() {
            "s16" | "s16le" | "i16" => SampleFormat::S16,
            "u8" => SampleFormat::U8,
            "s8" | "i8" => SampleFormat::S8,
            "f32" | "f32le" => SampleFormat::F32,
            _ => return None,
        })
    }
    /// Guess from file extension.
    pub fn from_path(p: &Path) -> Option<Self> {
        p.extension().and_then(|e| e.to_str()).and_then(Self::parse)
    }
}

/// Chunked reader over a raw interleave-free sample file.
pub struct RawFileSource {
    rd: BufReader<File>,
    fmt: SampleFormat,
    buf: Vec<u8>,
    total: u64,
}

impl RawFileSource {
    pub fn open(path: &Path, fmt: SampleFormat) -> io::Result<Self> {
        let f = File::open(path)?;
        let total = f.metadata()?.len() / fmt.bytes() as u64;
        Ok(RawFileSource { rd: BufReader::with_capacity(1 << 20, f), fmt, buf: Vec::new(), total })
    }

    /// Total samples in the file.
    pub fn len(&self) -> u64 {
        self.total
    }

    pub fn is_empty(&self) -> bool {
        self.total == 0
    }

    pub fn seek_sample(&mut self, s: u64) -> io::Result<()> {
        self.rd.seek(SeekFrom::Start(s * self.fmt.bytes() as u64))?;
        Ok(())
    }

    /// Read up to `out.len()` samples as 16-bit integers (full scale ±32768: S16 as is,
    /// 8-bit formats shifted left by 8 (exact), F32 scaled by 32768, rounded and clamped);
    /// returns number read (0 at EOF).
    pub fn read_i16(&mut self, out: &mut [i16]) -> io::Result<usize> {
        let nb = out.len() * self.fmt.bytes();
        self.buf.resize(nb, 0);
        let mut got = 0;
        while got < nb {
            let r = self.rd.read(&mut self.buf[got..])?;
            if r == 0 {
                break;
            }
            got += r;
        }
        let n = got / self.fmt.bytes();
        match self.fmt {
            SampleFormat::S16 => {
                for (o, c) in out.iter_mut().zip(self.buf[..n * 2].chunks_exact(2)) {
                    *o = i16::from_le_bytes([c[0], c[1]]);
                }
            }
            SampleFormat::U8 => {
                for (o, &b) in out.iter_mut().zip(self.buf[..n].iter()) {
                    *o = (b as i16 - 128) << 8;
                }
            }
            SampleFormat::S8 => {
                for (o, &b) in out.iter_mut().zip(self.buf[..n].iter()) {
                    *o = ((b as i8) as i16) << 8;
                }
            }
            SampleFormat::F32 => {
                for (o, c) in out.iter_mut().zip(self.buf[..n * 4].chunks_exact(4)) {
                    *o = (f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
                }
            }
        }
        Ok(n)
    }

    /// Read up to `out.len()` samples; returns number read (0 at EOF).
    pub fn read(&mut self, out: &mut [f32]) -> io::Result<usize> {
        let nb = out.len() * self.fmt.bytes();
        self.buf.resize(nb, 0);
        let mut got = 0;
        while got < nb {
            let r = self.rd.read(&mut self.buf[got..])?;
            if r == 0 {
                break;
            }
            got += r;
        }
        let n = got / self.fmt.bytes();
        match self.fmt {
            SampleFormat::S16 => {
                for (o, c) in out.iter_mut().zip(self.buf[..n * 2].chunks_exact(2)) {
                    *o = i16::from_le_bytes([c[0], c[1]]) as f32 * (1.0 / 32768.0);
                }
            }
            SampleFormat::U8 => {
                for (o, &b) in out.iter_mut().zip(self.buf[..n].iter()) {
                    *o = (b as f32 - 128.0) * (1.0 / 128.0);
                }
            }
            SampleFormat::S8 => {
                for (o, &b) in out.iter_mut().zip(self.buf[..n].iter()) {
                    *o = (b as i8) as f32 * (1.0 / 128.0);
                }
            }
            SampleFormat::F32 => {
                for (o, c) in out.iter_mut().zip(self.buf[..n * 4].chunks_exact(4)) {
                    *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
            }
        }
        Ok(n)
    }
}

#[cfg(test)]
mod bench {
    use super::*;
    /// `DVRF_BENCH_FILE=<capture.s16> cargo test --release -p dvrf-io bench_read -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench_read() {
        let Ok(p) = std::env::var("DVRF_BENCH_FILE") else { return };
        let mut src = RawFileSource::open(Path::new(&p), SampleFormat::S16).unwrap();
        let mut chunk = vec![0f32; 1 << 20];
        let t0 = std::time::Instant::now();
        let mut n = 0u64;
        let mut tconv = 0f64;
        loop {
            let t = std::time::Instant::now();
            let k = src.read(&mut chunk).unwrap();
            tconv += t.elapsed().as_secs_f64();
            if k == 0 {
                break;
            }
            n += k as u64;
        }
        let dt = t0.elapsed().as_secs_f64();
        println!("read {n} samples in {dt:.2}s: {:.0} MB/s of s16 ({tconv:.2}s in read)", n as f64 * 2.0 / dt / 1e6);
    }
}
