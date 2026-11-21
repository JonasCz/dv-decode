//! Streaming track segmentation from the RF envelope (head-switch gaps).
//!
//! The combined head-amp output goes quiet for a few tens of µs at every head switch.
//! We detect those gaps from block RMS and emit one [`TrackSpan`] per head pass.
//! Short dropouts inside a track are ignored via a minimum track length.

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackSpan {
    /// Absolute sample index of the first sample (inclusive), margin included.
    pub start: u64,
    /// Absolute sample index of the end (exclusive), margin included.
    pub end: u64,
}

pub struct TrackSegmenter {
    block: usize,
    acc: f64,
    acc_n: usize,
    abs: u64,
    level: f64,
    warm: Vec<f64>,
    in_track: bool,
    low_run: usize,
    track_start: u64,
    gap_start: u64,
    min_track: u64,
    max_track: u64,
    margin: u64,
    emitted: usize,
    prev: f32,
}

impl TrackSegmenter {
    /// `sps` = samples per channel bit, `track_bits` = nominal bits per track.
    pub fn new(sps: f64, track_bits: u32) -> Self {
        let block = (80.0 * sps).round().max(8.0) as usize; // ~2 µs
        TrackSegmenter {
            block,
            acc: 0.0,
            acc_n: 0,
            abs: 0,
            level: 0.0,
            warm: Vec::new(),
            in_track: false,
            low_run: 0,
            track_start: 0,
            gap_start: 0,
            min_track: (0.80 * track_bits as f64 * sps) as u64,
            max_track: (1.25 * track_bits as f64 * sps) as u64,
            margin: (200.0 * sps) as u64,
            emitted: 0,
            prev: 0.0,
        }
    }

    /// Feed raw samples (DC offset / low-frequency content does not matter: the envelope
    /// is measured on the first difference). Completed spans are appended to `out`.
    pub fn push(&mut self, x: &[f32], out: &mut Vec<TrackSpan>) {
        let mut i = 0;
        while i < x.len() {
            let take = (self.block - self.acc_n).min(x.len() - i);
            let seg = &x[i..i + take];
            // vectorizable sum of squared first differences
            let mut acc = 0.0f32;
            let mut prev = if self.acc_n == 0 && i == 0 { self.prev } else if i > 0 { x[i - 1] } else { self.prev };
            if take > 0 {
                acc += (seg[0] - prev) * (seg[0] - prev);
                let a = &seg[..take - 1];
                let b = &seg[1..];
                let mut lanes = [0f32; 16];
                let mut ca = a.chunks_exact(16);
                let mut cb = b.chunks_exact(16);
                for (xa, xb) in (&mut ca).zip(&mut cb) {
                    for l in 0..16 {
                        let d = xb[l] - xa[l];
                        lanes[l] += d * d;
                    }
                }
                for (xa, xb) in ca.remainder().iter().zip(cb.remainder()) {
                    let d = xb - xa;
                    lanes[0] += d * d;
                }
                acc += lanes.iter().sum::<f32>();
                prev = seg[take - 1];
            }
            self.prev = prev;
            self.acc += acc as f64;
            self.acc_n += take;
            self.abs += take as u64;
            i += take;
            if self.acc_n == self.block {
                let rms = (self.acc / self.block as f64).sqrt();
                self.acc = 0.0;
                self.acc_n = 0;
                self.on_block(rms, out);
            }
        }
    }

    fn on_block(&mut self, rms: f64, out: &mut Vec<TrackSpan>) {
        let pos = self.abs; // end of this block
        if self.warm.len() < 400 {
            self.warm.push(rms);
            if self.warm.len() == 400 {
                let mut w = self.warm.clone();
                w.sort_by(|a, b| a.total_cmp(b));
                self.level = w[w.len() * 3 / 4];
            }
            return;
        }
        let low = rms < 0.35 * self.level;
        let high = rms > 0.55 * self.level;
        if self.in_track {
            if high {
                self.level += 0.002 * (rms - self.level);
            }
            if low {
                if self.low_run == 0 {
                    self.gap_start = pos - self.block as u64;
                }
                self.low_run += 1;
                let len = self.gap_start.saturating_sub(self.track_start);
                if self.low_run >= 3 && len >= self.min_track {
                    out.push(TrackSpan {
                        start: self.track_start.saturating_sub(self.margin),
                        end: self.gap_start + self.margin,
                    });
                    self.emitted += 1;
                    self.in_track = false;
                } else if self.low_run >= 8 && self.emitted == 0 {
                    // first gap after start-up: we began mid-track; emit the partial head
                    // pass (its sectors are still decodable) and align to the gap.
                    if len > self.min_track / 8 {
                        out.push(TrackSpan { start: self.track_start.saturating_sub(self.margin), end: self.gap_start + self.margin });
                    }
                    self.emitted += 1;
                    self.in_track = false;
                }
            } else {
                self.low_run = 0;
            }
            if self.in_track && pos - self.track_start > self.max_track {
                // no gap found (overlapping heads / dual channel): cut at nominal length
                out.push(TrackSpan { start: self.track_start.saturating_sub(self.margin), end: pos });
                self.emitted += 1;
                self.track_start = pos;
            }
        } else if high {
            self.in_track = true;
            self.low_run = 0;
            self.track_start = pos - self.block as u64;
        }
    }

    /// Flush a trailing partial track at end of input.
    pub fn finish(&mut self, out: &mut Vec<TrackSpan>) {
        if self.in_track && self.abs - self.track_start >= self.min_track {
            out.push(TrackSpan { start: self.track_start.saturating_sub(self.margin), end: self.abs });
        }
        self.in_track = false;
    }
}
