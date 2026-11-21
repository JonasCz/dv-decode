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
    floor: f64,
    track_len: Option<f64>,
    gap_len: Option<f64>,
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
            margin: (600.0 * sps) as u64,
            emitted: 0,
            prev: 0.0,
            floor: 0.0,
            track_len: None,
            gap_len: None,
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
                self.floor = (w[2] * 1.2).min(0.3 * self.level);
            }
            return;
        }
        // thresholds between the gap floor and the signal level (robust to a raised noise floor)
        let span = (self.level - self.floor).max(1e-12);
        let low = rms < self.floor + 0.35 * span;
        let high = rms > self.floor + 0.55 * span;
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
                // a head-switch gap is ~40 blocks long; require a sustained low level, and once
                // the track length is known, only accept gaps close to it
                let min_len = match self.track_len {
                    Some(t) => (0.96 * t) as u64,
                    None => self.min_track,
                };
                if self.low_run >= 6 && len >= min_len {
                    out.push(TrackSpan {
                        start: self.track_start.saturating_sub(self.margin),
                        end: self.gap_start + self.margin,
                    });
                    self.emitted += 1;
                    self.track_len = Some(match self.track_len {
                        Some(t) if (len as f64 - t).abs() < 0.05 * t => t + 0.1 * (len as f64 - t),
                        Some(t) => t,
                        None => len as f64,
                    });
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
            // flywheel: no gap where one was expected -> cut at the learned track length
            let limit = match self.track_len {
                Some(t) => (t * 1.03) as u64,
                None => self.max_track,
            };
            if self.in_track && pos - self.track_start > limit {
                let tl = self.track_len.map(|t| t as u64).unwrap_or(limit);
                let gl = self.gap_len.map(|g| g as u64).unwrap_or(0);
                let end = self.track_start + tl;
                out.push(TrackSpan { start: self.track_start.saturating_sub(self.margin), end: end + self.margin });
                self.emitted += 1;
                self.track_start = end + gl;
                self.low_run = 0;
            }
        } else {
            if low {
                self.floor += 0.02 * (rms - self.floor);
            }
            let glen = pos - self.gap_start;
            let expected_gap = self.gap_len.unwrap_or(f64::INFINITY);
            // leave the gap on signal, or (flywheel) when the learned gap length has passed
            // and the level is at least mid-way
            let mid = rms > self.floor + 0.45 * span;
            if high || (mid && glen as f64 > expected_gap * 1.15) || glen as f64 > expected_gap * 2.0 {
                self.in_track = true;
                self.low_run = 0;
                let start = pos - self.block as u64;
                if self.emitted > 1 {
                    let g = (start - self.gap_start) as f64;
                    self.gap_len = Some(match self.gap_len {
                        Some(e) if (g - e).abs() < 0.5 * e => e + 0.1 * (g - e),
                        Some(e) => e,
                        None => g,
                    });
                }
                self.track_start = start;
            }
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
