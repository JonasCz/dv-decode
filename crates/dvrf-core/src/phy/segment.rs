//! Streaming track segmentation: one [`TrackSpan`] per head pass.
//!
//! Head passes are strictly periodic (servo-locked drum: 300 or 299.7 tracks/s), so the
//! segmenter is a flywheel on the head-switch phase rather than an envelope state
//! machine. This makes it robust to weak/mistracking tracks, dropouts, noise-filled
//! gaps and decks whose head-switch dip is shallow.
//!
//! * Acquisition: the envelope (RMS of the first difference — DC/LF insensitive) is folded
//!   modulo the nominal period over a number of periods; the minimum of the folded profile
//!   is the head-switch position.
//! * Tracking: each period the dip is searched near its predicted position; a clear dip
//!   corrects phase (and slowly the period), otherwise the flywheel free-runs.
//! * Spans run from one head switch to the next, plus a margin on each side.

use std::collections::VecDeque;


#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackSpan {
    /// Absolute sample index of the first sample (inclusive), margin included.
    pub start: u64,
    /// Absolute sample index of the end (exclusive), margin included.
    pub end: u64,
}

pub struct TrackSegmenter {
    block: usize,
    acc: f32,
    acc_n: usize,
    prev: f32,
    abs: u64,
    /// recent block envelopes: (block end position, rms)
    hist: VecDeque<(u64, f32)>,
    period: f64,
    nominal_period: f64,
    acq: Vec<(u64, f32)>,
    acq_blocks: usize,
    acq_target: usize,
    next_switch: Option<f64>,
    last_switch: Option<f64>,
    level: f32,
    margin: u64,
    search: f64,
    /// number of head switches seen since acquisition
    switches: u64,
}

impl TrackSegmenter {
    /// `sps` = samples per channel bit, `period_samples` = nominal head-pass period in samples.
    pub fn new(sps: f64, period_samples: f64) -> Self {
        let block = (40.0 * sps).round().max(8.0) as usize; // ~1 µs
        let nbins = (period_samples / block as f64).ceil() as usize;
        TrackSegmenter {
            block,
            acc: 0.0,
            acc_n: 0,
            prev: 0.0,
            abs: 0,
            hist: VecDeque::new(),
            period: period_samples,
            nominal_period: period_samples,
            acq: Vec::new(),
            acq_blocks: 0,
            acq_target: nbins * 40,
            next_switch: None,
            last_switch: None,
            level: 0.0,
            margin: (600.0 * sps) as u64,
            search: 0.04 * period_samples,
            switches: 0,
        }
    }

    /// Feed raw samples; completed spans are appended to `out`.
    pub fn push<T: super::Sample>(&mut self, x: &[T], out: &mut Vec<TrackSpan>) {
        let mut i = 0;
        while i < x.len() {
            let take = (self.block - self.acc_n).min(x.len() - i);
            let seg = &x[i..i + take];
            let mut acc = (seg[0].f() - self.prev) * (seg[0].f() - self.prev);
            let mut lanes = [0f32; 16];
            let (a, b) = (&seg[..take - 1], &seg[1..]);
            let mut ca = a.chunks_exact(16);
            let mut cb = b.chunks_exact(16);
            for (xa, xb) in (&mut ca).zip(&mut cb) {
                for l in 0..16 {
                    let d = xb[l].f() - xa[l].f();
                    lanes[l] += d * d;
                }
            }
            for (xa, xb) in ca.remainder().iter().zip(cb.remainder()) {
                let d = xb.f() - xa.f();
                lanes[0] += d * d;
            }
            acc += lanes.iter().sum::<f32>();
            self.prev = seg[take - 1].f();
            self.acc += acc;
            self.acc_n += take;
            self.abs += take as u64;
            i += take;
            if self.acc_n == self.block {
                let rms = (self.acc / self.block as f32).sqrt();
                self.acc = 0.0;
                self.acc_n = 0;
                self.on_block(rms, out);
            }
        }
    }

    fn on_block(&mut self, rms: f32, out: &mut Vec<TrackSpan>) {
        let pos = self.abs;
        self.hist.push_back((pos, rms));
        let keep = (2.0 * self.search / self.block as f64) as usize + 64;
        while self.hist.len() > keep {
            self.hist.pop_front();
        }
        let Some(ns) = self.next_switch else {
            // acquisition: collect envelope blocks
            self.acq.push((pos, rms));
            self.acq_blocks += 1;
            if self.acq_blocks >= self.acq_target {
                self.acquire(pos);
            }
            return;
        };
        if (pos as f64) < ns + self.search {
            return;
        }
        let sw = match self.find_dip(ns) {
            Some(p) => {
                let err = p - ns;
                self.period += 0.02 * err;
                self.period = self.period.clamp(self.nominal_period * 0.995, self.nominal_period * 1.005);
                ns + 0.5 * err
            }
            None => ns,
        };
        if let Some(ls) = self.last_switch {
            out.push(TrackSpan { start: (ls as u64).saturating_sub(self.margin), end: sw as u64 + self.margin });
        }
        self.switches += 1;
        self.last_switch = Some(sw);
        self.next_switch = Some(sw + self.period);
    }

    /// Locate the head-switch dip in [center ± search] from the block history.
    fn find_dip(&mut self, center: f64) -> Option<f64> {
        let lo = center - self.search;
        let hi = center + self.search;
        let w: Vec<(u64, f32)> = self.hist.iter().copied().filter(|(p, _)| (*p as f64) >= lo && (*p as f64) <= hi).collect();
        let k = 8usize;
        if w.len() < 2 * k {
            return None;
        }
        // smooth over k blocks and find the minimum
        let mut best = (f32::INFINITY, 0usize);
        let mut sum: f32 = w[..k].iter().map(|v| v.1).sum();
        for i in k..=w.len() {
            if sum < best.0 {
                best = (sum, i - k / 2);
            }
            if i < w.len() {
                sum += w[i].1 - w[i - k].1;
            }
        }
        let mut vals: Vec<f32> = w.iter().map(|v| v.1).collect();
        vals.sort_by(|a, b| a.total_cmp(b));
        let med = vals[vals.len() / 2];
        self.level = if self.level == 0.0 { med } else { self.level + 0.05 * (med - self.level) };
        let depth = best.0 / k as f32 / self.level.max(1e-12);
        // a clear dip must be well below the surrounding level
        (depth < 0.75).then(|| w[best.1.min(w.len() - 1)].0 as f64)
    }

    fn acquire(&mut self, pos: u64) {
        // Fold the envelope modulo candidate periods (the deck's drum rate may differ from
        // the tape's nominal rate, e.g. a PAL tape on an NTSC deck: 299.7 vs 300 passes/s)
        // and keep the period/phase with the deepest, sharpest dip.
        let blk = self.block as f64;
        let mut best = (f64::INFINITY, self.nominal_period, 0.0f64);
        let steps = 40;
        for si in 0..=steps {
            let p = self.nominal_period * (1.0 + 0.004 * (si as f64 / steps as f64 - 0.5));
            let n = (p / blk).ceil() as usize;
            let mut fold = vec![0f64; n];
            let mut cnt = vec![0u32; n];
            for &(q, r) in &self.acq {
                let b = ((q as f64 % p) / blk) as usize % n;
                fold[b] += r as f64;
                cnt[b] += 1;
            }
            let prof: Vec<f64> = (0..n).map(|i| if cnt[i] > 0 { fold[i] / cnt[i] as f64 } else { f64::INFINITY }).collect();
            let mut m: Vec<f64> = prof.iter().copied().filter(|v| v.is_finite()).collect();
            m.sort_by(|a, b| a.total_cmp(b));
            let med = m[m.len() / 2].max(1e-12);
            let k = 16usize;
            for i in 0..n {
                let sm: f64 = (0..k).map(|j| prof[(i + j) % n]).sum::<f64>() / k as f64 / med;
                if sm < best.0 {
                    best = (sm, p, ((i + k / 2) % n) as f64 * blk);
                }
            }
        }
        self.period = best.1;
        self.nominal_period = best.1;
        let phase = best.2;
        let mut ns = (pos as f64 / self.period).floor() * self.period + phase;
        while ns < pos as f64 - self.search {
            ns += self.period;
        }
        while ns > pos as f64 + self.period - self.search {
            ns -= self.period;
        }
        self.next_switch = Some(ns);
        self.acq = Vec::new();
    }

    /// Flush a trailing partial head pass at end of input.
    pub fn finish(&mut self, out: &mut Vec<TrackSpan>) {
        if let Some(ls) = self.last_switch {
            if (self.abs as f64) - ls > 0.5 * self.period {
                out.push(TrackSpan { start: (ls as u64).saturating_sub(self.margin), end: self.abs });
            }
        }
    }
}

#[cfg(test)]
mod bench {
    use super::*;
    #[test]
    #[ignore]
    fn bench_segmenter() {
        let sps = 80e6 / 41.85e6;
        let period = 80e6 / 299.7;
        let n = 1 << 20;
        let x: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.7).sin() * if (i as f64 % period) < 2000.0 { 0.1 } else { 1.0 })).collect();
        let mut s = TrackSegmenter::new(sps, period);
        let mut out = Vec::new();
        let mut best = f64::INFINITY;
        for _ in 0..40 {
            let t0 = std::time::Instant::now();
            s.push(std::hint::black_box(&x), &mut out);
            best = best.min(t0.elapsed().as_secs_f64() * 1e9 / n as f64);
        }
        println!("segmenter: {best:.3} ns/sample ({} spans)", out.len());
    }
}
