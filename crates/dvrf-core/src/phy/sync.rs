//! Sync-pattern matched filter operating directly on the (arbitrary-rate) sample stream.

use crate::format::SyncPattern;

/// Isolated-transition response model in bit units (Lorentzian with width `pw50`).
#[inline]
pub fn lorentzian(t: f64, pw50: f64) -> f64 {
    1.0 / (1.0 + (2.0 * t / pw50).powi(2))
}

/// Matched filter for one sync pattern.
#[derive(Clone)]
pub struct SyncDetector {
    tmpl: Vec<f32>,
    /// sample offset of the bit-0 instant within the template
    origin: usize,
    norm: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct SyncHit {
    /// Fractional sample position of the bit-0 instant (transition into the first sync bit).
    pub pos: f64,
    /// Normalized correlation in [-1, 1]; sign = pattern polarity (F vs G).
    pub score: f32,
}

impl SyncDetector {
    pub fn new(pat: SyncPattern, sps: f64, pw50: f64) -> Self {
        let pre = 3.0;
        let post = pat.len as f64 + 2.0;
        let n0 = (pre * sps).ceil() as usize;
        let n = n0 + (post * sps).ceil() as usize;
        let mut tmpl = vec![0f32; n];
        for (i, v) in tmpl.iter_mut().enumerate() {
            let tau = (i as f64 - n0 as f64) / sps; // bits relative to bit-0 instant
            let mut acc = 0.0;
            for j in 1..pat.len as usize {
                let tr = pat.bit(j) as f64 - pat.bit(j - 1) as f64; // +1/-1/0
                if tr != 0.0 {
                    acc += tr * lorentzian(tau - j as f64, pw50);
                }
            }
            *v = acc as f32;
        }
        let mean = tmpl.iter().sum::<f32>() / n as f32;
        for v in tmpl.iter_mut() {
            *v -= mean;
        }
        let norm = tmpl.iter().map(|v| v * v).sum::<f32>().sqrt();
        SyncDetector { tmpl, origin: n0, norm }
    }

    pub fn len(&self) -> usize {
        self.tmpl.len()
    }

    #[inline]
    fn corr_at(&self, x: &[f32], start: usize) -> f32 {
        let s = &x[start..start + self.tmpl.len()];
        let mut acc = 0.0f32;
        let mut en = 0.0f32;
        for (a, b) in s.iter().zip(self.tmpl.iter()) {
            acc += a * b;
            en += a * a;
        }
        acc / (self.norm * en.sqrt() + 1e-12)
    }

    /// Best hit whose bit-0 instant lies in sample range [lo, hi). Returns None if the
    /// range doesn't fit in `x`.
    pub fn best_in(&self, x: &[f32], lo: f64, hi: f64) -> Option<SyncHit> {
        let lo_s = (lo.floor() as isize - self.origin as isize).max(1) as usize;
        let hi_s = (hi.ceil() as isize - self.origin as isize).min(x.len() as isize - self.tmpl.len() as isize - 1);
        if hi_s <= lo_s as isize {
            return None;
        }
        let hi_s = hi_s as usize;
        let mut best = (0usize, 0f32);
        for s in lo_s..hi_s {
            let c = self.corr_at(x, s);
            if c.abs() > best.1.abs() {
                best = (s, c);
            }
        }
        let (s, c) = best;
        // parabolic refinement on |c|
        let cm = self.corr_at(x, s - 1).abs();
        let cp = self.corr_at(x, s + 1).abs();
        let c0 = c.abs();
        let den = cm - 2.0 * c0 + cp;
        let off = if den < 0.0 { (0.5 * (cm - cp) / den).clamp(-0.5, 0.5) } else { 0.0 };
        Some(SyncHit { pos: s as f64 + off as f64 + self.origin as f64, score: c })
    }

    /// All local maxima of |corr| above `thr` with bit-0 instants in [lo, hi), separated by
    /// at least `min_dist` samples (greedy, strongest first is not needed: scan order).
    pub fn scan(&self, x: &[f32], lo: f64, hi: f64, thr: f32, min_dist: f64, out: &mut Vec<SyncHit>) {
        let lo_s = (lo.floor() as isize - self.origin as isize).max(1) as usize;
        let hi_s = (hi.ceil() as isize - self.origin as isize).min(x.len() as isize - self.tmpl.len() as isize - 1);
        if hi_s <= lo_s as isize {
            return;
        }
        let mut s = lo_s;
        while s < hi_s as usize {
            let c = self.corr_at(x, s);
            if c.abs() >= thr {
                // climb to local max within min_dist
                let end = ((s as f64 + min_dist) as usize).min(hi_s as usize);
                let lo2 = s as f64 + self.origin as f64;
                if let Some(h) = self.best_in(x, lo2, end as f64 + self.origin as f64) {
                    out.push(h);
                    s = (h.pos - self.origin as f64 + min_dist) as usize;
                    continue;
                }
            }
            s += 1;
        }
    }
}
