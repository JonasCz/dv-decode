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

    #[cfg(test)]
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

    /// `out[i] = corr_at(x, s0 + i)`, vectorized across positions. The dot products are
    /// summed in the same order as `corr_at` (64 positions held in registers across all
    /// template taps); the window energies come from an f64 running sum (equal up to f32
    /// rounding).
    fn corr_range(&self, x: &[f32], s0: usize, out: &mut [f32]) {
        const B: usize = 64;
        let l = self.tmpl.len();
        let m = out.len();
        if m == 0 {
            return;
        }
        let xs = &x[s0..s0 + m + l - 1];
        Self::energies(xs, l, out);
        let mut i = 0;
        while i + B <= m {
            let mut acc = [0f32; B];
            for (t, &w) in self.tmpl.iter().enumerate() {
                let v: &[f32; B] = xs[i + t..i + t + B].try_into().unwrap();
                for k in 0..B {
                    acc[k] += v[k] * w;
                }
            }
            for k in 0..B {
                out[i + k] = acc[k] / (self.norm * out[i + k].max(0.0).sqrt() + 1e-12);
            }
            i += B;
        }
        for i in i..m {
            let mut a = 0f32;
            for (t, &w) in self.tmpl.iter().enumerate() {
                a += xs[i + t] * w;
            }
            out[i] = a / (self.norm * out[i].max(0.0).sqrt() + 1e-12);
        }
    }

    /// `corr_range` of two detectors with templates of the same length (the window energies
    /// are shared, the samples loaded once): `out_a` / `out_b` are bit-identical to
    /// `self.corr_range` / `other.corr_range`.
    fn corr_range_pair(&self, other: &SyncDetector, x: &[f32], s0: usize, out_a: &mut [f32], out_b: &mut [f32]) {
        const B: usize = 32;
        let l = self.tmpl.len();
        debug_assert_eq!(l, other.tmpl.len());
        let m = out_a.len();
        if m == 0 {
            return;
        }
        let xs = &x[s0..s0 + m + l - 1];
        Self::energies(xs, l, out_a);
        out_b[..m].copy_from_slice(&out_a[..m]);
        let mut i = 0;
        while i + B <= m {
            let mut acc_a = [0f32; B];
            let mut acc_b = [0f32; B];
            for (t, (&wa, &wb)) in self.tmpl.iter().zip(other.tmpl.iter()).enumerate() {
                let v: &[f32; B] = xs[i + t..i + t + B].try_into().unwrap();
                for k in 0..B {
                    acc_a[k] += v[k] * wa;
                    acc_b[k] += v[k] * wb;
                }
            }
            for k in 0..B {
                out_a[i + k] = acc_a[k] / (self.norm * out_a[i + k].max(0.0).sqrt() + 1e-12);
                out_b[i + k] = acc_b[k] / (other.norm * out_b[i + k].max(0.0).sqrt() + 1e-12);
            }
            i += B;
        }
        for i in i..m {
            let (mut a, mut b) = (0f32, 0f32);
            for (t, (&wa, &wb)) in self.tmpl.iter().zip(other.tmpl.iter()).enumerate() {
                a += xs[i + t] * wa;
                b += xs[i + t] * wb;
            }
            out_a[i] = a / (self.norm * out_a[i].max(0.0).sqrt() + 1e-12);
            out_b[i] = b / (other.norm * out_b[i].max(0.0).sqrt() + 1e-12);
        }
    }

    /// Window energies `out[i] = sum xs[i..i + l]^2` (as f32) for `i < out.len()`.
    fn energies(xs: &[f32], l: usize, out: &mut [f32]) {
        let m = out.len();
        // window energies e[i] = sum x[i..i+l]^2 as running sums, 8 independent chains
        // (segments of the range) so the f64 adds pipeline / vectorize
        const C: usize = 8;
        // short ranges (flywheel searches): one chain, no extra window sums
        let nc = if m < 256 { 1 } else { C };
        let seg = m.div_ceil(nc);
        let mut e = [0f64; C];
        let e = &mut e[..nc];
        for (c, ec) in e.iter_mut().enumerate() {
            let st = (c * seg).min(m);
            *ec = xs[st..st + l - 1].iter().map(|v| (*v as f64) * (*v as f64)).sum();
        }
        for j in 0..seg {
            for (c, ec) in e.iter_mut().enumerate() {
                let i = c * seg + j;
                if i < m {
                    let add = xs[i + l - 1] as f64;
                    *ec += add * add;
                    out[i] = *ec as f32;
                    let sub = xs[i] as f64;
                    *ec -= sub * sub;
                }
            }
        }
    }

    /// Valid start-sample range [lo_s, hi_s) for bit-0 instants in [lo, hi).
    fn range(&self, x: &[f32], lo: f64, hi: f64) -> Option<(usize, usize)> {
        let lo_s = (lo.floor() as isize - self.origin as isize).max(1) as usize;
        let hi_s = (hi.ceil() as isize - self.origin as isize).min(x.len() as isize - self.tmpl.len() as isize - 1);
        (hi_s > lo_s as isize).then_some((lo_s, hi_s as usize))
    }

    /// Best of `c[s - c0]` for s in [lo_s, hi_s) (first maximum of |c|) with parabolic
    /// refinement; `c` must cover lo_s - 1 ..= hi_s.
    fn best_of(&self, c: &[f32], c0: usize, lo_s: usize, hi_s: usize) -> SyncHit {
        let mut best = (0usize, 0f32);
        for s in lo_s..hi_s {
            let v = c[s - c0];
            if v.abs() > best.1.abs() {
                best = (s, v);
            }
        }
        let (s, v) = best;
        // parabolic refinement on |c|
        let cm = c[s - 1 - c0].abs();
        let cp = c[s + 1 - c0].abs();
        let v0 = v.abs();
        let den = cm - 2.0 * v0 + cp;
        let off = if den < 0.0 { (0.5 * (cm - cp) / den).clamp(-0.5, 0.5) } else { 0.0 };
        SyncHit { pos: s as f64 + off as f64 + self.origin as f64, score: v }
    }

    /// Best hit whose bit-0 instant lies in sample range [lo, hi). Returns None if the
    /// range doesn't fit in `x`.
    pub fn best_in(&self, x: &[f32], lo: f64, hi: f64) -> Option<SyncHit> {
        let (lo_s, hi_s) = self.range(x, lo, hi)?;
        let mut buf = [0f32; 64];
        let mut v;
        let c: &mut [f32] = if hi_s - lo_s + 2 <= buf.len() {
            &mut buf[..hi_s - lo_s + 2]
        } else {
            v = vec![0f32; hi_s - lo_s + 2];
            &mut v
        };
        self.corr_range(x, lo_s - 1, c);
        Some(self.best_of(c, lo_s - 1, lo_s, hi_s))
    }

    /// All local maxima of |corr| above `thr` with bit-0 instants in [lo, hi), separated by
    /// at least `min_dist` samples (greedy, strongest first is not needed: scan order).
    pub fn scan(&self, x: &[f32], lo: f64, hi: f64, thr: f32, min_dist: f64, out: &mut Vec<SyncHit>) {
        let Some((lo_s, hi_s)) = self.range(x, lo, hi) else { return };
        // correlation over lo_s-1 ..= hi_s (everything the greedy search below can touch)
        let c0 = lo_s - 1;
        let mut c = vec![0f32; hi_s - lo_s + 2];
        self.corr_range(x, c0, &mut c);
        self.pick(&c, c0, lo_s, hi_s, thr, min_dist, out);
    }

    /// `self.scan(..., out_a)` and `other.scan(..., out_b)` in one pass over the samples
    /// (same results); falls back to two scans if the templates differ in length / origin.
    #[allow(clippy::too_many_arguments)]
    pub fn scan_pair(&self, other: &SyncDetector, x: &[f32], lo: f64, hi: f64, thr: f32, min_dist: f64, out_a: &mut Vec<SyncHit>, out_b: &mut Vec<SyncHit>) {
        if self.tmpl.len() != other.tmpl.len() || self.origin != other.origin {
            self.scan(x, lo, hi, thr, min_dist, out_a);
            other.scan(x, lo, hi, thr, min_dist, out_b);
            return;
        }
        let Some((lo_s, hi_s)) = self.range(x, lo, hi) else { return };
        let c0 = lo_s - 1;
        let mut ca = vec![0f32; hi_s - lo_s + 2];
        let mut cb = vec![0f32; hi_s - lo_s + 2];
        self.corr_range_pair(other, x, c0, &mut ca, &mut cb);
        self.pick(&ca, c0, lo_s, hi_s, thr, min_dist, out_a);
        other.pick(&cb, c0, lo_s, hi_s, thr, min_dist, out_b);
    }

    /// Greedy hit search of [`Self::scan`] over the correlation `c` (from sample `c0`).
    #[allow(clippy::too_many_arguments)]
    fn pick(&self, c: &[f32], c0: usize, lo_s: usize, hi_s: usize, thr: f32, min_dist: f64, out: &mut Vec<SyncHit>) {
        let mut s = lo_s;
        while s < hi_s {
            if c[s - c0].abs() >= thr {
                // climb to local max within min_dist (same window as best_in(s, end))
                let end = ((s as f64 + min_dist) as usize).min(hi_s);
                if end > s {
                    let h = self.best_of(c, c0, s, end);
                    out.push(h);
                    s = (h.pos - self.origin as f64 + min_dist) as usize;
                    continue;
                }
            }
            s += 1;
        }
    }
}

#[cfg(test)]
mod bench {
    use super::*;
    use crate::format::SYNC_F;
    #[test]
    fn range_matches_corr_at() {
        let d = SyncDetector::new(SYNC_F, 1.911, 1.8);
        let x: Vec<f32> = (0..5000).map(|n| ((n as f32 * 0.37).sin() + 0.3 * (n as f32 * 1.91).cos()) * 0.7).collect();
        let mut c = vec![0f32; 3000];
        d.corr_range(&x, 17, &mut c);
        for (i, v) in c.iter().enumerate() {
            let r = d.corr_at(&x, 17 + i);
            assert!((v - r).abs() < 1e-5, "{i}: {v} vs {r}");
        }
    }
    #[test]
    fn scan_pair_matches_scans() {
        use crate::format::SYNC_D;
        let a = SyncDetector::new(SYNC_F, 1.911, 1.8);
        let b = SyncDetector::new(SYNC_D, 1.911, 1.8);
        let mut s = 7u32;
        let x: Vec<f32> = (0..20000)
            .map(|n| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((n as f32 * 0.37).sin() + 0.3 * (n as f32 * 1.91).cos()) * 0.7 + (s >> 8) as f32 / (1u32 << 24) as f32 - 0.5
            })
            .collect();
        for (lo, hi) in [(0.0, 20000.0), (100.5, 133.0), (5000.0, 5100.0), (17.0, 19990.0)] {
            let (mut ra, mut rb, mut pa, mut pb) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            a.scan(&x, lo, hi, 0.3, 76.0, &mut ra);
            b.scan(&x, lo, hi, 0.3, 76.0, &mut rb);
            a.scan_pair(&b, &x, lo, hi, 0.3, 76.0, &mut pa, &mut pb);
            assert!(!ra.is_empty() || hi - lo < 200.0);
            let key = |v: &Vec<SyncHit>| v.iter().map(|h| (h.pos.to_bits(), h.score.to_bits())).collect::<Vec<_>>();
            assert_eq!(key(&ra), key(&pa));
            assert_eq!(key(&rb), key(&pb));
        }
    }

    #[test]
    #[ignore]
    fn bench_corr() {
        let d = SyncDetector::new(SYNC_F, 1.911, 1.8);
        let x: Vec<f32> = (0..30000).map(|n| (n as f32 * 0.37).sin()).collect();
        let mut c = vec![0f32; 25000];
        let mut best = f64::INFINITY;
        for _ in 0..20 {
            let t0 = std::time::Instant::now();
            d.corr_range(std::hint::black_box(&x), 10, &mut c);
            best = best.min(t0.elapsed().as_secs_f64() * 1e9 / c.len() as f64);
        }
        println!("corr_range: {best:.2} ns/position ({} taps)", d.len());
    }

    #[test]
    #[ignore]
    fn bench_best_in() {
        let d = SyncDetector::new(SYNC_F, 1.911, 1.8);
        let x: Vec<f32> = (0..30000).map(|n| (n as f32 * 0.37).sin()).collect();
        let mut best = f64::INFINITY;
        let mut acc = 0.0;
        for _ in 0..20 {
            let t0 = std::time::Instant::now();
            for k in 0..1000 {
                acc += d.best_in(std::hint::black_box(&x), 1000.0 + k as f64 * 20.0, 1009.6 + k as f64 * 20.0).unwrap().pos;
            }
            best = best.min(t0.elapsed().as_secs_f64() * 1e9 / 1000.0);
        }
        println!("best_in (10 positions): {best:.0} ns/call {acc}");
    }
}
