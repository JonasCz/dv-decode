//! Maximum-likelihood sequence detector for a binary (±1) NRZ input through a
//! known finite impulse response (generalized partial response target).
//!
//! Channel model (NRZ / magnetization domain): `y_k = Σ_{i=0..=M} c_i · s_{k-i} + n_k`,
//! `s_k = 2·a_k − 1`. State = last `M` bits. Branch metric = squared error.
//!
//! The detector also produces a per-bit reliability: a SOVA-style (Hagenauer)
//! soft output computed over a bounded window — for each decided bit, the smallest
//! path-metric difference among competing paths that disagree on it.

pub const MAX_MEMORY: usize = 7;

/// Convert a transition-domain target `f` (taps on t_{k+L}..t_{k-L'} where
/// t_k = (a_k − a_{k−1})/2) into NRZ-domain taps `c = f * (1 − D) / 2`.
pub fn transition_to_nrz(f: &[f32]) -> Vec<f32> {
    let mut c = vec![0.0f32; f.len() + 1];
    for (i, &v) in f.iter().enumerate() {
        c[i] += v * 0.5;
        c[i + 1] -= v * 0.5;
    }
    c
}

#[derive(Clone)]
pub struct Viterbi {
    m: usize,
    ns: usize,
    /// expected output for (prev_state << 1 | bit)
    out: Vec<f32>,
    pm: Vec<f32>,
    npm: Vec<f32>,
    /// survivor decision bits, one u128 per time step (bit per state)
    surv: Vec<u128>,
    /// per-step, per-state metric difference (for SOVA)
    delta: Vec<f32>,
    soft: bool,
}

impl Viterbi {
    /// `c` = NRZ-domain taps c_0..c_M (c_0 multiplies the newest bit).
    pub fn new(c: &[f32], soft: bool) -> Self {
        let m = c.len() - 1;
        assert!(m >= 1 && m <= MAX_MEMORY);
        let ns = 1usize << m;
        let mut v = Viterbi {
            m,
            ns,
            out: vec![0.0; 2 * ns],
            pm: vec![0.0; ns],
            npm: vec![0.0; ns],
            surv: Vec::new(),
            delta: Vec::new(),
            soft,
        };
        v.set_taps(c);
        v
    }

    pub fn memory(&self) -> usize {
        self.m
    }

    pub fn set_taps(&mut self, c: &[f32]) {
        assert_eq!(c.len() - 1, self.m);
        // state s: bit j (0 = newest) = a_{k-1-j}; branch (s,b): new bit a_k = b.
        for s in 0..self.ns {
            for b in 0..2 {
                let mut acc = c[0] * (2.0 * b as f32 - 1.0);
                for j in 0..self.m {
                    let a = ((s >> j) & 1) as f32;
                    acc += c[j + 1] * (2.0 * a - 1.0);
                }
                self.out[(s << 1) | b] = acc;
            }
        }
    }

    /// Detect `y`, writing hard decisions to `bits` (0/1, `bits[k]` = a_k) and, if enabled,
    /// reliabilities (≥ 0, larger = more reliable) to `rel`. Initial state unknown.
    pub fn detect(&mut self, y: &[f32], bits: &mut [u8], rel: Option<&mut [f32]>) {
        if rel.is_none() {
            match self.ns {
                8 => return self.detect_hard::<8, 16>(y, bits),
                16 => return self.detect_hard::<16, 32>(y, bits),
                32 => return self.detect_hard::<32, 64>(y, bits),
                64 => return self.detect_hard::<64, 128>(y, bits),
                _ => {}
            }
        }
        self.detect_generic(y, bits, rel)
    }

    /// Hard-decision fast path, monomorphized on the state count.
    /// For new state `j` the two predecessors are `j>>1` and `(j>>1) + NS/2`, and the
    /// branch outputs are `out[j]` and `out[NS + j]` — contiguous, so the ACS vectorizes.
    fn detect_hard<const NS: usize, const NS2: usize>(&mut self, y: &[f32], bits: &mut [u8]) {
        // H = NS/2 butterflies: predecessors j and j+H feed new states 2j (bit 0) and 2j+1 (bit 1).
        // Branch outputs are de-interleaved so every inner loop runs over contiguous arrays.
        let n = y.len();
        let h = NS / 2;
        let mut oe0 = [0f32; NS];
        let mut oo0 = [0f32; NS];
        let mut oe1 = [0f32; NS];
        let mut oo1 = [0f32; NS];
        for j in 0..h {
            oe0[j] = self.out[2 * j];
            oo0[j] = self.out[2 * j + 1];
            oe1[j] = self.out[NS + 2 * j];
            oo1[j] = self.out[NS + 2 * j + 1];
        }
        let mut pm = [0f32; NS];
        self.surv.clear();
        self.surv.resize(n, 0);
        let mut ne = [0f32; NS];
        let mut no = [0f32; NS];
        let mut de = [false; NS];
        let mut dd = [false; NS];
        for k in 0..n {
            let yk = y[k];
            for j in 0..h {
                let (a0, a1) = (pm[j], pm[j + h]);
                let e00 = yk - oe0[j];
                let e01 = yk - oe1[j];
                let e10 = yk - oo0[j];
                let e11 = yk - oo1[j];
                let me0 = a0 + e00 * e00;
                let me1 = a1 + e01 * e01;
                let mo0 = a0 + e10 * e10;
                let mo1 = a1 + e11 * e11;
                de[j] = me1 < me0;
                dd[j] = mo1 < mo0;
                ne[j] = me0.min(me1);
                no[j] = mo0.min(mo1);
            }
            let mut word: u128 = 0;
            for j in 0..h {
                pm[2 * j] = ne[j];
                pm[2 * j + 1] = no[j];
                word |= ((de[j] as u128) << (2 * j)) | ((dd[j] as u128) << (2 * j + 1));
            }
            self.surv[k] = word;
            if k & 31 == 31 {
                let mn = pm.iter().copied().fold(f32::INFINITY, f32::min);
                for v in pm.iter_mut() {
                    *v -= mn;
                }
            }
        }
        let _ = NS2;
        let mut s = 0;
        for j in 1..NS {
            if pm[j] < pm[s] {
                s = j;
            }
        }
        let top = self.m - 1;
        for k in (0..n).rev() {
            bits[k] = (s & 1) as u8;
            let d = ((self.surv[k] >> s) & 1) as usize;
            s = (s >> 1) | (d << top);
        }
    }

    fn detect_generic(&mut self, y: &[f32], bits: &mut [u8], rel: Option<&mut [f32]>) {
        let n = y.len();
        assert!(bits.len() >= n);
        let ns = self.ns;
        let mask = ns - 1;
        let top = self.m - 1;
        self.surv.clear();
        self.surv.resize(n, 0);
        if self.soft {
            self.delta.clear();
            self.delta.resize(n * ns, 0.0);
        }
        self.pm[..ns].fill(0.0);
        for k in 0..n {
            let yk = y[k];
            let mut word: u128 = 0;
            // new state ns_ = ((s << 1) | b) & mask; predecessors s0 = ns_ >> 1, s1 = s0 | 1<<top
            for nsx in 0..ns {
                let b = nsx & 1;
                let s0 = nsx >> 1;
                let s1 = s0 | (1 << top);
                let e0 = yk - self.out[(s0 << 1) | b];
                let e1 = yk - self.out[(s1 << 1) | b];
                let m0 = self.pm[s0] + e0 * e0;
                let m1 = self.pm[s1] + e1 * e1;
                let (m, d) = if m1 < m0 { (m1, 1u128) } else { (m0, 0u128) };
                self.npm[nsx] = m;
                word |= d << nsx;
                if self.soft {
                    self.delta[k * ns + nsx] = (m0 - m1).abs();
                }
            }
            self.surv[k] = word;
            // normalize
            let mn = self.npm[..ns].iter().copied().fold(f32::INFINITY, f32::min);
            for (p, q) in self.pm[..ns].iter_mut().zip(self.npm[..ns].iter()) {
                *p = q - mn;
            }
        }
        // traceback from best state
        let mut s = (0..ns).min_by(|&a, &b| self.pm[a].total_cmp(&self.pm[b])).unwrap();
        let mut path_states = if self.soft { vec![0usize; n] } else { Vec::new() };
        for k in (0..n).rev() {
            bits[k] = (s & 1) as u8;
            if self.soft {
                path_states[k] = s;
            }
            let d = ((self.surv[k] >> s) & 1) as usize;
            s = (s >> 1) | (d << top);
        }
        let _ = mask;
        if let Some(rel) = rel {
            self.sova(n, bits, &path_states, rel);
        }
    }

    /// Hagenauer SOVA update over a window of `W` steps.
    fn sova(&self, n: usize, bits: &[u8], path: &[usize], rel: &mut [f32]) {
        const W: usize = 24;
        let ns = self.ns;
        let top = self.m - 1;
        for r in rel[..n].iter_mut() {
            *r = f32::INFINITY;
        }
        for k in 0..n {
            let sk = path[k];
            let dk = self.delta[k * ns + sk];
            // competing path: take the other predecessor at step k and trace back
            let d = ((self.surv[k] >> sk) & 1) as usize;
            let mut s = (sk >> 1) | ((1 - d) << top);
            // the competing path's bit at time k equals the survivor's (same state => same newest bit),
            // differences appear at k-1, k-2, ... (bit of state at time j is its LSB)
            let mut j = k;
            while j > 0 && k - j < W {
                j -= 1;
                if (s & 1) as u8 != bits[j] && dk < rel[j] {
                    rel[j] = dk;
                }
                let dj = ((self.surv[j] >> s) & 1) as usize;
                s = (s >> 1) | (dj << top);
                if s == path[j.saturating_sub(1)] && j > 0 {
                    // merged with survivor — no further disagreements
                    break;
                }
            }
        }
        for r in rel[..n].iter_mut() {
            if !r.is_finite() {
                *r = 1e3;
            }
        }
        let _ = ns;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xorshift(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    #[test]
    fn noiseless_gpr() {
        let f = [0.3f32, 0.7, 1.0, 0.7, 0.3];
        let c = transition_to_nrz(&f);
        let mut v = Viterbi::new(&c, true);
        let mut seed = 0x1234_5678_9abc_def0u64;
        let n = 2000;
        let a: Vec<u8> = (0..n).map(|_| (xorshift(&mut seed) & 1) as u8).collect();
        let m = c.len() - 1;
        let mut y = vec![0f32; n];
        for k in 0..n {
            let mut acc = 0.0;
            for i in 0..=m {
                let s = if k >= i { 2.0 * a[k - i] as f32 - 1.0 } else { -1.0 };
                acc += c[i] * s;
            }
            // small noise
            let nz = ((xorshift(&mut seed) % 1000) as f32 / 1000.0 - 0.5) * 0.1;
            y[k] = acc + nz;
        }
        let mut bits = vec![0u8; n];
        let mut rel = vec![0f32; n];
        v.detect(&y, &mut bits, Some(&mut rel));
        let errs = (m..n).filter(|&k| bits[k] != a[k]).count();
        assert_eq!(errs, 0);
    }
}
