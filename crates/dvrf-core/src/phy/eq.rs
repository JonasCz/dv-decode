//! Fractionally (T/2) spaced linear equalizer and joint least-squares training of
//! equalizer + generalized partial-response (GPR) target.

use super::linalg::cholesky_solve;

/// Equalizer + target configuration.
#[derive(Clone, Debug)]
pub struct EqDesign {
    /// FSE taps at T/2 spacing, index j ↔ offset (j − half)/2 bits.
    pub w: Vec<f32>,
    /// DC term.
    pub dc: f32,
    /// Transition-domain target, centered: f[i] multiplies t_{k + L − i}, L = (len−1)/2.
    pub target: Vec<f32>,
}

impl EqDesign {
    /// Plain-text serialization: three lines `w ...`, `dc ...`, `target ...`.
    pub fn to_text(&self) -> String {
        let j = |v: &[f32]| v.iter().map(|x| format!("{x}")).collect::<Vec<_>>().join(" ");
        format!("w {}
dc {}
target {}
", j(&self.w), self.dc, j(&self.target))
    }
    pub fn from_text(s: &str) -> Option<Self> {
        let (mut w, mut dc, mut target) = (None, None, None);
        for line in s.lines() {
            let mut it = line.split_whitespace();
            let key = it.next()?;
            let vals: Vec<f32> = it.filter_map(|v| v.parse().ok()).collect();
            match key {
                "w" => w = Some(vals),
                "dc" => dc = vals.first().copied(),
                "target" => target = Some(vals),
                _ => {}
            }
        }
        let (w, target) = (w?, target?);
        (w.len() % 2 == 1 && target.len() % 2 == 1).then_some(EqDesign { w, dc: dc.unwrap_or(0.0), target })
    }

    pub fn half(&self) -> usize {
        (self.w.len() - 1) / 2
    }
    pub fn target_l(&self) -> usize {
        (self.target.len() - 1) / 2
    }
    /// Pass-through equalizer (center tap only) with a given target.
    pub fn identity(half: usize, target: Vec<f32>) -> Self {
        let mut w = vec![0.0; 2 * half + 1];
        w[half] = 1.0;
        EqDesign { w, dc: 0.0, target }
    }
    /// Apply to T/2-spaced input `x2` where x2[2k] is the sample at bit instant k (offset
    /// `x2_origin` bits) — produces y for bits k in 0..n.
    #[inline]
    pub fn apply(&self, x2: &[f32], first_center: usize, n: usize, y: &mut [f32]) {
        let h = self.half();
        for k in 0..n {
            let c = first_center + 2 * k;
            let s = &x2[c - h..=c + h];
            let mut acc = self.dc;
            for (a, b) in s.iter().zip(self.w.iter()) {
                acc += a * b;
            }
            y[k] = acc;
        }
    }
}

/// Accumulates normal equations for joint FSE/GPR least squares.
#[derive(Clone)]
pub struct LsTrainer {
    ntaps: usize,
    tlen: usize,
    learn_target: bool,
    fixed_target: Vec<f32>,
    dim: usize,
    r: Vec<f64>,
    p: Vec<f64>,
    pub count: usize,
    u: Vec<f64>,
}

impl LsTrainer {
    pub fn new(ntaps: usize, tlen: usize, learn_target: bool, fixed_target: Vec<f32>) -> Self {
        let dim = ntaps + 1 + if learn_target { tlen - 1 } else { 0 };
        LsTrainer {
            ntaps,
            tlen,
            learn_target,
            fixed_target,
            dim,
            r: vec![0.0; dim * dim],
            p: vec![0.0; dim],
            count: 0,
            u: vec![0.0; dim],
        }
    }

    /// Reset all accumulated statistics.
    pub fn clear(&mut self) {
        self.r.iter_mut().for_each(|v| *v = 0.0);
        self.p.iter_mut().for_each(|v| *v = 0.0);
        self.count = 0;
    }

    /// Add another trainer's statistics (same dimensions).
    pub fn merge(&mut self, o: &LsTrainer) {
        for (a, b) in self.r.iter_mut().zip(o.r.iter()) {
            *a += *b;
        }
        for (a, b) in self.p.iter_mut().zip(o.p.iter()) {
            *a += *b;
        }
        self.count += o.count;
    }

    /// Exponential forgetting of accumulated statistics.
    pub fn decay(&mut self, f: f64) {
        for v in self.r.iter_mut() {
            *v *= f;
        }
        for v in self.p.iter_mut() {
            *v *= f;
        }
        self.count = (self.count as f64 * f) as usize;
    }

    /// Add one observation: FSE input window `x` (ntaps values) and transition vector
    /// `t` (tlen values, t[i] = t_{k+L−i}).
    pub fn add(&mut self, x: &[f32], t: &[f32]) {
        let c = (self.tlen - 1) / 2;
        let mut n = 0;
        for &v in x.iter().take(self.ntaps) {
            self.u[n] = v as f64;
            n += 1;
        }
        self.u[n] = 1.0;
        n += 1;
        let d;
        if self.learn_target {
            for (i, &tv) in t.iter().enumerate().take(self.tlen) {
                if i != c {
                    self.u[n] = -(tv as f64);
                    n += 1;
                }
            }
            d = t[c] as f64;
        } else {
            d = t.iter().zip(self.fixed_target.iter()).map(|(a, b)| (*a as f64) * (*b as f64)).sum();
        }
        let dim = self.dim;
        for i in 0..dim {
            let ui = self.u[i];
            if ui == 0.0 {
                continue;
            }
            let row = &mut self.r[i * dim..(i + 1) * dim];
            for j in 0..dim {
                row[j] += ui * self.u[j];
            }
            self.p[i] += ui * d;
        }
        self.count += 1;
    }

    pub fn solve(&self) -> Option<EqDesign> {
        let tr: f64 = (0..self.dim).map(|i| self.r[i * self.dim + i]).sum::<f64>() / self.dim as f64;
        let th = cholesky_solve(&self.r, &self.p, self.dim, 1e-6 * tr.max(1e-12))?;
        let w: Vec<f32> = th[..self.ntaps].iter().map(|v| *v as f32).collect();
        let dc = th[self.ntaps] as f32;
        let target = if self.learn_target {
            let c = (self.tlen - 1) / 2;
            let mut f = Vec::with_capacity(self.tlen);
            let mut k = self.ntaps + 1;
            for i in 0..self.tlen {
                if i == c {
                    f.push(1.0);
                } else {
                    f.push(th[k] as f32);
                    k += 1;
                }
            }
            f
        } else {
            self.fixed_target.clone()
        };
        Some(EqDesign { w, dc, target })
    }
}
