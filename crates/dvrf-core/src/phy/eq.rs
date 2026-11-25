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

    /// Same as [`Self::apply`] with `first_center = half`, on the de-interleaved input
    /// (`xe[i] = x2[2i]`, `xo[i] = x2[2i+1]`). Tap-outer loop over contiguous arrays (vectorizes);
    /// every output is summed in the same order as `apply`, so results are bit-identical.
    pub fn apply_eo(&self, xe: &[f32], xo: &[f32], n: usize, y: &mut [f32]) {
        let y = &mut y[..n];
        y.fill(self.dc);
        for (j, &w) in self.w.iter().enumerate() {
            let src = if j % 2 == 0 { &xe[j / 2..j / 2 + n] } else { &xo[j / 2..j / 2 + n] };
            for (yk, &s) in y.iter_mut().zip(src) {
                *yk += s * w;
            }
        }
    }
}

/// Padded regression row length for [`LsTrainer::add_rows`].
pub const ROW: usize = 32;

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

    /// Regression row of one observation (as used by [`Self::add`]), zero-padded to
    /// [`ROW`] entries; returns the desired value `d`. Requires `dim <= ROW`.
    pub fn fill_row(&self, x: &[f32], t: &[f32], row: &mut [f64; ROW]) -> f64 {
        let c = (self.tlen - 1) / 2;
        *row = [0.0; ROW];
        let mut n = 0;
        for &v in x.iter().take(self.ntaps) {
            row[n] = v as f64;
            n += 1;
        }
        row[n] = 1.0;
        n += 1;
        if self.learn_target {
            for (i, &tv) in t.iter().enumerate().take(self.tlen) {
                if i != c {
                    row[n] = -(tv as f64);
                    n += 1;
                }
            }
            t[c] as f64
        } else {
            t.iter().zip(self.fixed_target.iter()).map(|(a, b)| (*a as f64) * (*b as f64)).sum()
        }
    }

    /// Whether [`Self::add_rows`] can be used (dimension fits a padded row).
    pub fn batched(&self) -> bool {
        self.dim <= ROW
    }

    /// Add many observations (rows from [`Self::fill_row`]). Same result as calling
    /// [`Self::add`] for each row in order: every accumulator receives the same products in
    /// the same order (`add` skips u_i = 0, here ±0 is added, which can at most flip the sign
    /// of an exactly-zero sum). The accumulation is register-blocked (4×8 tiles of R stay in
    /// registers over a chunk of rows that fits L1) and only the upper triangle is computed.
    pub fn add_rows(&mut self, rows: &[[f64; ROW]], d: &[f64]) {
        assert!(self.dim <= ROW && rows.len() == d.len());
        for (rc, dc) in rows.chunks(48).zip(d.chunks(48)) {
            self.add_rows_chunk(rc, dc);
        }
        self.mirror();
    }

    fn add_rows_chunk(&mut self, rows: &[[f64; ROW]], d: &[f64]) {
        let dim = self.dim;
        // 4×8 tiles over the upper triangle (tiles straddling the diagonal compute both
        // halves; the lower half equals the mirrored value bit for bit)
        let mut ib = 0;
        while ib < dim {
            let mut jb = ib / 8 * 8;
            while jb < dim {
                let mut acc = [[0f64; 8]; 4];
                for a in 0..4 {
                    for b in 0..8 {
                        let (i, j) = (ib + a, jb + b);
                        if i < dim && j < dim {
                            acc[a][b] = self.r[i * dim + j];
                        }
                    }
                }
                // (port-throughput bound: 8 mul + 8 add per row; wider tiles spill registers)
                tile_4x8(&mut acc, rows, ib, jb);
                for a in 0..4 {
                    for b in 0..8 {
                        let (i, j) = (ib + a, jb + b);
                        if i < dim && j < dim {
                            self.r[i * dim + j] = acc[a][b];
                        }
                    }
                }
                jb += 8;
            }
            ib += 4;
        }
        for (row, &dv) in rows.iter().zip(d) {
            for i in 0..dim {
                self.p[i] += row[i] * dv;
            }
        }
        self.count += rows.len();
    }

    /// Mirror the upper triangle into the lower one (after [`Self::add_rows`], whose tiles
    /// cover only j >= floor8(i)).
    fn mirror(&mut self) {
        let dim = self.dim;
        for i in 0..dim {
            for j in 0..i / 8 * 8 {
                self.r[i * dim + j] = self.r[j * dim + i];
            }
        }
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

#[cfg(test)]
mod batch_tests {
    use super::*;

    #[test]
    fn add_rows_matches_add() {
        let mut s = 0x1234_5678u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 2001) as f32 / 1000.0 - 1.0
        };
        let mut a = LsTrainer::new(25, 5, true, vec![0.3, 0.7, 1.0, 0.7, 0.3]);
        let mut b = a.clone();
        let mut rows = Vec::new();
        let mut d = Vec::new();
        for _ in 0..300 {
            let x: Vec<f32> = (0..25).map(|_| rnd()).collect();
            let t: Vec<f32> = (0..5).map(|_| (rnd() * 1.5).round().clamp(-1.0, 1.0)).collect();
            a.add(&x, &t);
            let mut row = [0f64; ROW];
            d.push(b.fill_row(&x, &t, &mut row));
            rows.push(row);
        }
        b.add_rows(&rows, &d);
        assert_eq!(a.count, b.count);
        assert_eq!(a.p, b.p);
        for (x, y) in a.r.iter().zip(&b.r) {
            assert!(x == y, "{x} vs {y}"); // == treats -0 and +0 alike
        }
    }
}

#[cfg(test)]
mod bench_train {
    use super::*;
    #[test]
    #[ignore]
    fn bench_add_rows() {
        let mut t = LsTrainer::new(25, 5, true, vec![0.3, 0.7, 1.0, 0.7, 0.3]);
        let rows: Vec<[f64; ROW]> = (0..775).map(|k| std::array::from_fn(|i| if i < 30 { ((k * 31 + i * 7) % 13) as f64 - 6.0 } else { 0.0 })).collect();
        let d: Vec<f64> = (0..775).map(|k| (k % 3) as f64 - 1.0).collect();
        let mut best = f64::INFINITY;
        for _ in 0..30 {
            let t0 = std::time::Instant::now();
            for _ in 0..20 {
                t.add_rows(std::hint::black_box(&rows), &d);
            }
            best = best.min(t0.elapsed().as_secs_f64() * 1e9 / (20.0 * 775.0));
        }
        println!("add_rows: {best:.1} ns/row");
    }
}

/// acc[a][b] += row[ib + a] * row[jb + b] over all rows, in row order (separate multiply
/// and add, exactly like the scalar loop). `ib <= ROW - 4`, `jb <= ROW - 8`.
fn tile_4x8(acc: &mut [[f64; 8]; 4], rows: &[[f64; ROW]], ib: usize, jb: usize) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: AVX2 is enabled for the whole build (cfg above).
    unsafe {
        return tile_4x8_avx2(acc, rows, ib, jb);
    }
    #[allow(unreachable_code)]
    for row in rows {
        let ui: &[f64; 4] = row[ib..ib + 4].try_into().unwrap();
        let uj: &[f64; 8] = row[jb..jb + 8].try_into().unwrap();
        for a in 0..4 {
            for b in 0..8 {
                acc[a][b] += ui[a] * uj[b];
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
fn tile_4x8_avx2(acc: &mut [[f64; 8]; 4], rows: &[[f64; ROW]], ib: usize, jb: usize) {
    use std::arch::x86_64::*;
    assert!(ib + 4 <= ROW && jb + 8 <= ROW);
    let ld = |s: &[f64]| -> __m256d {
        // SAFETY: callers pass bounds-checked 4-element slices.
        unsafe { _mm256_loadu_pd(s.as_ptr()) }
    };
    let mut c: [[__m256d; 2]; 4] = std::array::from_fn(|a| [ld(&acc[a][0..4]), ld(&acc[a][4..8])]);
    for row in rows {
        let j0 = ld(&row[jb..jb + 4]);
        let j1 = ld(&row[jb + 4..jb + 8]);
        for (a, ca) in c.iter_mut().enumerate() {
            let u = _mm256_set1_pd(row[ib + a]);
            ca[0] = _mm256_add_pd(ca[0], _mm256_mul_pd(u, j0));
            ca[1] = _mm256_add_pd(ca[1], _mm256_mul_pd(u, j1));
        }
    }
    for a in 0..4 {
        // SAFETY: bounds-checked 4-element slices.
        unsafe {
            _mm256_storeu_pd(acc[a][0..4].as_mut_ptr(), c[a][0]);
            _mm256_storeu_pd(acc[a][4..8].as_mut_ptr(), c[a][1]);
        }
    }
}
