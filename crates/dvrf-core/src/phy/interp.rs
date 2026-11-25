//! Fractional-delay interpolation (windowed-sinc polyphase, 8 taps, 64 phases).

pub const TAPS: usize = 8;
pub const PHASES: usize = 64;
const HALF: isize = (TAPS / 2) as isize;

#[derive(Clone)]
pub struct Interpolator {
    table: Vec<[f32; TAPS]>, // PHASES + 1 rows
}

impl Default for Interpolator {
    fn default() -> Self {
        Self::new()
    }
}

impl Interpolator {
    pub fn new() -> Self {
        let mut table = Vec::with_capacity(PHASES + 1);
        for p in 0..=PHASES {
            let mu = p as f64 / PHASES as f64;
            let mut row = [0f32; TAPS];
            let mut sum = 0.0;
            for (t, r) in row.iter_mut().enumerate() {
                // tap t corresponds to sample offset (t - HALF + 1) relative to floor(x)
                let d = (t as f64 - (HALF as f64 - 1.0)) - mu;
                let sinc = if d.abs() < 1e-12 { 1.0 } else { (std::f64::consts::PI * d).sin() / (std::f64::consts::PI * d) };
                // Kaiser-ish (Blackman) window over +-HALF
                let wx = (d / (HALF as f64)).clamp(-1.0, 1.0);
                let w = 0.42 + 0.5 * (std::f64::consts::PI * wx).cos() + 0.08 * (2.0 * std::f64::consts::PI * wx).cos();
                let v = sinc * w;
                *r = v as f32;
                sum += v;
            }
            for r in row.iter_mut() {
                *r /= sum as f32;
            }
            table.push(row);
        }
        Interpolator { table }
    }

    /// Kernel weights for fractional offset `mu` in [0, 1) (same tap layout as a table
    /// row), linearly interpolated between the table phases.
    pub fn kernel(&self, mu: f64) -> [f64; TAPS] {
        let u = (mu * PHASES as f64).clamp(0.0, PHASES as f64);
        let i = (u as usize).min(PHASES - 1);
        let f = u - i as f64;
        let (a, b) = (&self.table[i], &self.table[i + 1]);
        std::array::from_fn(|t| a[t] as f64 * (1.0 - f) + b[t] as f64 * f)
    }

    /// Phase-averaged kernel autocorrelation `c[d] = mean_mu sum_t k_mu[t] k_mu[t+d]`:
    /// for samples interpolated at uniformly distributed fractional positions,
    /// `E[x2^2] = c[0] R(0) + 2 sum_{d>0} c[d] R(d)` with `R` the input autocorrelation.
    pub fn power_weights(&self) -> [f64; TAPS] {
        let mut c = [0f64; TAPS];
        for row in &self.table[..PHASES] {
            for (d, cd) in c.iter_mut().enumerate() {
                for t in 0..TAPS - d {
                    *cd += row[t] as f64 * row[t + d] as f64;
                }
            }
        }
        c.map(|v| v / PHASES as f64)
    }

    /// Value of `x` at fractional index `pos`. Out-of-range samples read as 0.
    #[inline]
    pub fn at(&self, x: &[f32], pos: f64) -> f32 {
        let fl = pos.floor();
        let i0 = fl as isize - (HALF - 1);
        let mu = pos - fl;
        let row = &self.table[(mu * PHASES as f64 + 0.5) as usize];
        if i0 >= 0 && (i0 as usize + TAPS) <= x.len() {
            let s = &x[i0 as usize..i0 as usize + TAPS];
            let mut acc = 0.0f32;
            for t in 0..TAPS {
                acc += s[t] * row[t];
            }
            acc
        } else {
            let mut acc = 0.0f32;
            for (t, r) in row.iter().enumerate() {
                let i = i0 + t as isize;
                if i >= 0 && (i as usize) < x.len() {
                    acc += x[i as usize] * r;
                }
            }
            acc
        }
    }

    /// Fill `out[n] = x(start + n*step)`. Bit-exact with [`Self::at`] per output.
    pub fn resample(&self, x: &[f32], start: f64, step: f64, out: &mut [f32]) {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        // SAFETY: AVX2 is enabled for the whole build (cfg above).
        let n0 = unsafe { self.resample_avx2(x, start, step, out) };
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        let n0 = 0;
        for (n, o) in out.iter_mut().enumerate().skip(n0) {
            *o = self.at(x, start + n as f64 * step);
        }
    }

    /// Groups of 8 outputs whose windows lie fully inside `x`: one 8-sample load and one
    /// table-row load per output, the 8×8 products are transposed so each output is summed
    /// in the same (sequential) order as [`Self::at`]. Returns the first output index not
    /// handled; the caller finishes the rest (and everything if a window leaves `x`).
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    fn resample_avx2(&self, x: &[f32], start: f64, step: f64, out: &mut [f32]) -> usize {
        use std::arch::x86_64::*;
        let mut n = 0;
        let (vstart, vstep) = (_mm256_set1_pd(start), _mm256_set1_pd(step));
        let (vph, vhalf) = (_mm256_set1_pd(PHASES as f64), _mm256_set1_pd(0.5));
        // positions must stay in i32 range for the index conversion below
        if !(start.abs() < 1e9 && (start + out.len() as f64 * step).abs() < 1e9) {
            return 0;
        }
        while n + 8 <= out.len() {
            // index math for 8 outputs, same operations as `at` (mul, add, floor, truncate)
            let mut fl_i = [0i32; 8];
            let mut row_i = [0i32; 8];
            for h in 0..2 {
                let b = (n + 4 * h) as f64;
                let nv = _mm256_setr_pd(b, b + 1.0, b + 2.0, b + 3.0);
                let pos = _mm256_add_pd(vstart, _mm256_mul_pd(nv, vstep));
                let fl = _mm256_floor_pd(pos);
                let mu = _mm256_sub_pd(pos, fl);
                let ri = _mm256_cvttpd_epi32(_mm256_add_pd(_mm256_mul_pd(mu, vph), vhalf));
                let fi = _mm256_cvttpd_epi32(fl);
                // SAFETY: bounds-checked 4-int slices.
                unsafe {
                    _mm_storeu_si128(fl_i[4 * h..4 * h + 4].as_mut_ptr() as *mut __m128i, fi);
                    _mm_storeu_si128(row_i[4 * h..4 * h + 4].as_mut_ptr() as *mut __m128i, ri);
                }
            }
            let mut p = [_mm256_setzero_ps(); 8];
            for (l, pl) in p.iter_mut().enumerate() {
                let i0 = fl_i[l] as isize - (HALF - 1);
                let row = &self.table[row_i[l] as usize];
                if i0 < 0 || i0 as usize + TAPS > x.len() {
                    return n;
                }
                let s = &x[i0 as usize..i0 as usize + TAPS];
                // SAFETY: `s` and `row` are bounds-checked 8-float slices.
                unsafe {
                    *pl = _mm256_mul_ps(_mm256_loadu_ps(s.as_ptr()), _mm256_loadu_ps(row.as_ptr()));
                }
            }
            let t = transpose8(p);
            let mut acc = _mm256_setzero_ps();
            for v in t {
                acc = _mm256_add_ps(acc, v);
            }
            let dst = &mut out[n..n + 8];
            // SAFETY: bounds-checked 8-float slice.
            unsafe { _mm256_storeu_ps(dst.as_mut_ptr(), acc) };
            n += 8;
        }
        n
    }
}

/// 8×8 transpose of AVX vectors (`r[i]` lane `j` -> result `[j]` lane `i`).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
pub(crate) fn transpose8(r: [std::arch::x86_64::__m256; 8]) -> [std::arch::x86_64::__m256; 8] {
    use std::arch::x86_64::*;
    let t0 = _mm256_unpacklo_ps(r[0], r[1]);
    let t1 = _mm256_unpackhi_ps(r[0], r[1]);
    let t2 = _mm256_unpacklo_ps(r[2], r[3]);
    let t3 = _mm256_unpackhi_ps(r[2], r[3]);
    let t4 = _mm256_unpacklo_ps(r[4], r[5]);
    let t5 = _mm256_unpackhi_ps(r[4], r[5]);
    let t6 = _mm256_unpacklo_ps(r[6], r[7]);
    let t7 = _mm256_unpackhi_ps(r[6], r[7]);
    let u0 = _mm256_shuffle_ps::<0x44>(t0, t2);
    let u1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
    let u2 = _mm256_shuffle_ps::<0x44>(t1, t3);
    let u3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
    let u4 = _mm256_shuffle_ps::<0x44>(t4, t6);
    let u5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
    let u6 = _mm256_shuffle_ps::<0x44>(t5, t7);
    let u7 = _mm256_shuffle_ps::<0xEE>(t5, t7);
    [
        _mm256_permute2f128_ps::<0x20>(u0, u4),
        _mm256_permute2f128_ps::<0x20>(u1, u5),
        _mm256_permute2f128_ps::<0x20>(u2, u6),
        _mm256_permute2f128_ps::<0x20>(u3, u7),
        _mm256_permute2f128_ps::<0x31>(u0, u4),
        _mm256_permute2f128_ps::<0x31>(u1, u5),
        _mm256_permute2f128_ps::<0x31>(u2, u6),
        _mm256_permute2f128_ps::<0x31>(u3, u7),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resample_matches_at() {
        let ip = Interpolator::new();
        let x: Vec<f32> = (0..3000).map(|n| ((n as f32 * 0.37).sin() + 0.3 * (n as f32 * 1.91).cos()) * 0.7).collect();
        for (start, step) in [(-20.3, 0.9551), (5.77, 0.95), (100.0, 1.0), (2500.1, 0.97)] {
            let mut out = vec![0f32; 700];
            ip.resample(&x, start, step, &mut out);
            for (n, o) in out.iter().enumerate() {
                assert_eq!(o.to_bits(), ip.at(&x, start + n as f64 * step).to_bits(), "n {n}");
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_resample() {
        let ip = Interpolator::new();
        let x: Vec<f32> = (0..4000).map(|n| (n as f32 * 0.37).sin()).collect();
        let mut out = vec![0f32; 1650];
        let mut best = [f64::INFINITY; 2];
        for _ in 0..20 {
            for w in 0..2 {
                let t0 = std::time::Instant::now();
                for _ in 0..1000 {
                    if w == 0 {
                        ip.resample(std::hint::black_box(&x), 100.3, 0.9551, &mut out);
                    } else {
                        for (n, o) in out.iter_mut().enumerate() {
                            *o = ip.at(std::hint::black_box(&x), 100.3 + n as f64 * 0.9551);
                        }
                    }
                }
                best[w] = best[w].min(t0.elapsed().as_secs_f64() * 1e9 / (1000.0 * out.len() as f64));
            }
        }
        println!("resample ns/output: fast {:.2} scalar {:.2}", best[0], best[1]);
    }
    #[test]
    fn power_weights_predict_x2_energy() {
        let ip = Interpolator::new();
        let c = ip.power_weights();
        println!("power weights {c:?}");
        // white noise and a band-limited tone: predicted vs measured interpolated energy
        let mut s = 1u64;
        let noise: Vec<f32> = (0..20000)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
            })
            .collect();
        let tone: Vec<f32> = (0..20000).map(|n| (n as f32 * 0.9).sin()).collect();
        for x in [&noise, &tone] {
            let mut x2 = vec![0f32; 15000];
            ip.resample(x, 100.0, 0.9556, &mut x2);
            let meas = x2.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x2.len() as f64;
            let r = |d: usize| (100..14500).map(|i| x[i] as f64 * x[i + d] as f64).sum::<f64>() / 14400.0;
            let pred = c[0] * r(0) + 2.0 * (1..TAPS).map(|d| c[d] * r(d)).sum::<f64>();
            println!("measured {meas:.5} predicted {pred:.5} raw {:.5}", r(0));
            assert!((pred / meas - 1.0).abs() < 0.02);
        }
    }

    #[test]
    fn sine_accuracy() {
        let ip = Interpolator::new();
        let f = 0.22; // cycles/sample (~17.6 MHz at 80 MSPS)
        let x: Vec<f32> = (0..400).map(|n| (2.0 * std::f64::consts::PI * f * n as f64).sin() as f32).collect();
        let mut maxe = 0.0f64;
        for k in 0..1000 {
            let pos = 50.0 + k as f64 * 0.2873;
            let want = (2.0 * std::f64::consts::PI * f * pos).sin();
            maxe = maxe.max((ip.at(&x, pos) as f64 - want).abs());
        }
        assert!(maxe < 0.03, "max err {maxe}");
    }
}
