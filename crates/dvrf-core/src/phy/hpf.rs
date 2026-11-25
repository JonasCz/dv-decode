//! Biquad high-pass used for DC / low-frequency removal ahead of the read channel.


#[derive(Clone, Debug)]
pub struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    /// 2nd-order Butterworth high-pass, cutoff `fc` (Hz) at sample rate `fs` (Hz).
    pub fn highpass(fc: f64, fs: f64) -> Self {
        let w0 = 2.0 * std::f64::consts::PI * fc / fs;
        let q = std::f64::consts::FRAC_1_SQRT_2;
        let alpha = w0.sin() / (2.0 * q);
        let cw = w0.cos();
        let a0 = 1.0 + alpha;
        Biquad {
            b0: ((1.0 + cw) / 2.0 / a0) as f32,
            b1: (-(1.0 + cw) / a0) as f32,
            b2: ((1.0 + cw) / 2.0 / a0) as f32,
            a1: (-2.0 * cw / a0) as f32,
            a2: ((1.0 - alpha) / a0) as f32,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// Filter `x - x0` from zero state into `out` (resized to `x.len()`), as if processed
    /// in one sequential pass, but split into `LANES` segments that run interleaved (the
    /// recursion is latency bound; independent lanes vectorize). Every segment but the first
    /// starts `warmup` samples early from zero state, so its output deviates from the
    /// sequential filter by the decayed start transient only (choose `warmup` so the poles'
    /// decay makes that negligible, see [`Biquad::warmup_samples`]).
    pub fn process_lanes<T: super::Sample>(&self, x: &[T], x0: f32, warmup: usize, out: &mut Vec<f32>) {
        const LANES: usize = 16;
        let n = x.len();
        out.clear();
        out.resize(n, 0.0);
        let seg = n.div_ceil(LANES).max(1);
        if n < 4 * LANES * warmup.max(1) {
            // short input: plain sequential filter
            let mut f = self.clone();
            f.z1 = 0.0;
            f.z2 = 0.0;
            for (o, &v) in out.iter_mut().zip(x) {
                *o = v.f() - x0;
            }
            f.process(out);
            return;
        }
        let (b0, b1, b2, a1, a2) = (self.b0, self.b1, self.b2, self.a1, self.a2);
        let mut z1 = [0f32; LANES];
        let mut z2 = [0f32; LANES];
        // lane l consumes position p = l*seg - warmup + t at step t (zero input before 0 and
        // after n), and writes outputs for its own segment only
        let steps = seg + warmup;
        let step = |inp: &[f32; LANES], z1: &mut [f32; LANES], z2: &mut [f32; LANES]| -> [f32; LANES] {
            let mut o = [0f32; LANES];
            for l in 0..LANES {
                let i = inp[l];
                o[l] = b0 * i + z1[l];
                z1[l] = b1 * i - a1 * o[l] + z2[l];
                z2[l] = b2 * i - a2 * o[l];
            }
            o
        };
        // branch-free middle: all lanes read inside x and write their own segment
        // (t >= warmup and the last lane's position < n)
        let t_mid0 = warmup;
        let t_mid1 = (n + warmup).saturating_sub((LANES - 1) * seg).clamp(t_mid0, steps);
        let mut t = 0;
        while t < steps {
            if t == t_mid0 && t_mid1 > t_mid0 {
                const B: usize = 8;
                #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                {
                    // SAFETY: AVX2 is enabled for the whole build (cfg above).
                    t = unsafe { mid_avx2([b0, b1, b2, a1, a2], x, x0, seg, warmup, t, t_mid1, &mut z1, &mut z2, out) };
                }
                while t + B <= t_mid1 {
                    // B steps for all lanes: contiguous B-sample slices per lane
                    let mut blk = [[0f32; B]; LANES];
                    for (l, b) in blk.iter_mut().enumerate() {
                        let p = l * seg + t - warmup;
                        for (d, &v) in b.iter_mut().zip(&x[p..p + B]) {
                            *d = v.f();
                        }
                    }
                    let mut res = [[0f32; B]; LANES];
                    for s in 0..B {
                        let inp: [f32; LANES] = std::array::from_fn(|l| blk[l][s] - x0);
                        let o = step(&inp, &mut z1, &mut z2);
                        for l in 0..LANES {
                            res[l][s] = o[l];
                        }
                    }
                    for (l, r) in res.iter().enumerate() {
                        let p = l * seg + t - warmup;
                        out[p..p + B].copy_from_slice(r);
                    }
                    t += B;
                }
                if t >= steps {
                    break;
                }
            }
            let mut inp = [0f32; LANES];
            for (l, v) in inp.iter_mut().enumerate() {
                let p = (l * seg + t) as isize - warmup as isize;
                if p >= 0 && (p as usize) < n {
                    *v = x[p as usize].f() - x0;
                }
            }
            let o = step(&inp, &mut z1, &mut z2);
            if t >= warmup {
                for (l, &v) in o.iter().enumerate() {
                    let p = l * seg + t - warmup;
                    if p < n {
                        out[p] = v;
                    }
                }
            }
            t += 1;
        }
    }

    /// Samples after which the start transient has decayed by ~e^-24 (relative), from the
    /// pole radius.
    pub fn warmup_samples(&self) -> usize {
        // poles of 1 + a1 z^-1 + a2 z^-2: |p|^2 = a2 for a complex pair; for real poles take
        // the larger root
        let (a1, a2) = (self.a1 as f64, self.a2 as f64);
        let disc = a1 * a1 - 4.0 * a2;
        let r = if disc < 0.0 { a2.sqrt() } else { ((-a1).abs() + disc.sqrt()) / 2.0 };
        if r >= 1.0 {
            return usize::MAX / 4;
        }
        (24.0 / -(r.ln())).ceil() as usize
    }

    /// Filter in place (transposed direct form II), state carries across calls.
    pub fn process(&mut self, x: &mut [f32]) {
        let (b0, b1, b2, a1, a2) = (self.b0, self.b1, self.b2, self.a1, self.a2);
        let (mut z1, mut z2) = (self.z1, self.z2);
        for v in x.iter_mut() {
            let i = *v;
            let o = b0 * i + z1;
            z1 = b1 * i - a1 * o + z2;
            z2 = b2 * i - a2 * o;
            *v = o;
        }
        self.z1 = z1;
        self.z2 = z2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn removes_dc() {
        let mut f = Biquad::highpass(150e3, 80e6);
        let mut x = vec![1.0f32; 200_000];
        f.process(&mut x);
        assert!(x[199_999].abs() < 1e-3);
    }

    #[test]
    fn lanes_match_sequential() {
        let f = Biquad::highpass(150e3, 80e6);
        let x: Vec<f32> = (0..300_000).map(|n| 0.3 + (n as f32 * 0.41).sin() * 0.5 + (n as f32 * 1e-4).sin() * 0.2).collect();
        let x0 = x[0];
        let mut seq: Vec<f32> = x.iter().map(|v| v - x0).collect();
        f.clone().process(&mut seq);
        let mut out = Vec::new();
        f.process_lanes(&x, x0, f.warmup_samples(), &mut out);
        let worst = seq.iter().zip(&out).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        // f32 roundoff of the near-unity poles accumulates differently per start point
        assert!(worst < 1e-4, "max deviation {worst}");
        assert_eq!(seq[..1000], out[..1000]);
    }

    #[test]
    #[ignore]
    fn bench_hpf() {
        let f = Biquad::highpass(150e3, 80e6);
        let x: Vec<f32> = (0..280_000).map(|n| (n as f32 * 0.41).sin()).collect();
        let mut out = Vec::new();
        let mut v = x.clone();
        let mut best = [f64::INFINITY; 2];
        for _ in 0..20 {
            let t0 = std::time::Instant::now();
            f.process_lanes(std::hint::black_box(&x), 0.0, f.warmup_samples(), &mut out);
            best[0] = best[0].min(t0.elapsed().as_secs_f64() * 1e9 / x.len() as f64);
            v.copy_from_slice(&x);
            let t0 = std::time::Instant::now();
            f.clone().process(std::hint::black_box(&mut v));
            best[1] = best[1].min(t0.elapsed().as_secs_f64() * 1e9 / x.len() as f64);
        }
        let xi: Vec<i16> = x.iter().map(|v| (v * 20000.0) as i16).collect();
        let mut bi = f64::INFINITY;
        for _ in 0..20 {
            let t0 = std::time::Instant::now();
            f.process_lanes(std::hint::black_box(&xi), 0.0, f.warmup_samples(), &mut out);
            bi = bi.min(t0.elapsed().as_secs_f64() * 1e9 / x.len() as f64);
        }
        println!("hpf ns/sample: lanes {:.2} (i16 input {bi:.2}) sequential {:.2}", best[0], best[1]);
    }
}

/// Middle section of [`Biquad::process_lanes`] (16 lanes, blocks of 8 steps) with AVX2:
/// per lane 8 consecutive samples are converted and transposed so each step updates two
/// 8-lane vectors; outputs are transposed back. Same operations in the same order as the
/// scalar `step` (separate multiply / add), so results are bit-identical. Returns the next
/// step index.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
fn mid_avx2<T: super::Sample>(c: [f32; 5], x: &[T], x0: f32, seg: usize, warmup: usize, mut t: usize, t1: usize, z1: &mut [f32; 16], z2: &mut [f32; 16], out: &mut [f32]) -> usize {
    use std::arch::x86_64::*;
    use super::interp::transpose8;
    let [b0, b1, b2, a1, a2] = c.map(|v| _mm256_set1_ps(v));
    let vx0 = _mm256_set1_ps(x0);
    // SAFETY (all loads/stores below): bounds-checked slices / local arrays of 8 floats.
    let (mut z1a, mut z1b, mut z2a, mut z2b) = unsafe { (_mm256_loadu_ps(z1.as_ptr()), _mm256_loadu_ps(z1[8..].as_ptr()), _mm256_loadu_ps(z2.as_ptr()), _mm256_loadu_ps(z2[8..].as_ptr())) };
    while t + 8 <= t1 {
        let mut r = [_mm256_setzero_ps(); 16];
        for (l, rl) in r.iter_mut().enumerate() {
            let p = l * seg + t - warmup;
            *rl = _mm256_sub_ps(T::load8(&x[p..p + 8]), vx0);
        }
        let ia = transpose8(r[..8].try_into().unwrap());
        let ib = transpose8(r[8..].try_into().unwrap());
        let mut oa = [_mm256_setzero_ps(); 8];
        let mut ob = [_mm256_setzero_ps(); 8];
        for s in 0..8 {
            // o = b0*i + z1; z1 = b1*i - a1*o + z2; z2 = b2*i - a2*o
            let o = _mm256_add_ps(_mm256_mul_ps(b0, ia[s]), z1a);
            z1a = _mm256_add_ps(_mm256_sub_ps(_mm256_mul_ps(b1, ia[s]), _mm256_mul_ps(a1, o)), z2a);
            z2a = _mm256_sub_ps(_mm256_mul_ps(b2, ia[s]), _mm256_mul_ps(a2, o));
            oa[s] = o;
            let o = _mm256_add_ps(_mm256_mul_ps(b0, ib[s]), z1b);
            z1b = _mm256_add_ps(_mm256_sub_ps(_mm256_mul_ps(b1, ib[s]), _mm256_mul_ps(a1, o)), z2b);
            z2b = _mm256_sub_ps(_mm256_mul_ps(b2, ib[s]), _mm256_mul_ps(a2, o));
            ob[s] = o;
        }
        let pa = transpose8(oa);
        let pb = transpose8(ob);
        for l in 0..16 {
            let p = l * seg + t - warmup;
            let v = if l < 8 { pa[l] } else { pb[l - 8] };
            let dst = &mut out[p..p + 8];
            unsafe { _mm256_storeu_ps(dst.as_mut_ptr(), v) };
        }
        t += 8;
    }
    unsafe {
        _mm256_storeu_ps(z1.as_mut_ptr(), z1a);
        _mm256_storeu_ps(z1[8..].as_mut_ptr(), z1b);
        _mm256_storeu_ps(z2.as_mut_ptr(), z2a);
        _mm256_storeu_ps(z2[8..].as_mut_ptr(), z2b);
    }
    t
}
