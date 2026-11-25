//! Fused fractional resampling + T/2 equalizer.
//!
//! The read channel computes, for every bit k,
//! `y[k] = dc + g * sum_j w[j] * x2(P_k + (j - h) * r / 2)`, where `x2(q)` is the 8-tap
//! windowed-sinc interpolation of the input at fractional sample position `q`. Both steps
//! are linear, so for a given fractional phase of `P_k` they collapse into one FIR applied
//! straight to the input samples: `y[k] = dc + g * sum_i C_phase[i] * x[floor(P_k) - off + i]`.
//! The combined filters (64 phases × ~32 taps) are built per (equalizer taps, samples/bit)
//! and cached; they replace ~2×8 + 25 multiply-adds and two passes over an intermediate
//! buffer per bit with one contiguous 32-tap dot product.
//!
//! Differences to the two-step form: the bit-instant phase is quantized to 1/64 sample
//! (as each interpolated sample was before), the tap spacing uses `r` rounded to
//! 1/[`RQ`] samples/bit (≤ 1e-3 sample position error at the outer taps), and the
//! interpolation kernel is evaluated between table phases by linear interpolation.

use super::interp::{Interpolator, PHASES as IP_PHASES, TAPS as IP_TAPS};

/// Bit-instant phase resolution of the combined filters.
pub const PH: usize = 64;
/// Samples/bit quantization of the cached filters (1/RQ samples per bit): the tap spacing
/// error is at most h/(4·RQ) samples at the outermost taps (3e-3 for h = 12), below the
/// 1/128-sample phase quantization.
const RQ: f64 = 1000.0;
/// Cached filter sets per thread (two heads × a few r keys × design updates).
const CACHE: usize = 16;

thread_local! {
    /// Per-thread cache: entries depend only on (taps, r key), so results never depend on
    /// which thread or in which order blocks were decoded.
    static TLS: std::cell::RefCell<FusedFir> = std::cell::RefCell::new(FusedFir::new());
}

/// [`FusedFir::apply`] with the calling thread's filter cache.
#[allow(clippy::too_many_arguments)]
pub fn apply_cached(ip: &Interpolator, w: &[f32], x: &[f32], p0: f64, r: f64, dc: f32, g: f32, y: &mut [f32]) {
    TLS.with(|c| c.borrow_mut().apply(ip, w, x, p0, r, dc, g, y));
}

/// 8 floats on a 32-byte boundary (coefficient rows never straddle cache lines).
#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct A8([f32; 8]);

#[derive(Clone)]
struct Entry {
    w: Vec<f32>,
    rkey: i64,
    /// sample index of tap 0 relative to floor(P)
    off: isize,
    /// taps per phase (multiple of 8)
    nt: usize,
    tab: Vec<A8>,
    stamp: u64,
}

impl Entry {
    fn tab(&self) -> &[f32] {
        // SAFETY: A8 is repr(C) of [f32; 8] with no padding (size 32 = 8 floats), so the
        // Vec's buffer is 8*len contiguous, initialized f32s.
        unsafe { std::slice::from_raw_parts(self.tab.as_ptr() as *const f32, self.tab.len() * 8) }
    }
}

#[derive(Clone, Default)]
pub struct FusedFir {
    entries: Vec<Entry>,
    clock: u64,
}

impl FusedFir {
    pub fn new() -> Self {
        Self::default()
    }

    fn entry(&mut self, ip: &Interpolator, w: &[f32], r: f64) -> usize {
        let rkey = (r * RQ).round() as i64;
        self.clock += 1;
        if let Some(i) = self.entries.iter().position(|e| e.rkey == rkey && e.w == w) {
            self.entries[i].stamp = self.clock;
            return i;
        }
        let _p = crate::prof::scope(crate::prof::Stage::FirBuild);
        let e = build(ip, w, rkey as f64 / RQ, self.clock);
        if self.entries.len() < CACHE {
            self.entries.push(e);
            self.entries.len() - 1
        } else {
            let i = (0..self.entries.len()).min_by_key(|&i| self.entries[i].stamp).unwrap();
            self.entries[i] = e;
            i
        }
    }

    /// `y[k] = dc + g * sum_j w[j] * x2(p0 + k*r + (j - h)*r/2)` for k in 0..y.len(),
    /// h = (w.len()-1)/2; input samples outside `x` read as 0.
    #[allow(clippy::too_many_arguments)]
    pub fn apply(&mut self, ip: &Interpolator, w: &[f32], x: &[f32], p0: f64, r: f64, dc: f32, g: f32, y: &mut [f32]) {
        let ei = self.entry(ip, w, r);
        let e = &self.entries[ei];
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        // SAFETY: AVX2 and FMA are enabled for the whole build (cfg above).
        let k0 = unsafe { apply_avx2(e, x, p0, r, dc, g, y) };
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
        let k0 = 0;
        for (k, yk) in y.iter_mut().enumerate().skip(k0) {
            let (b, p) = phase(p0 + k as f64 * r);
            let c = &e.tab()[p * e.nt..(p + 1) * e.nt];
            let i0 = b - e.off;
            let mut acc = 0.0f32;
            if i0 >= 0 && i0 as usize + e.nt <= x.len() {
                for (s, cv) in x[i0 as usize..i0 as usize + e.nt].iter().zip(c) {
                    acc += s * cv;
                }
            } else {
                for (t, cv) in c.iter().enumerate() {
                    let i = i0 + t as isize;
                    if i >= 0 && (i as usize) < x.len() {
                        acc += x[i as usize] * cv;
                    }
                }
            }
            *yk = dc + g * acc;
        }
    }
}

/// (floor(P), phase index in 0..PH) of a bit instant, phase rounded to nearest.
#[inline]
fn phase(pos: f64) -> (isize, usize) {
    let fl = pos.floor();
    let p = ((pos - fl) * PH as f64 + 0.5) as usize;
    if p >= PH { (fl as isize + 1, 0) } else { (fl as isize, p) }
}

fn build(ip: &Interpolator, w: &[f32], rr: f64, stamp: u64) -> Entry {
    let h = (w.len() - 1) / 2;
    let half = h as f64 * rr / 2.0;
    let lead = IP_TAPS as isize / 2 - 1; // interpolator taps before floor(q)
    let lo = (-half).floor() as isize - lead;
    let hi = ((PH - 1) as f64 / PH as f64 + half).floor() as isize - lead + IP_TAPS as isize - 1;
    let off = -lo;
    let nt = ((hi - lo + 1) as usize).div_ceil(8) * 8;
    let mut acc = vec![0f64; PH * nt];
    for p in 0..PH {
        let phi = p as f64 / PH as f64;
        let row = &mut acc[p * nt..(p + 1) * nt];
        for (j, &wj) in w.iter().enumerate() {
            let q = phi + (j as f64 - h as f64) * rr / 2.0;
            let fl = q.floor();
            let k = ip.kernel(q - fl);
            for (t, kv) in k.iter().enumerate() {
                let rel = fl as isize - lead + t as isize;
                row[(rel + off) as usize] += wj as f64 * kv;
            }
        }
    }
    let tab = acc.chunks_exact(8).map(|c| A8(std::array::from_fn(|i| c[i] as f32))).collect();
    Entry { w: w.to_vec(), rkey: (rr * RQ).round() as i64, off, nt, tab, stamp }
}

/// Groups of 8 bits whose windows lie inside `x`: per bit, `nt/8` FMAs of contiguous input
/// against the phase's coefficient row; the 8 partial-sum vectors are transposed and added.
/// Returns the first bit not handled.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[target_feature(enable = "avx2,fma")]
fn apply_avx2(e: &Entry, x: &[f32], p0: f64, r: f64, dc: f32, g: f32, y: &mut [f32]) -> usize {
    match e.nt / 8 {
        3 => apply_avx2_n::<3>(e, x, p0, r, dc, g, y),
        4 => apply_avx2_n::<4>(e, x, p0, r, dc, g, y),
        5 => apply_avx2_n::<5>(e, x, p0, r, dc, g, y),
        6 => apply_avx2_n::<6>(e, x, p0, r, dc, g, y),
        _ => 0,
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[target_feature(enable = "avx2,fma")]
fn apply_avx2_n<const NV: usize>(e: &Entry, x: &[f32], p0: f64, r: f64, dc: f32, g: f32, y: &mut [f32]) -> usize {
    use std::arch::x86_64::*;
    let nt = 8 * NV;
    let (vdc, vg) = (_mm256_set1_ps(dc), _mm256_set1_ps(g));
    // positions must stay in i32 range for the index conversion below
    if !(p0.abs() < 1e9 && (p0 + y.len() as f64 * r).abs() < 1e9) {
        return 0;
    }
    let (vp0, vr) = (_mm256_set1_pd(p0), _mm256_set1_pd(r));
    let (vph, vhalf) = (_mm256_set1_pd(PH as f64), _mm256_set1_pd(0.5));
    let (lim_lo, lim_hi) = (e.off as i64, x.len() as i64 - nt as i64 + e.off as i64);
    let tab = e.tab();
    let mut k = 0;
    while k + 8 <= y.len() {
        // phase math for 8 bits (same operations as `phase`)
        let mut b_i = [0i32; 8];
        let mut p_i = [0i32; 8];
        for hh in 0..2 {
            let b = (k + 4 * hh) as f64;
            let kv = _mm256_setr_pd(b, b + 1.0, b + 2.0, b + 3.0);
            let pos = _mm256_add_pd(vp0, _mm256_mul_pd(kv, vr));
            let fl = _mm256_floor_pd(pos);
            let pi = _mm256_cvttpd_epi32(_mm256_add_pd(_mm256_mul_pd(_mm256_sub_pd(pos, fl), vph), vhalf));
            let fi = _mm256_cvttpd_epi32(fl);
            // SAFETY: bounds-checked 4-int slices.
            unsafe {
                _mm_storeu_si128(b_i[4 * hh..4 * hh + 4].as_mut_ptr() as *mut __m128i, fi);
                _mm_storeu_si128(p_i[4 * hh..4 * hh + 4].as_mut_ptr() as *mut __m128i, pi);
            }
        }
        let mut idx = [(0usize, 0usize); 8];
        for l in 0..8 {
            let (mut b, mut p) = (b_i[l] as i64, p_i[l] as usize);
            if p >= PH {
                b += 1;
                p = 0;
            }
            if b < lim_lo || b > lim_hi {
                return k;
            }
            idx[l] = ((b - lim_lo) as usize, p * nt);
        }
        let mut acc = [_mm256_setzero_ps(); 8];
        for (l, a) in acc.iter_mut().enumerate() {
            let s = &x[idx[l].0..idx[l].0 + nt];
            let c = &tab[idx[l].1..idx[l].1 + nt];
            let mut v = _mm256_setzero_ps();
            for q in 0..NV {
                // SAFETY: `s` and `c` are bounds-checked slices of 8*NV floats.
                unsafe {
                    v = _mm256_fmadd_ps(_mm256_loadu_ps(s.as_ptr().add(8 * q)), _mm256_loadu_ps(c.as_ptr().add(8 * q)), v);
                }
            }
            *a = v;
        }
        let t = super::interp::transpose8(acc);
        let mut sum = _mm256_setzero_ps();
        for v in t {
            sum = _mm256_add_ps(sum, v);
        }
        let out = _mm256_fmadd_ps(sum, vg, vdc);
        let dst = &mut y[k..k + 8];
        // SAFETY: bounds-checked 8-float slice.
        unsafe { _mm256_storeu_ps(dst.as_mut_ptr(), out) };
        k += 8;
    }
    k
}

const _: () = assert!(IP_PHASES == 64);

#[cfg(test)]
mod tests {
    use super::*;

    fn two_step(ip: &Interpolator, w: &[f32], x: &[f32], p0: f64, r: f64, dc: f32, g: f32, n: usize) -> Vec<f32> {
        let h = (w.len() - 1) / 2;
        (0..n)
            .map(|k| {
                let pk = p0 + k as f64 * r;
                let mut acc = 0.0f64;
                for (j, &wj) in w.iter().enumerate() {
                    acc += wj as f64 * ip.at(x, pk + (j as f64 - h as f64) * r / 2.0) as f64;
                }
                dc + g * acc as f32
            })
            .collect()
    }

    #[test]
    fn matches_two_step() {
        let ip = Interpolator::new();
        // band-limited test signal (content well below the T/2 Nyquist rate)
        let x: Vec<f32> = (0..6000).map(|n| ((n as f32 * 0.37).sin() + 0.3 * (n as f32 * 1.21).cos()) * 0.7).collect();
        let w: Vec<f32> = (0..25).map(|j| if j == 12 { 1.0 } else { 0.08 * ((j as f32) * 0.9).sin() / (1.0 + (j as f32 - 12.0).abs()) }).collect();
        let mut f = FusedFir::new();
        for (p0, r) in [(-30.2, 1.91131), (40.77, 1.9102), (100.0, 1.911), (3000.1, 1.95), (500.3, 0.9561), (700.0, 3.82)] {
            let n = 700;
            let want = two_step(&ip, &w, &x, p0, r, 0.01, 1.3, n);
            let mut y = vec![0f32; n];
            f.apply(&ip, &w, &x, p0, r, 0.01, 1.3, &mut y);
            let (mut se, mut sp) = (0.0f64, 0.0f64);
            for k in 0..n {
                se += ((y[k] - want[k]) as f64).powi(2);
                sp += (want[k] as f64).powi(2);
            }
            let snr = 10.0 * (sp / se.max(1e-30)).log10();
            assert!(snr > 45.0, "p0 {p0} r {r}: fused vs two-step SNR {snr:.1} dB");
        }
    }

    #[test]
    #[ignore]
    fn bench_fused() {
        let ip = Interpolator::new();
        let x: Vec<f32> = (0..4000).map(|n| (n as f32 * 0.37).sin()).collect();
        let w: Vec<f32> = (0..25).map(|j| if j == 12 { 1.0 } else { 0.05 }).collect();
        let mut f = FusedFir::new();
        let mut y = vec![0f32; 774];
        let mut best = f64::INFINITY;
        for _ in 0..20 {
            let t0 = std::time::Instant::now();
            for _ in 0..1000 {
                f.apply(&ip, &w, std::hint::black_box(&x), 100.3, 1.9113, 0.0, 1.0, &mut y);
            }
            best = best.min(t0.elapsed().as_secs_f64() * 1e6 / 1000.0);
        }
        println!("fused resample+eq: {best:.2} us per 774-bit block");
    }
}
