//! Input signal domain: raw head read-back vs. an already integrated (NRZ / magnetization
//! domain) signal, e.g. a deck's post-equalization testpoint.
//!
//! The read channel expects the head signal (transition / derivative domain; the learned GPR
//! target ≈ [0.3 0.7 1 0.7 0.3] lives there). An NRZ-domain capture is mapped back by a
//! difference over ≈ one channel bit: `y[n] = (x[n] - x[n-k]) / 2`, `k = round(fs / f_ch)`.
//! The two domains are told apart by the kurtosis of the high-passed signal: an NRZ signal is
//! bimodal (≈ ±A, kurtosis ≈ 1.9), the head signal is peaky (2.5 … 3.0 measured).

use super::hpf::Biquad;

/// Channel bit rate (Hz), both DV systems and HDV.
pub const CHANNEL_BIT_RATE: f64 = 41.85e6;

/// Kurtosis below this: NRZ-domain input (measured: testpoint 1.91; head RF 2.5 … 3.0).
pub const NRZ_KURTOSIS_THRESHOLD: f64 = 2.2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputDomain {
    /// raw head read-back (transition domain): fed to the decoder as is
    Head,
    /// integrated / NRZ domain (post-EQ testpoint): differentiated first
    Nrz,
}

impl InputDomain {
    pub fn name(self) -> &'static str {
        match self {
            InputDomain::Head => "head",
            InputDomain::Nrz => "nrz",
        }
    }

    /// Decision from a kurtosis value (see [`input_kurtosis`]).
    pub fn from_kurtosis(k: f64) -> Self {
        if k < NRZ_KURTOSIS_THRESHOLD { InputDomain::Nrz } else { InputDomain::Head }
    }
}

/// Streaming differentiator `y[n] = (x[n] - x[n-k]) / 2` (saturating), state carried across
/// calls so chunk boundaries are seamless.
#[derive(Clone, Debug)]
pub struct Differentiator {
    hist: Vec<i16>,
}

impl Differentiator {
    /// Lag ≈ one channel bit at sample rate `fs`.
    pub fn new(fs: f64) -> Self {
        Self::with_lag(((fs / CHANNEL_BIT_RATE).round() as usize).max(1))
    }

    pub fn with_lag(k: usize) -> Self {
        Differentiator { hist: vec![0; k.max(1)] }
    }

    pub fn lag(&self) -> usize {
        self.hist.len()
    }

    /// Differentiate `x` in place.
    pub fn process(&mut self, x: &mut [i16]) {
        let k = self.hist.len();
        let n = x.len();
        if n < k {
            for v in x.iter_mut() {
                let old = self.hist[0];
                self.hist.rotate_left(1);
                self.hist[k - 1] = *v;
                *v = ((*v as i32 - old as i32) >> 1) as i16;
            }
            return;
        }
        // new history = last k inputs
        let save = x[n - k..].to_vec();
        // in place from the end, in blocks through a scratch buffer (the block's inputs
        // x[lo - k..hi] are still unmodified; contiguous slices vectorize)
        const B: usize = 4096;
        let mut tmp = [0i16; B];
        let mut hi = n;
        while hi > k {
            let lo = hi.saturating_sub(B).max(k);
            let m = hi - lo;
            for ((t, &c), &p) in tmp[..m].iter_mut().zip(&x[lo..hi]).zip(&x[lo - k..hi - k]) {
                *t = ((c as i32 - p as i32) >> 1) as i16;
            }
            x[lo..hi].copy_from_slice(&tmp[..m]);
            hi = lo;
        }
        for i in 0..k {
            x[i] = ((x[i] as i32 - self.hist[i] as i32) >> 1) as i16;
        }
        self.hist.copy_from_slice(&save);
    }
}

/// Kurtosis E[y^4] / E[y^2]^2 of `x` after a ~150 kHz high-pass (filter start transient
/// discarded). `None` if `x` is too short or (near) silent (RMS below `min_rms` LSB).
pub fn input_kurtosis(x: &[i16], fs: f64, min_rms: f64) -> Option<f64> {
    let fc = 150e3;
    let settle = (8.0 * fs / fc) as usize;
    if x.len() < settle + 10_000 {
        return None;
    }
    let mut f = Biquad::highpass(fc, fs);
    let mut y: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    f.process(&mut y);
    let y = &y[settle..];
    let (mut s2, mut s4) = (0f64, 0f64);
    for &v in y {
        let q = (v as f64) * (v as f64);
        s2 += q;
        s4 += q * q;
    }
    let m2 = s2 / y.len() as f64;
    if m2.sqrt() < min_rms {
        return None;
    }
    Some(s4 / y.len() as f64 / (m2 * m2))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn differentiator_chunked_matches_whole() {
        let x: Vec<i16> = (0..10000).map(|i| ((i * 7919) % 65536 - 32768) as i16).collect();
        let mut whole = x.clone();
        Differentiator::with_lag(2).process(&mut whole);
        for i in 2..10000 {
            assert_eq!(whole[i] as i32, (x[i] as i32 - x[i - 2] as i32) >> 1);
        }
        let mut d = Differentiator::with_lag(2);
        let mut parts = x.clone();
        let (a, b) = parts.split_at_mut(1);
        d.process(a);
        let (b, c) = b.split_at_mut(500);
        d.process(b);
        d.process(c);
        assert_eq!(parts, whole);
        assert_eq!(Differentiator::new(80e6).lag(), 2);
        assert_eq!(Differentiator::new(20e6).lag(), 1);
    }

    #[test]
    fn kurtosis_separates_bimodal_from_peaky() {
        // bimodal random NRZ wave vs. its difference (sparse pulses)
        let mut s = 1u32;
        let mut a = 8000i16;
        let x: Vec<i16> = (0..200_000)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                if s % 8 == 0 {
                    a = -a;
                }
                a
            })
            .collect();
        let k = input_kurtosis(&x, 80e6, 1.0).unwrap();
        assert!(k < NRZ_KURTOSIS_THRESHOLD, "{k}");
        let mut d = x.clone();
        Differentiator::with_lag(1).process(&mut d);
        let kd = input_kurtosis(&d, 80e6, 1.0).unwrap();
        assert!(kd > NRZ_KURTOSIS_THRESHOLD, "{kd}");
        assert!(input_kurtosis(&vec![0i16; 200_000], 80e6, 1.0).is_none());
    }
}
