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

    /// Fill `out[n] = x(start + n*step)`.
    pub fn resample(&self, x: &[f32], start: f64, step: f64, out: &mut [f32]) {
        for (n, o) in out.iter_mut().enumerate() {
            *o = self.at(x, start + n as f64 * step);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
