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
}
