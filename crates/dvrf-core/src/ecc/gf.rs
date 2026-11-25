//! Table-based arithmetic over GF(2^8) (poly 0x11D) and GF(2^4) (poly 0x13).
//!
//! Elements are stored in a `u8`. The log table maps 0 to a sentinel (`ZERO_LOG`)
//! large enough that any sum involving it indexes into the all-zero tail of the
//! exp table, so `mul` needs no zero branches.

/// Sentinel log value of the zero element.
const ZERO_LOG: u16 = 512;
const EXP_LEN: usize = 1025;

/// Log/exp tables of a binary extension field with primitive element alpha = 2.
pub struct Gf {
    exp: [u8; EXP_LEN],
    log: [u16; 256],
    /// Multiplicative group order, 2^m - 1.
    order: usize,
    poly: u16,
}

/// GF(2^8) = GF(2)[x]/(x^8+x^4+x^3+x^2+1).
pub type Gf256 = Gf;
/// GF(2^4) = GF(2)[x]/(x^4+x+1).
pub type Gf16 = Gf;

/// The GF(256) instance used by DV (poly 0x11D).
pub static GF256: Gf = Gf::new(0x11D, 8);
/// The GF(16) instance used by the subcode (poly 0x13).
pub static GF16: Gf = Gf::new(0x13, 4);

impl Gf {
    /// Build tables for GF(2^m) with the given primitive polynomial (alpha = 2).
    pub const fn new(poly: u16, m: u32) -> Gf {
        let order = (1usize << m) - 1;
        let mut exp = [0u8; EXP_LEN];
        let mut log = [ZERO_LOG; 256];
        let mut x: u16 = 1;
        let mut i = 0;
        while i < order {
            exp[i] = x as u8;
            log[x as usize] = i as u16;
            x <<= 1;
            if (x >> m) & 1 == 1 {
                x ^= poly;
            }
            i += 1;
        }
        // Second period so that log(a)+log(b) <= 2*(order-1) needs no reduction.
        let mut i = order;
        while i < 2 * order {
            exp[i] = exp[i - order];
            i += 1;
        }
        Gf { exp, log, order, poly }
    }

    /// Group order 2^m - 1 (255 or 15).
    #[inline(always)]
    pub const fn order(&self) -> usize {
        self.order
    }

    /// Field polynomial.
    pub const fn poly(&self) -> u16 {
        self.poly
    }

    /// alpha^i for any `i` (reduced modulo the group order).
    #[inline(always)]
    pub const fn alpha_pow(&self, i: usize) -> u8 {
        self.exp[i % self.order]
    }

    /// Discrete log of a nonzero element (`None` for 0).
    #[inline]
    pub const fn log(&self, a: u8) -> Option<usize> {
        if a == 0 { None } else { Some(self.log[a as usize] as usize) }
    }

    /// Raw exp table entry (`i < 2·order`; larger indices up to the table end read 0).
    #[inline(always)]
    pub(crate) fn exp_at(&self, i: usize) -> u8 {
        self.exp[i]
    }

    /// Branch-free multiplication.
    #[inline(always)]
    pub const fn mul(&self, a: u8, b: u8) -> u8 {
        self.exp[self.log[a as usize] as usize + self.log[b as usize] as usize]
    }

    /// Division `a / b`. Panics if `b == 0`.
    #[inline]
    pub fn div(&self, a: u8, b: u8) -> u8 {
        assert!(b != 0, "GF division by zero");
        self.exp[self.log[a as usize] as usize + self.order - self.log[b as usize] as usize]
    }

    /// Multiplicative inverse. Panics on 0.
    #[inline]
    pub fn inv(&self, a: u8) -> u8 {
        assert!(a != 0, "GF inverse of zero");
        self.exp[self.order - self.log[a as usize] as usize]
    }

    /// `a^e` (with `0^0 = 1`).
    #[inline]
    pub fn pow(&self, a: u8, e: usize) -> u8 {
        if a == 0 {
            return u8::from(e == 0);
        }
        self.exp[(self.log[a as usize] as usize * (e % self.order)) % self.order]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slow_mul(a: u8, b: u8, poly: u16, m: u32) -> u8 {
        let mut r: u16 = 0;
        let (mut a, mut b) = (a as u16, b as u16);
        while b != 0 {
            if b & 1 == 1 {
                r ^= a;
            }
            a <<= 1;
            if (a >> m) & 1 == 1 {
                a ^= poly;
            }
            b >>= 1;
        }
        r as u8
    }

    fn check_field(gf: &Gf, m: u32) {
        let q = 1usize << m;
        // alpha generates the whole multiplicative group.
        let mut seen = vec![false; q];
        for i in 0..gf.order() {
            let v = gf.alpha_pow(i) as usize;
            assert!(v != 0 && v < q && !seen[v]);
            seen[v] = true;
        }
        assert_eq!(gf.alpha_pow(gf.order()), 1);
        for a in 0..q as u32 {
            for b in 0..q as u32 {
                let (a, b) = (a as u8, b as u8);
                assert_eq!(gf.mul(a, b), slow_mul(a, b, gf.poly(), m));
                assert_eq!(gf.mul(a, b), gf.mul(b, a));
                if b != 0 {
                    assert_eq!(gf.mul(gf.div(a, b), b), a);
                }
            }
            let a = a as u8;
            assert_eq!(gf.mul(a, 1), a);
            assert_eq!(gf.mul(a, 0), 0);
            if a != 0 {
                assert_eq!(gf.mul(a, gf.inv(a)), 1);
                assert_eq!(gf.pow(a, gf.order()), 1);
                assert_eq!(gf.pow(a, 3), gf.mul(a, gf.mul(a, a)));
            }
        }
        // distributivity / associativity on a sample
        for a in (0..q).step_by(7) {
            for b in (0..q).step_by(5) {
                for c in (0..q).step_by(3) {
                    let (a, b, c) = (a as u8, b as u8, c as u8);
                    assert_eq!(gf.mul(a, b ^ c), gf.mul(a, b) ^ gf.mul(a, c));
                    assert_eq!(gf.mul(gf.mul(a, b), c), gf.mul(a, gf.mul(b, c)));
                }
            }
        }
    }

    #[test]
    fn gf256_axioms() {
        check_field(&GF256, 8);
        assert_eq!(GF256.alpha_pow(8), 0x1D);
        assert_eq!(GF256.alpha_pow(255), 1);
    }

    #[test]
    fn gf16_axioms() {
        check_field(&GF16, 4);
        assert_eq!(GF16.alpha_pow(4), 0x3);
    }
}
