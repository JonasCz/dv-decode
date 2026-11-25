//! Reed-Solomon codes over GF(256) / GF(16) with errors-and-erasures decoding.
//!
//! Conventions (IEC 61834-2): generator `g(x) = prod_{i=0}^{n-k-1} (x + alpha^i)`;
//! the first byte of a codeword slice is the coefficient of `x^(n-1)`, the last
//! byte is the coefficient of `x^0`. Encoding is systematic: parity (highest
//! order first) is appended after the data.
//!
//! Symbols are always stored one per `u8`; for GF(16) codes only the low nibble
//! is meaningful and callers must keep values `< 16`.
//!
//! Performance notes: [`RsCode::is_valid`] divides by `g(x)` with a single
//! table lookup per input byte (the remainder register is a top-aligned `u128`
//! for up to 16 parity symbols, a pair of `u128` for 17..=32 such as the HDV
//! outer code RS(139,121));
//! [`RsCode::syndromes`] uses Horner with per-root multiplication tables and is
//! unrolled for the DV parity sizes.

use super::gf::{GF16, GF256, Gf};

/// Largest supported number of parity symbols.
pub const MAX_PARITY: usize = 18;
const POLY_LEN: usize = MAX_PARITY + 1;

/// Reasons a decode can fail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RsError {
    /// Codeword slice has the wrong length.
    BadLength,
    /// More erasures than parity symbols.
    TooManyErasures,
    /// Erasure index out of range or listed twice.
    BadErasure,
    /// Error pattern exceeds the correction capability (or is inconsistent).
    Uncorrectable,
}

/// Result of a successful decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DecodeInfo {
    /// Number of errors at unknown positions that were corrected.
    pub errors: usize,
    /// Number of erasures supplied (and used).
    pub erasures: usize,
    positions: [u16; MAX_PARITY],
    npos: u8,
}

impl DecodeInfo {
    /// Indices (0 = first byte) whose value was actually changed.
    pub fn positions(&self) -> impl Iterator<Item = usize> + '_ {
        self.positions[..self.npos as usize].iter().map(|&p| p as usize)
    }
    /// Number of symbols changed.
    pub fn corrected(&self) -> usize {
        self.npos as usize
    }
}

/// A (possibly shortened) Reed-Solomon code with first consecutive root alpha^0.
pub struct RsCode {
    n: usize,
    k: usize,
    gf: &'static Gf,
    /// `alpha^j * x` per root j.
    syn: [[u8; 256]; MAX_PARITY],
    /// `x * (g(x) - x^r)` packed top-aligned in a u128, highest coefficient first
    /// (coefficients 0..16).
    lfsr: [u128; 256],
    /// Coefficients 16.. of the same polynomial (only used when `n - k > 16`).
    lfsr_lo: [u128; 256],
}

/// Inner code RS(85,77), 8 parity bytes.
pub static DV_INNER: RsCode = RsCode::new(85, 77, &GF256);
/// Video outer code RS(149,138), 11 parity bytes.
pub static DV_VIDEO_OUTER: RsCode = RsCode::new(149, 138, &GF256);
/// Audio outer code RS(14,9), 5 parity bytes.
pub static DV_AUDIO_OUTER: RsCode = RsCode::new(14, 9, &GF256);
/// Subcode code RS(14,10) over GF(16), 4 parity nibbles.
pub static DV_SUBCODE: RsCode = RsCode::new(14, 10, &GF16);
/// HDV (IEC 61834-11, HD2) inner code RS(109,99), 10 parity bytes.
pub static HDV_INNER: RsCode = RsCode::new(109, 99, &GF256);
/// HDV (IEC 61834-11, HD2) outer code RS(139,121), 18 parity bytes.
pub static HDV_OUTER: RsCode = RsCode::new(139, 121, &GF256);

impl RsCode {
    /// Build a code at compile time. `n - k` must be in `1..=18` and `n <= gf.order()`.
    pub const fn new(n: usize, k: usize, gf: &'static Gf) -> RsCode {
        let r = n - k;
        assert!(r >= 1 && r <= MAX_PARITY && n <= gf.order() && k >= 1);
        // g(x), low to high.
        let mut g = [0u8; POLY_LEN];
        g[0] = 1;
        let mut deg = 0;
        let mut i = 0;
        while i < r {
            let root = gf.alpha_pow(i);
            let mut j = deg + 1;
            while j > 0 {
                g[j] = g[j - 1] ^ gf.mul(g[j], root);
                j -= 1;
            }
            g[0] = gf.mul(g[0], root);
            deg += 1;
            i += 1;
        }
        let mut syn = [[0u8; 256]; MAX_PARITY];
        let mut j = 0;
        while j < r {
            let a = gf.alpha_pow(j);
            let mut x = 0;
            while x < 256 {
                syn[j][x] = gf.mul(x as u8, a);
                x += 1;
            }
            j += 1;
        }
        let mut lfsr = [0u128; 256];
        let mut lfsr_lo = [0u128; 256];
        let mut fb = 0;
        while fb < 256 {
            let mut v: u128 = 0;
            let mut w: u128 = 0;
            let mut c = 0;
            while c < r {
                // coefficient x^(r-1-c) sits c bytes below the top
                let coef = gf.mul(fb as u8, g[r - 1 - c]);
                if c < 16 {
                    v |= (coef as u128) << (120 - 8 * c);
                } else {
                    w |= (coef as u128) << (120 - 8 * (c - 16));
                }
                c += 1;
            }
            lfsr[fb] = v;
            lfsr_lo[fb] = w;
            fb += 1;
        }
        RsCode { n, k, gf, syn, lfsr, lfsr_lo }
    }

    /// Inner RS(85,77).
    pub fn dv_inner() -> &'static RsCode {
        &DV_INNER
    }
    /// Video outer RS(149,138).
    pub fn dv_video_outer() -> &'static RsCode {
        &DV_VIDEO_OUTER
    }
    /// Audio outer RS(14,9).
    pub fn dv_audio_outer() -> &'static RsCode {
        &DV_AUDIO_OUTER
    }
    /// Subcode RS(14,10) over GF(16) (one nibble per byte).
    pub fn dv_subcode() -> &'static RsCode {
        &DV_SUBCODE
    }
    /// HDV inner RS(109,99).
    pub fn hdv_inner() -> &'static RsCode {
        &HDV_INNER
    }
    /// HDV outer RS(139,121).
    pub fn hdv_outer() -> &'static RsCode {
        &HDV_OUTER
    }

    /// Codeword length.
    pub const fn n(&self) -> usize {
        self.n
    }
    /// Number of data symbols.
    pub const fn k(&self) -> usize {
        self.k
    }
    /// Number of parity symbols.
    pub const fn parity(&self) -> usize {
        self.n - self.k
    }

    /// Remainder register, `[hi, lo]`; `lo` is only used when `n - k > 16`.
    #[inline(always)]
    fn rem_state(&self, data: &[u8]) -> [u128; 2] {
        let top = 120;
        if self.parity() <= 16 {
            let mut st: u128 = 0;
            for &c in data {
                let fb = ((st >> top) as u8) ^ c;
                st = (st << 8) ^ self.lfsr[fb as usize];
            }
            [st, 0]
        } else {
            let (mut hi, mut lo) = (0u128, 0u128);
            for &c in data {
                let fb = ((hi >> top) as u8) ^ c;
                hi = (hi << 8) | (lo >> top);
                lo <<= 8;
                hi ^= self.lfsr[fb as usize];
                lo ^= self.lfsr_lo[fb as usize];
            }
            [hi, lo]
        }
    }

    /// Systematic encode: `data.len() == k`, `parity.len() == n - k`.
    pub fn encode(&self, data: &[u8], parity: &mut [u8]) {
        assert_eq!(data.len(), self.k);
        assert_eq!(parity.len(), self.parity());
        let st = self.rem_state(data);
        for (i, p) in parity.iter_mut().enumerate() {
            *p = if i < 16 { (st[0] >> (120 - 8 * i)) as u8 } else { (st[1] >> (120 - 8 * (i - 16))) as u8 };
        }
    }

    /// Fast validity check (all syndromes zero) using polynomial division.
    #[inline]
    pub fn is_valid(&self, cw: &[u8]) -> bool {
        debug_assert_eq!(cw.len(), self.n);
        self.rem_state(cw) == [0, 0]
    }

    #[inline(always)]
    fn syn_fixed<const R: usize>(&self, cw: &[u8], out: &mut [u8]) -> bool {
        let mut s = [0u8; R];
        for &c in cw {
            for (sj, tab) in s.iter_mut().zip(&self.syn) {
                *sj = tab[*sj as usize] ^ c;
            }
        }
        out[..R].copy_from_slice(&s);
        s.iter().fold(0, |a, &b| a | b) == 0
    }

    /// Compute syndromes `S_j = cw(alpha^j)` into `out[..n-k]`; true if all zero.
    pub fn syndromes(&self, cw: &[u8], out: &mut [u8]) -> bool {
        assert_eq!(cw.len(), self.n);
        let r = self.parity();
        assert!(out.len() >= r);
        match r {
            4 => self.syn_fixed::<4>(cw, out),
            5 => self.syn_fixed::<5>(cw, out),
            8 => self.syn_fixed::<8>(cw, out),
            10 => self.syn_fixed::<10>(cw, out),
            11 => self.syn_fixed::<11>(cw, out),
            18 => self.syn_fixed::<18>(cw, out),
            _ => {
                out[..r].fill(0);
                for &c in cw {
                    for (sj, tab) in out[..r].iter_mut().zip(&self.syn) {
                        *sj = tab[*sj as usize] ^ c;
                    }
                }
                out[..r].iter().all(|&s| s == 0)
            }
        }
    }

    /// Errors-and-erasures decode in place. `erasures` are indices into `cw`
    /// (0 = first byte = highest power). Succeeds only if `2e + f <= n-k`, the
    /// locator has exactly as many roots inside the codeword as its degree, and
    /// the corrected word has zero syndromes.
    pub fn decode(&self, cw: &mut [u8], erasures: &[usize]) -> Result<DecodeInfo, RsError> {
        let gf = self.gf;
        let (n, r, f) = (self.n, self.parity(), erasures.len());
        if cw.len() != n {
            return Err(RsError::BadLength);
        }
        if f > r {
            return Err(RsError::TooManyErasures);
        }
        for (i, &e) in erasures.iter().enumerate() {
            if e >= n || erasures[..i].contains(&e) {
                return Err(RsError::BadErasure);
            }
        }
        let mut info = DecodeInfo { erasures: f, ..Default::default() };
        let mut s = [0u8; MAX_PARITY];
        if self.syndromes(cw, &mut s) {
            return Ok(info);
        }

        // Erasure locator Gamma(x) = prod (1 + X_i x), X_i = alpha^(n-1-idx).
        let mut gamma = [0u8; POLY_LEN];
        gamma[0] = 1;
        for (m, &e) in erasures.iter().enumerate() {
            let x = gf.alpha_pow(n - 1 - e);
            for i in (1..=m + 1).rev() {
                gamma[i] ^= gf.mul(gamma[i - 1], x);
            }
        }

        // Modified syndromes T = S*Gamma mod x^r; BM on T_f..T_{r-1}.
        let mut t = [0u8; MAX_PARITY];
        for j in 0..r {
            let mut acc = 0;
            for i in 0..=f.min(j) {
                acc ^= gf.mul(gamma[i], s[j - i]);
            }
            t[j] = acc;
        }
        let nseq = r - f;
        let (lambda, l) = berlekamp_massey(gf, &t[f..r]);
        if 2 * l > nseq || (l > 0 && lambda[l] == 0) {
            return Err(RsError::Uncorrectable);
        }

        // Combined locator Psi = Lambda * Gamma, degree d = l + f.
        let d = l + f;
        let mut psi = [0u8; POLY_LEN];
        for i in 0..=l {
            if lambda[i] != 0 {
                for j in 0..=f {
                    psi[i + j] ^= gf.mul(lambda[i], gamma[j]);
                }
            }
        }
        // Evaluator Omega = S*Psi mod x^r.
        let mut omega = [0u8; MAX_PARITY];
        for j in 0..r {
            let mut acc = 0;
            for i in 0..=d.min(j) {
                acc ^= gf.mul(psi[i], s[j - i]);
            }
            omega[j] = acc;
        }

        // Chien search + Forney (first root alpha^0: Y = X * Omega(X^-1) / Psi'(X^-1)).
        let mut found = [(0usize, 0u8); MAX_PARITY];
        let mut nfound = 0;
        let order = gf.order();
        // Psi(x) at x = X^-1 of position `idx` (and the powers of x, for Forney)
        let eval = |idx: usize| -> (u8, [u8; POLY_LEN], u8) {
            let p = n - 1 - idx;
            let x = gf.alpha_pow((order - p % order) % order);
            let mut xp = [1u8; POLY_LEN];
            for i in 1..=d {
                xp[i] = gf.mul(xp[i - 1], x);
            }
            let mut val = 0;
            for i in 0..=d {
                val ^= gf.mul(psi[i], xp[i]);
            }
            (val, xp, x)
        };
        let forney = |idx: usize, xp: &[u8; POLY_LEN], x: u8| -> Option<u8> {
            let p = n - 1 - idx;
            let mut der = 0;
            let mut i = 1;
            while i <= d {
                der ^= gf.mul(psi[i], xp[i - 1]);
                i += 2;
            }
            if der == 0 {
                return None;
            }
            let mut om = 0;
            let mut xpi = 1u8;
            for &o in omega.iter().take(r) {
                om ^= gf.mul(o, xpi);
                xpi = gf.mul(xpi, x);
            }
            Some(gf.mul(gf.alpha_pow(p), gf.div(om, der)))
        };
        if l == 0 {
            // No errors besides the erasures: Psi = Gamma, whose roots are exactly the
            // (distinct, in-range) erasure positions, so the Chien search would find just
            // those. Evaluate Forney there directly (same values, same order).
            let mut pos = [0usize; MAX_PARITY];
            pos[..f].copy_from_slice(erasures);
            pos[..f].sort_unstable();
            for &idx in &pos[..f] {
                let (val, xp, x) = eval(idx);
                debug_assert_eq!(val, 0);
                let Some(y) = forney(idx, &xp, x) else { return Err(RsError::Uncorrectable) };
                found[nfound] = (idx, y);
                nfound += 1;
            }
        } else {
            // incremental Chien search in the log domain: term i = psi_i * x^i, and x gains a
            // factor alpha per position, so log(term i) advances by i (same values as `eval`)
            let mut lt = [0usize; POLY_LEN];
            let mut nzt = [0usize; POLY_LEN];
            let mut nnz = 0;
            let e0 = (order - (n - 1) % order) % order;
            for i in 0..=d {
                if let Some(lg) = gf.log(psi[i]) {
                    lt[nnz] = (lg + i * e0) % order;
                    nzt[nnz] = i;
                    nnz += 1;
                }
            }
            for idx in 0..n {
                let mut val = 0u8;
                for &l in &lt[..nnz] {
                    val ^= gf.exp_at(l);
                }
                for (l, &i) in lt[..nnz].iter_mut().zip(&nzt[..nnz]) {
                    *l += i;
                    if *l >= order {
                        *l -= order;
                    }
                }
                if val != 0 {
                    continue;
                }
                let (val, xp, x) = eval(idx);
                debug_assert_eq!(val, 0);
                if nfound == d {
                    return Err(RsError::Uncorrectable);
                }
                let Some(y) = forney(idx, &xp, x) else { return Err(RsError::Uncorrectable) };
                found[nfound] = (idx, y);
                nfound += 1;
            }
            if nfound != d {
                return Err(RsError::Uncorrectable);
            }
        }

        for &(idx, y) in &found[..nfound] {
            cw[idx] ^= y;
        }
        if !self.is_valid(cw) {
            for &(idx, y) in &found[..nfound] {
                cw[idx] ^= y;
            }
            return Err(RsError::Uncorrectable);
        }
        info.errors = l;
        for &(idx, y) in &found[..nfound] {
            if y != 0 {
                info.positions[info.npos as usize] = idx as u16;
                info.npos += 1;
            }
        }
        Ok(info)
    }
}

/// Berlekamp-Massey on a sequence; returns (connection polynomial, length L).
fn berlekamp_massey(gf: &Gf, s: &[u8]) -> ([u8; POLY_LEN], usize) {
    let mut c = [0u8; POLY_LEN];
    let mut b = [0u8; POLY_LEN];
    c[0] = 1;
    b[0] = 1;
    let (mut l, mut m, mut bb) = (0usize, 1usize, 1u8);
    for nn in 0..s.len() {
        let mut d = s[nn];
        for i in 1..=l {
            d ^= gf.mul(c[i], s[nn - i]);
        }
        if d == 0 {
            m += 1;
            continue;
        }
        let coef = gf.div(d, bb);
        let prev = c;
        for i in 0..POLY_LEN - m {
            c[i + m] ^= gf.mul(coef, b[i]);
        }
        if 2 * l <= nn {
            l = nn + 1 - l;
            b = prev;
            bb = d;
            m = 1;
        } else {
            m += 1;
        }
    }
    (c, l)
}

// ---------------------------------------------------------------------------
// Subcode helpers: 7 bytes [5..=11] of a subcode sync block = 14 nibbles.
// ---------------------------------------------------------------------------

/// Split the 7 subcode bytes into 14 nibbles in codeword order (d9 .. d0, k3 .. k0).
pub fn subcode_nibbles(bytes: &[u8; 7]) -> [u8; 14] {
    let mut nb = [0u8; 14];
    for (i, &b) in bytes.iter().enumerate() {
        nb[2 * i] = b >> 4;
        nb[2 * i + 1] = b & 0x0F;
    }
    nb
}

/// Pack 14 nibbles back into 7 bytes.
pub fn subcode_bytes(nb: &[u8; 14]) -> [u8; 7] {
    let mut b = [0u8; 7];
    for i in 0..7 {
        b[i] = (nb[2 * i] << 4) | (nb[2 * i + 1] & 0x0F);
    }
    b
}

/// Compute the 2 parity bytes (bytes 10, 11) for the 5 data bytes (bytes 5..=9).
pub fn subcode_encode(data: &[u8; 5]) -> [u8; 7] {
    let mut nb = [0u8; 14];
    for (i, &b) in data.iter().enumerate() {
        nb[2 * i] = b >> 4;
        nb[2 * i + 1] = b & 0x0F;
    }
    let (d, p) = nb.split_at_mut(10);
    DV_SUBCODE.encode(d, p);
    subcode_bytes(&nb)
}

/// True if the 7 bytes form a valid subcode codeword.
pub fn subcode_check(bytes: &[u8; 7]) -> bool {
    DV_SUBCODE.is_valid(&subcode_nibbles(bytes))
}

/// Correct up to 2 nibble errors (plus optional nibble erasures, 0 = high nibble of byte 5).
pub fn subcode_decode(bytes: &mut [u8; 7], erasures: &[usize]) -> Result<DecodeInfo, RsError> {
    let mut nb = subcode_nibbles(bytes);
    let info = DV_SUBCODE.decode(&mut nb, erasures)?;
    *bytes = subcode_bytes(&nb);
    Ok(info)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() >> 11) as usize % n
        }
        fn sym(&mut self, code: &RsCode) -> u8 {
            (self.next() >> 24) as u8 & if code.gf.order() == 15 { 0x0F } else { 0xFF }
        }
        /// `cnt` distinct indices below n.
        fn distinct(&mut self, n: usize, cnt: usize) -> Vec<usize> {
            let mut v = Vec::new();
            while v.len() < cnt {
                let x = self.below(n);
                if !v.contains(&x) {
                    v.push(x);
                }
            }
            v
        }
    }

    fn codes() -> [(&'static str, &'static RsCode); 6] {
        [
            ("inner", RsCode::dv_inner()),
            ("video", RsCode::dv_video_outer()),
            ("audio", RsCode::dv_audio_outer()),
            ("subcode", RsCode::dv_subcode()),
            ("hdv-inner", RsCode::hdv_inner()),
            ("hdv-outer", RsCode::hdv_outer()),
        ]
    }

    #[test]
    fn hdv_outer_max_erasures_and_errors() {
        let c = RsCode::hdv_outer();
        assert_eq!((c.n(), c.k(), c.parity()), (139, 121, 18));
        let mut rng = Rng(0x4844_5632);
        for iter in 0..400 {
            let orig = random_cw(&mut rng, c);
            // exactly 18 erasures, or 9 errors, or 6 errors + 6 erasures
            let (e, f) = match iter % 3 {
                0 => (0, 18),
                1 => (9, 0),
                _ => (6, 6),
            };
            let pos = rng.distinct(c.n(), e + f);
            let mut cw = orig.clone();
            for &p in &pos {
                corrupt(&mut rng, c, &mut cw[p]);
            }
            let info = c.decode(&mut cw, &pos[..f]).expect("within capability");
            assert_eq!(cw, orig);
            assert_eq!((info.errors, info.erasures), (e, f));
        }
        // 19 erasures are rejected.
        let mut cw = random_cw(&mut rng, c);
        let era: Vec<usize> = (0..19).collect();
        assert_eq!(c.decode(&mut cw, &era), Err(RsError::TooManyErasures));
    }

    #[test]
    fn hdv_inner_corrects_five_errors() {
        let c = RsCode::hdv_inner();
        assert_eq!((c.n(), c.k(), c.parity()), (109, 99, 10));
        let mut rng = Rng(0x1109);
        for _ in 0..300 {
            let orig = random_cw(&mut rng, c);
            let pos = rng.distinct(109, 5);
            let mut cw = orig.clone();
            for &p in &pos {
                corrupt(&mut rng, c, &mut cw[p]);
            }
            c.decode(&mut cw, &[]).expect("5 errors correctable");
            assert_eq!(cw, orig);
        }
    }

    fn random_cw(rng: &mut Rng, c: &RsCode) -> Vec<u8> {
        let data: Vec<u8> = (0..c.k()).map(|_| rng.sym(c)).collect();
        let mut cw = data.clone();
        cw.resize(c.n(), 0);
        let (d, p) = cw.split_at_mut(c.k());
        c.encode(d, p);
        cw
    }

    /// Corrupt position with a guaranteed-different symbol.
    fn corrupt(rng: &mut Rng, c: &RsCode, v: &mut u8) {
        let max = c.gf.order() as u64; // 255 or 15 -> nonzero deltas 1..=max
        *v ^= (1 + rng.next() % max) as u8;
    }

    #[test]
    fn encode_gives_zero_syndromes() {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        for (name, c) in codes() {
            for _ in 0..200 {
                let cw = random_cw(&mut rng, c);
                let mut s = [0u8; MAX_PARITY];
                assert!(c.syndromes(&cw, &mut s), "{name}");
                assert!(c.is_valid(&cw), "{name}");
                assert!(s.iter().all(|&x| x == 0));
            }
        }
    }

    #[test]
    fn is_valid_agrees_with_syndromes() {
        let mut rng = Rng(77);
        for (name, c) in codes() {
            for _ in 0..500 {
                let mut cw = random_cw(&mut rng, c);
                let ne = rng.below(4);
                for p in rng.distinct(c.n(), ne) {
                    corrupt(&mut rng, c, &mut cw[p]);
                }
                let mut s = [0u8; MAX_PARITY];
                assert_eq!(c.syndromes(&cw, &mut s), c.is_valid(&cw), "{name}");
            }
        }
    }

    #[test]
    fn generator_roots() {
        // Single nonzero symbol at the last position (x^0): S_j = value.
        let c = RsCode::dv_inner();
        let mut cw = [0u8; 85];
        cw[84] = 0x55;
        let mut s = [0u8; MAX_PARITY];
        assert!(!c.syndromes(&cw, &mut s));
        assert!(s[..8].iter().all(|&x| x == 0x55));
        // At position 83 (x^1): S_j = v * alpha^j.
        cw[84] = 0;
        cw[83] = 1;
        c.syndromes(&cw, &mut s);
        for (j, &sj) in s.iter().enumerate().take(8) {
            assert_eq!(sj, GF256.alpha_pow(j));
        }
    }

    #[test]
    fn regression_vector() {
        // data = 0,1,2,..,76 -> fixed parity (self-consistency pinned by value).
        let c = RsCode::dv_inner();
        let data: Vec<u8> = (0..77u8).collect();
        let mut p = [0u8; 8];
        c.encode(&data, &mut p);
        // independent check with the textbook bitwise polynomial remainder
        let mut rem = [0u8; 8];
        let mut g = [1u8, 0, 0, 0, 0, 0, 0, 0, 0];
        for i in 0..8 {
            let r = GF256.alpha_pow(i);
            for j in (1..=i + 1).rev() {
                g[j] = g[j - 1] ^ GF256.mul(g[j], r);
            }
            g[0] = GF256.mul(g[0], r);
        }
        for &d in &data {
            let fb = d ^ rem[0];
            for i in 0..7 {
                rem[i] = rem[i + 1] ^ GF256.mul(fb, g[7 - i]);
            }
            rem[7] = GF256.mul(fb, g[0]);
        }
        assert_eq!(p, rem);
        assert_eq!(PINNED_PARITY, p, "parity changed: {p:02x?}");
    }
    const PINNED_PARITY: [u8; 8] = [0xe1, 0x4f, 0xd9, 0x0c, 0xd6, 0xb5, 0x77, 0x23];

    #[test]
    fn corrects_within_capability_errors_and_erasures() {
        let mut rng = Rng(0xdead_beef_cafe_f00d);
        for (name, c) in codes() {
            let r = c.parity();
            for iter in 0..3000 {
                let orig = random_cw(&mut rng, c);
                // choose f, e with 2e+f <= r
                let f = rng.below(r + 1);
                let e = rng.below((r - f) / 2 + 1);
                let (e, f) = if iter % 3 == 0 { ((r - f) / 2, f) } else { (e, f) };
                let pos = rng.distinct(c.n(), e + f);
                let mut cw = orig.clone();
                for &p in &pos {
                    corrupt(&mut rng, c, &mut cw[p]);
                }
                // erasures: sometimes with an unchanged value too
                let era = &pos[..f];
                let info = c.decode(&mut cw, era).unwrap_or_else(|er| {
                    panic!("{name} e={e} f={f}: {er:?}");
                });
                assert_eq!(cw, orig, "{name} e={e} f={f}");
                assert_eq!(info.errors, e);
                assert_eq!(info.erasures, f);
                let mut got: Vec<usize> = info.positions().collect();
                got.sort();
                let mut want = pos.clone();
                want.sort();
                assert_eq!(got, want);
            }
        }
    }

    #[test]
    fn erasure_flagged_but_correct_symbol() {
        let mut rng = Rng(5);
        let c = RsCode::dv_video_outer();
        let orig = random_cw(&mut rng, c);
        let mut cw = orig.clone();
        corrupt(&mut rng, c, &mut cw[10]);
        let info = c.decode(&mut cw, &[10, 20, 30, 40, 50, 60, 70, 80, 90, 100]).unwrap();
        assert_eq!(cw, orig);
        assert_eq!(info.corrected(), 1);
    }

    #[test]
    fn decode_argument_errors() {
        let c = RsCode::dv_audio_outer();
        let mut cw = vec![0u8; 14];
        assert_eq!(c.decode(&mut cw[..13], &[]), Err(RsError::BadLength));
        assert_eq!(c.decode(&mut cw, &[0, 1, 2, 3, 4, 5]), Err(RsError::TooManyErasures));
        assert_eq!(c.decode(&mut cw, &[14]), Err(RsError::BadErasure));
        assert_eq!(c.decode(&mut cw, &[3, 3]), Err(RsError::BadErasure));
        assert!(c.decode(&mut cw, &[1, 2]).is_ok());
    }

    #[test]
    fn beyond_capability_is_rejected_mostly() {
        let mut rng = Rng(0x0bad_5eed_1234_9876);
        for (name, c) in codes() {
            let r = c.parity();
            let trials = 20000;
            let (mut ok_wrong, mut err, mut ok_right) = (0, 0, 0);
            for _ in 0..trials {
                let orig = random_cw(&mut rng, c);
                // exceed capability: errors-only with t+1 .. t+3 errors, or erasure overload
                let t = r / 2;
                let e = t + 1 + rng.below(3);
                let pos = rng.distinct(c.n(), e.min(c.n()));
                let mut cw = orig.clone();
                for &p in &pos {
                    corrupt(&mut rng, c, &mut cw[p]);
                }
                match c.decode(&mut cw, &[]) {
                    Err(_) => err += 1,
                    Ok(_) if cw == orig => ok_right += 1,
                    Ok(_) => {
                        ok_wrong += 1;
                        // a "successful" decode must still be a valid codeword
                        assert!(c.is_valid(&cw));
                    }
                }
            }
            let rate = ok_wrong as f64 / trials as f64;
            println!("{name}: beyond-capability miscorrection {ok_wrong}/{trials} = {rate:.4} (err {err}, ok_right {ok_right})");
            assert_eq!(ok_right, 0, "{name}");
            // Theory: ~ (n/q)^t / t!  -> tiny for GF(256) codes; large for the tiny GF(16) code.
            let limit = if c.gf.order() == 15 { 0.6 } else { 0.01 };
            assert!(rate < limit, "{name}: {rate}");
        }
    }

    #[test]
    fn erasure_overload_rejected() {
        let mut rng = Rng(99);
        for (name, c) in codes() {
            let r = c.parity();
            let orig = random_cw(&mut rng, c);
            let mut cw = orig.clone();
            let era = rng.distinct(c.n(), r + 1);
            assert_eq!(c.decode(&mut cw, &era), Err(RsError::TooManyErasures), "{name}");
            // f = r erasures plus one extra error: must not return the wrong word as Ok(correct)
            let mut wrong = 0;
            for _ in 0..2000 {
                let mut cw = orig.clone();
                let pos = rng.distinct(c.n(), r + 1);
                for &p in &pos {
                    corrupt(&mut rng, c, &mut cw[p]);
                }
                if c.decode(&mut cw, &pos[..r]).is_ok() && cw != orig {
                    wrong += 1;
                }
            }
            // With f = r there is no redundancy left to detect the extra error in
            // codes where every candidate is consistent; only assert the rate for GF(256).
            if c.gf.order() == 255 {
                assert!(wrong >= 1900, "{name}: {wrong}"); // documents the inherent limit
            }
        }
    }

    #[test]
    fn subcode_helpers() {
        let data = [0x12, 0x34, 0x56, 0x78, 0x9A];
        let mut blk = subcode_encode(&data);
        assert_eq!(&blk[..5], &data);
        assert!(subcode_check(&blk));
        let good = blk;
        // two nibble errors
        blk[1] ^= 0x50;
        blk[6] ^= 0x03;
        assert!(!subcode_check(&blk));
        let info = subcode_decode(&mut blk, &[]).unwrap();
        assert_eq!(blk, good);
        assert_eq!(info.errors, 2);
        // nibble layout: byte5 = (d9<<4)|d8
        let nb = subcode_nibbles(&good);
        assert_eq!(nb[0], 0x1);
        assert_eq!(nb[1], 0x2);
        assert_eq!(subcode_bytes(&nb), good);
        // four erasures
        let mut blk = good;
        blk[0] = 0;
        blk[2] = 0;
        assert!(subcode_decode(&mut blk, &[0, 1, 4, 5]).is_ok());
        assert_eq!(blk, good);
    }

    #[test]
    #[ignore]
    fn bench_syndromes_inner() {
        let mut rng = Rng(42);
        let c = RsCode::dv_inner();
        // 64 codewords (≈5 KB, fits L1) repeated.
        let cws: Vec<Vec<u8>> = (0..64).map(|_| random_cw(&mut rng, c)).collect();
        let reps = 400_000usize / 64 * 10;
        let mut s = [0u8; MAX_PARITY];
        for (label, which) in [("syndromes()", 0), ("is_valid()", 1)] {
            let t0 = Instant::now();
            let mut clean = 0usize;
            for _ in 0..reps {
                for cw in &cws {
                    let ok = if which == 0 {
                        c.syndromes(std::hint::black_box(cw), &mut s)
                    } else {
                        c.is_valid(std::hint::black_box(cw))
                    };
                    clean += usize::from(ok);
                }
            }
            let dt = t0.elapsed().as_secs_f64();
            let bytes = (reps * 64 * 85) as f64;
            println!(
                "RS(85,77) {label}: {:.0} MB/s ({:.1} ns/codeword, {clean} clean)",
                bytes / dt / 1e6,
                dt * 1e9 / (reps * 64) as f64
            );
        }
    }
}
