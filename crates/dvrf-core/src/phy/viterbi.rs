//! Maximum-likelihood sequence detector for a binary (±1) NRZ input through a
//! known finite impulse response (generalized partial response target).
//!
//! Channel model (NRZ / magnetization domain): `y_k = Σ_{i=0..=M} c_i · s_{k-i} + n_k`,
//! `s_k = 2·a_k − 1`. State = last `M` bits. Branch metric = squared error.
//!
//! The detector also produces a per-bit reliability: a SOVA-style (Hagenauer)
//! soft output computed over a bounded window — for each decided bit, the smallest
//! path-metric difference among competing paths that disagree on it.

pub const MAX_MEMORY: usize = 7;

/// Metric penalty of a trellis state that violates an a-priori known bit.
const PRUNED: f32 = 1e20;

/// Convert a transition-domain target `f` (taps on t_{k+L}..t_{k-L'} where
/// t_k = (a_k − a_{k−1})/2) into NRZ-domain taps `c = f * (1 − D) / 2`.
pub fn transition_to_nrz(f: &[f32]) -> Vec<f32> {
    let mut c = vec![0.0f32; f.len() + 1];
    for (i, &v) in f.iter().enumerate() {
        c[i] += v * 0.5;
        c[i + 1] -= v * 0.5;
    }
    c
}

#[derive(Clone)]
pub struct Viterbi {
    m: usize,
    ns: usize,
    /// expected output for (prev_state << 1 | bit)
    out: Vec<f32>,
    pm: Vec<f32>,
    npm: Vec<f32>,
    /// survivor decision bits, one u128 per time step (bit per state)
    surv: Vec<u128>,
    /// fast paths: per step, bit j = decision of new state 2j, bit 64+j = state 2j+1
    surv64: Vec<u128>,
    /// survivor path states (SOVA, fast path)
    path: Vec<u8>,
    /// per-step, per-state metric difference (for SOVA)
    delta: Vec<f32>,
    soft: bool,
    /// Hard decisions with 16-bit integer metrics (AVX2, 32..128 states); `false` forces
    /// the f32 path (used by tests and `DVRF_VITF32`).
    pub int_metrics: bool,
    /// y -> i16 scale, |yq| clamp, and quantized branch outputs (same index as `out`)
    qscale: f32,
    qymax: f32,
    qout: Vec<i16>,
    yq: Vec<i16>,
}

/// `DVRF_VITF32`: use the f32 hard-decision ACS (reference) instead of the i16 one.
static DBG_VITF32: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

impl Viterbi {
    /// `c` = NRZ-domain taps c_0..c_M (c_0 multiplies the newest bit).
    pub fn new(c: &[f32], soft: bool) -> Self {
        let m = c.len() - 1;
        assert!(m >= 1 && m <= MAX_MEMORY);
        let ns = 1usize << m;
        let mut v = Viterbi {
            m,
            ns,
            out: vec![0.0; 2 * ns],
            pm: vec![0.0; ns],
            npm: vec![0.0; ns],
            surv: Vec::new(),
            surv64: Vec::new(),
            path: Vec::new(),
            delta: Vec::new(),
            soft,
            int_metrics: !*DBG_VITF32.get_or_init(|| std::env::var_os("DVRF_VITF32").is_some()),
            qscale: 1.0,
            qymax: 0.0,
            qout: vec![0; 2 * ns],
            yq: Vec::new(),
        };
        v.set_taps(c);
        v
    }

    pub fn memory(&self) -> usize {
        self.m
    }

    pub fn set_taps(&mut self, c: &[f32]) {
        assert_eq!(c.len() - 1, self.m);
        // state s: bit j (0 = newest) = a_{k-1-j}; branch (s,b): new bit a_k = b.
        for s in 0..self.ns {
            for b in 0..2 {
                let mut acc = c[0] * (2.0 * b as f32 - 1.0);
                for j in 0..self.m {
                    let a = ((s >> j) & 1) as f32;
                    acc += c[j + 1] * (2.0 * a - 1.0);
                }
                self.out[(s << 1) | b] = acc;
            }
        }
        // integer metrics: y and the branch outputs are quantized so that |yq - oq| <= 255
        // (e^2 fits u16; y is clamped at 1.5x the largest branch output, beyond which every
        // branch is equally implausible); branch metric = e^2 >> 4 <= 4064. Path metrics
        // are unsigned saturating and renormalized every 8 steps: after renormalization
        // they are <= the spread (< memory x 4064 <= 28.5k), so 8 more steps stay < 2^16.
        let omax = self.out.iter().fold(0f32, |a, &v| a.max(v.abs())).max(1e-3);
        self.qscale = 255.0 / (2.5 * omax);
        for (q, &o) in self.qout.iter_mut().zip(&self.out) {
            *q = (o * self.qscale).round() as i16;
        }
        let oqmax = self.qout.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0) as f32;
        self.qymax = 255.0 - oqmax;
    }

    /// Detect `y`, writing hard decisions to `bits` (0/1, `bits[k]` = a_k) and, if enabled,
    /// reliabilities (≥ 0, larger = more reliable) to `rel`. Initial state unknown.
    pub fn detect(&mut self, y: &[f32], bits: &mut [u8], rel: Option<&mut [f32]>) {
        let soft = rel.is_some() && self.soft;
        if !matches!(self.ns, 8 | 16 | 32 | 64 | 128) || (rel.is_some() && !self.soft) {
            return self.detect_generic(y, bits, rel);
        }
        let n = y.len();
        assert!(bits.len() >= n);
        self.surv64.clear();
        self.surv64.resize(n, 0);
        if soft {
            self.delta.clear();
            self.delta.resize(n * self.ns, 0.0);
        }
        let s_end = if !soft && self.int_metrics && self.ns >= 32 { self.acs_int(y) } else { None }.unwrap_or_else(|| self.acs(y, soft));
        // traceback (decision bit of state s: bit s/2 for even, 64 + s/2 for odd states)
        let top = self.m - 1;
        let mut s = s_end;
        if soft {
            self.path.clear();
            self.path.resize(n, 0);
        }
        if soft {
            for k in (0..n).rev() {
                bits[k] = (s & 1) as u8;
                self.path[k] = s as u8;
                s = (s >> 1) | (self.dec(k, s) << top);
            }
        } else {
            // short dependency chain: both 64-bit halves are loaded independently of `s`,
            // then selected (cmov) and shifted
            for (b, &w) in bits[..n].iter_mut().zip(&self.surv64[..n]).rev() {
                *b = (s & 1) as u8;
                let word = if s & 1 == 1 { (w >> 64) as u64 } else { w as u64 };
                s = (s >> 1) | ((((word >> (s >> 1)) & 1) as usize) << top);
            }
        }
        if let Some(rel) = rel {
            self.sova64(n, bits, rel);
        }
    }

    /// Survivor decision of state `s` at step `k` (fast-path layout).
    #[inline(always)]
    fn dec(&self, k: usize, s: usize) -> usize {
        ((self.surv64[k] >> ((s >> 1) + 64 * (s & 1))) & 1) as usize
    }

    /// Hard-decision ACS with 16-bit metrics (32..128 states, AVX2). `None` if unavailable.
    fn acs_int(&mut self, y: &[f32]) -> Option<usize> {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            // SAFETY: AVX2 is enabled for the whole build (cfg above).
            unsafe { self.quantize_y(y) };
            // SAFETY: AVX2 is enabled for the whole build (cfg above).
            return unsafe {
                match self.ns {
                    32 => Some(self.acs_i16_32()),
                    64 => Some(self.acs_i16::<2>()),
                    128 => Some(self.acs_i16::<4>()),
                    _ => None,
                }
            };
        }
        #[allow(unreachable_code)]
        {
            let _ = y;
            None
        }
    }

    /// `yq = round(clamp(y * qscale, ±qymax))`, 16 at a time.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    fn quantize_y(&mut self, y: &[f32]) {
        use std::arch::x86_64::*;
        let (s, lim) = (self.qscale, self.qymax);
        self.yq.clear();
        self.yq.resize(y.len(), 0);
        let (vs, vlo, vhi) = (_mm256_set1_ps(s), _mm256_set1_ps(-lim), _mm256_set1_ps(lim));
        let mut it = y.chunks_exact(16);
        let mut ot = self.yq.chunks_exact_mut(16);
        for (c, o) in (&mut it).zip(&mut ot) {
            // SAFETY: bounds-checked 16-element chunks.
            unsafe {
                let a = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(c.as_ptr()), vs), vlo), vhi);
                let b = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(c.as_ptr().add(8)), vs), vlo), vhi);
                // cvtps rounds to nearest even; packs interleaves 128-bit lanes, permute fixes it
                let p = _mm256_packs_epi32(_mm256_cvtps_epi32(a), _mm256_cvtps_epi32(b));
                _mm256_storeu_si256(o.as_mut_ptr() as *mut __m256i, _mm256_permute4x64_epi64::<0xD8>(p));
            }
        }
        for (o, &v) in ot.into_remainder().iter_mut().zip(it.remainder()) {
            *o = (v * s).clamp(-lim, lim).round_ties_even() as i16;
        }
    }

    /// [`Self::acs_i16`] for 32 states with all state in registers.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    fn acs_i16_32(&mut self) -> usize {
        use std::arch::x86_64::*;
        let q = &self.qout;
        let ld = |f: &dyn Fn(usize) -> i16| -> __m256i {
            let v: [i16; 16] = std::array::from_fn(f);
            // SAFETY: 16 x i16 = 32 bytes, unaligned load from a local array.
            unsafe { _mm256_loadu_si256(v.as_ptr() as *const __m256i) }
        };
        let oe0 = ld(&|j| q[2 * j]);
        let oo0 = ld(&|j| q[2 * j + 1]);
        let oe1 = ld(&|j| q[32 + 2 * j]);
        let oo1 = ld(&|j| q[32 + 2 * j + 1]);
        let bm = |yv: __m256i, o: __m256i| -> __m256i {
            let e = _mm256_sub_epi16(yv, o);
            _mm256_srli_epi16::<4>(_mm256_mullo_epi16(e, e))
        };
        let zero = _mm256_setzero_si256();
        let (mut lo, mut hi) = (zero, zero);
        let n = self.yq.len();
        let yq = &self.yq[..n];
        let surv = &mut self.surv64[..n];
        for (k, (sv, &yk)) in surv.iter_mut().zip(yq).enumerate() {
            let yv = _mm256_set1_epi16(yk);
            let me0 = _mm256_adds_epu16(lo, bm(yv, oe0));
            let me1 = _mm256_adds_epu16(hi, bm(yv, oe1));
            let mo0 = _mm256_adds_epu16(lo, bm(yv, oo0));
            let mo1 = _mm256_adds_epu16(hi, bm(yv, oo1));
            let ne = _mm256_min_epu16(me0, me1);
            let no = _mm256_min_epu16(mo0, mo1);
            let l = _mm256_unpacklo_epi16(ne, no);
            let h = _mm256_unpackhi_epi16(ne, no);
            lo = _mm256_permute2x128_si256::<0x20>(l, h);
            hi = _mm256_permute2x128_si256::<0x31>(l, h);
            // decision 1 iff me1 < me0, i.e. the minimum is not me0 (ties keep me0)
            let ke = _mm256_cmpeq_epi16(ne, me0);
            let ko = _mm256_cmpeq_epi16(no, mo0);
            let mm = !(_mm256_movemask_epi8(_mm256_packs_epi16(ke, ko)) as u32) as u64;
            let me = (mm & 0xff) | ((mm >> 8) & 0xff00);
            let mo = ((mm >> 8) & 0xff) | ((mm >> 16) & 0xff00);
            *sv = me as u128 | ((mo as u128) << 64);
            if k & 7 == 7 {
                let m = _mm256_min_epu16(lo, hi);
                let m = _mm_min_epu16(_mm256_castsi256_si128(m), _mm256_extracti128_si256::<1>(m));
                let m = _mm256_broadcastw_epi16(_mm_minpos_epu16(m));
                lo = _mm256_subs_epu16(lo, m);
                hi = _mm256_subs_epu16(hi, m);
            }
        }
        let mut pm = [0u16; 32];
        // SAFETY: bounds-checked 16 x u16 slices.
        unsafe {
            _mm256_storeu_si256(pm[..16].as_mut_ptr() as *mut __m256i, lo);
            _mm256_storeu_si256(pm[16..].as_mut_ptr() as *mut __m256i, hi);
        }
        let mut s = 0;
        for j in 1..32 {
            if pm[j] < pm[s] {
                s = j;
            }
        }
        s
    }
    /// AVX2 hard ACS on u16 metrics: `V` vectors of 16 butterflies (NS = 32·V), same state
    /// layout and decision-bit layout as [`Self::acs_avx2`]. Saturating adds, renormalized
    /// every 8 steps (bounds in `set_taps`). Ties keep the lower predecessor, as in the f32
    /// paths.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    fn acs_i16<const V: usize>(&mut self) -> usize {
        use std::arch::x86_64::*;
        let ns = 32 * V;
        let q = &self.qout;
        let ld = |f: &dyn Fn(usize) -> i16, i: usize| -> __m256i {
            let b = 16 * i;
            let v: [i16; 16] = std::array::from_fn(|t| f(b + t));
            // SAFETY: 16 x i16 = 32 bytes, unaligned load from a local array.
            unsafe { _mm256_loadu_si256(v.as_ptr() as *const __m256i) }
        };
        let oe0: [__m256i; V] = std::array::from_fn(|i| ld(&|j| q[2 * j], i));
        let oo0: [__m256i; V] = std::array::from_fn(|i| ld(&|j| q[2 * j + 1], i));
        let oe1: [__m256i; V] = std::array::from_fn(|i| ld(&|j| q[ns + 2 * j], i));
        let oo1: [__m256i; V] = std::array::from_fn(|i| ld(&|j| q[ns + 2 * j + 1], i));
        let zero = _mm256_setzero_si256();
        let mut lo = [zero; V];
        let mut hi = [zero; V];
        let bm = |yv: __m256i, o: __m256i| -> __m256i {
            let e = _mm256_sub_epi16(yv, o);
            _mm256_srli_epi16::<4>(_mm256_mullo_epi16(e, e))
        };
        for (k, &yk) in self.yq.iter().enumerate() {
            let yv = _mm256_set1_epi16(yk);
            let mut nat = [zero; 8];
            let mut me = 0u64;
            let mut mo = 0u64;
            for i in 0..V {
                let me0 = _mm256_adds_epu16(lo[i], bm(yv, oe0[i]));
                let me1 = _mm256_adds_epu16(hi[i], bm(yv, oe1[i]));
                let mo0 = _mm256_adds_epu16(lo[i], bm(yv, oo0[i]));
                let mo1 = _mm256_adds_epu16(hi[i], bm(yv, oo1[i]));
                let ne = _mm256_min_epu16(me0, me1);
                let no = _mm256_min_epu16(mo0, mo1);
                let l = _mm256_unpacklo_epi16(ne, no);
                let h = _mm256_unpackhi_epi16(ne, no);
                nat[2 * i] = _mm256_permute2x128_si256::<0x20>(l, h);
                nat[2 * i + 1] = _mm256_permute2x128_si256::<0x31>(l, h);
                let ke = _mm256_cmpeq_epi16(ne, me0);
                let ko = _mm256_cmpeq_epi16(no, mo0);
                // bytes: ke0-7 | ko0-7 | ke8-15 | ko8-15 (inverted: 1 = me1 / mo1 chosen)
                let mm = !(_mm256_movemask_epi8(_mm256_packs_epi16(ke, ko)) as u32) as u64;
                me |= ((mm & 0xff) | ((mm >> 8) & 0xff00)) << (16 * i);
                mo |= (((mm >> 8) & 0xff) | ((mm >> 16) & 0xff00)) << (16 * i);
            }
            lo.copy_from_slice(&nat[..V]);
            hi.copy_from_slice(&nat[V..2 * V]);
            self.surv64[k] = me as u128 | ((mo as u128) << 64);
            if k & 7 == 7 {
                let mut m = _mm256_min_epu16(lo[0], hi[0]);
                for i in 1..V {
                    m = _mm256_min_epu16(m, _mm256_min_epu16(lo[i], hi[i]));
                }
                let m = _mm_min_epu16(_mm256_castsi256_si128(m), _mm256_extracti128_si256::<1>(m));
                let m = _mm256_broadcastw_epi16(_mm_minpos_epu16(m));
                for i in 0..V {
                    lo[i] = _mm256_subs_epu16(lo[i], m);
                    hi[i] = _mm256_subs_epu16(hi[i], m);
                }
            }
        }
        let mut pm = [0u16; 128];
        for i in 0..V {
            // SAFETY: bounds-checked 16 x u16 slices.
            unsafe {
                _mm256_storeu_si256(pm[16 * i..16 * i + 16].as_mut_ptr() as *mut __m256i, lo[i]);
                _mm256_storeu_si256(pm[16 * (V + i)..16 * (V + i) + 16].as_mut_ptr() as *mut __m256i, hi[i]);
            }
        }
        let mut s = 0;
        for j in 1..ns {
            if pm[j] < pm[s] {
                s = j;
            }
        }
        s
    }

    /// Add-compare-select over `y` (fast paths); fills `surv64` (and `delta` if `soft`).
    /// Returns the best final state.
    fn acs(&mut self, y: &[f32], soft: bool) -> usize {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        if self.ns >= 16 {
            // SAFETY: AVX2 is enabled for the whole build (cfg above), so the CPU running this
            // binary supports it.
            return unsafe {
                match (self.ns, soft) {
                    (16, false) => self.acs_avx2::<1, false, false>(y, &[]),
                    (32, false) => self.acs_avx2::<2, false, false>(y, &[]),
                    (64, false) => self.acs_avx2::<4, false, false>(y, &[]),
                    (128, false) => self.acs_avx2::<8, false, false>(y, &[]),
                    (16, true) => self.acs_avx2::<1, true, false>(y, &[]),
                    (32, true) => self.acs_avx2::<2, true, false>(y, &[]),
                    (64, true) => self.acs_avx2::<4, true, false>(y, &[]),
                    _ => self.acs_avx2::<8, true, false>(y, &[]),
                }
            };
        }
        match (self.ns, soft) {
            (8, false) => self.acs_scalar::<8, 4, false, false>(y, &[]),
            (16, false) => self.acs_scalar::<16, 8, false, false>(y, &[]),
            (32, false) => self.acs_scalar::<32, 16, false, false>(y, &[]),
            (64, false) => self.acs_scalar::<64, 32, false, false>(y, &[]),
            (128, false) => self.acs_scalar::<128, 64, false, false>(y, &[]),
            (8, true) => self.acs_scalar::<8, 4, true, false>(y, &[]),
            (16, true) => self.acs_scalar::<16, 8, true, false>(y, &[]),
            (32, true) => self.acs_scalar::<32, 16, true, false>(y, &[]),
            (64, true) => self.acs_scalar::<64, 32, true, false>(y, &[]),
            _ => self.acs_scalar::<128, 64, true, false>(y, &[]),
        }
    }

    /// AVX2 ACS: `V` vectors of 8 butterflies (NS = 16·V). Bit-exact with the scalar paths
    /// (separate multiply and add, same min semantics). Path metrics are kept in natural
    /// state order as halves `lo` (states 0..8V) and `hi` (8V..16V): new states 2j / 2j+1
    /// have predecessors j and j+8V, so the butterflies are contiguous; the new metrics are
    /// re-interleaved into natural order afterwards.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    fn acs_avx2<const V: usize, const SOFT: bool, const CONS: bool>(&mut self, y: &[f32], cons: &[i8]) -> usize {
        use std::arch::x86_64::*;
        let ns = 16 * V;
        // constraint penalties per lane (state bits 0..2 = lane bits): pen[c] prunes the
        // states with a_k ^ a_{k-2} != c
        let pv = |c: u32| -> __m256 {
            let f = |l: u32| if ((l & 1) ^ ((l >> 2) & 1)) != c { PRUNED } else { 0.0 };
            _mm256_setr_ps(f(0), f(1), f(2), f(3), f(4), f(5), f(6), f(7))
        };
        let pen = [pv(0), pv(1)];
        let ld = |f: &dyn Fn(usize) -> f32, i: usize| -> __m256 {
            let b = 8 * i;
            _mm256_setr_ps(f(b), f(b + 1), f(b + 2), f(b + 3), f(b + 4), f(b + 5), f(b + 6), f(b + 7))
        };
        let out = &self.out;
        let oe0: [__m256; V] = std::array::from_fn(|i| ld(&|j| out[2 * j], i));
        let oo0: [__m256; V] = std::array::from_fn(|i| ld(&|j| out[2 * j + 1], i));
        let oe1: [__m256; V] = std::array::from_fn(|i| ld(&|j| out[ns + 2 * j], i));
        let oo1: [__m256; V] = std::array::from_fn(|i| ld(&|j| out[ns + 2 * j + 1], i));
        let absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
        let mut lo = [_mm256_setzero_ps(); V];
        let mut hi = [_mm256_setzero_ps(); V];
        let il = |a: __m256, b: __m256| -> (__m256, __m256) {
            let l = _mm256_unpacklo_ps(a, b);
            let h = _mm256_unpackhi_ps(a, b);
            (_mm256_permute2f128_ps::<0x20>(l, h), _mm256_permute2f128_ps::<0x31>(l, h))
        };
        for (k, &yk) in y.iter().enumerate() {
            let yv = _mm256_set1_ps(yk);
            let mut nat = [_mm256_setzero_ps(); 16];
            let mut me = 0u64;
            let mut mo = 0u64;
            for i in 0..V {
                let e00 = _mm256_sub_ps(yv, oe0[i]);
                let e01 = _mm256_sub_ps(yv, oe1[i]);
                let e10 = _mm256_sub_ps(yv, oo0[i]);
                let e11 = _mm256_sub_ps(yv, oo1[i]);
                let me0 = _mm256_add_ps(lo[i], _mm256_mul_ps(e00, e00));
                let me1 = _mm256_add_ps(hi[i], _mm256_mul_ps(e01, e01));
                let mo0 = _mm256_add_ps(lo[i], _mm256_mul_ps(e10, e10));
                let mo1 = _mm256_add_ps(hi[i], _mm256_mul_ps(e11, e11));
                me |= (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(me1, me0)) as u64) << (8 * i);
                mo |= (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(mo1, mo0)) as u64) << (8 * i);
                // min_ps(a, b) = a < b ? a : b
                let (mut a, mut b) = il(_mm256_min_ps(me1, me0), _mm256_min_ps(mo1, mo0));
                if CONS && cons[k] >= 0 {
                    let p = pen[cons[k] as usize];
                    a = _mm256_add_ps(a, p);
                    b = _mm256_add_ps(b, p);
                }
                nat[2 * i] = a;
                nat[2 * i + 1] = b;
                if SOFT {
                    let de = _mm256_and_ps(_mm256_sub_ps(me0, me1), absmask);
                    let dd = _mm256_and_ps(_mm256_sub_ps(mo0, mo1), absmask);
                    let (a, b) = il(de, dd);
                    let dst = &mut self.delta[k * ns + 16 * i..k * ns + 16 * i + 16];
                    // SAFETY: `dst` is a bounds-checked 16-float slice.
                    unsafe {
                        _mm256_storeu_ps(dst.as_mut_ptr(), a);
                        _mm256_storeu_ps(dst.as_mut_ptr().add(8), b);
                    }
                }
            }
            lo.copy_from_slice(&nat[..V]);
            hi.copy_from_slice(&nat[V..2 * V]);
            self.surv64[k] = me as u128 | ((mo as u128) << 64);
            if k & 31 == 31 {
                let mut m = _mm256_min_ps(lo[0], hi[0]);
                for i in 1..V {
                    m = _mm256_min_ps(m, _mm256_min_ps(lo[i], hi[i]));
                }
                let m = _mm256_min_ps(m, _mm256_permute2f128_ps::<0x01>(m, m));
                let m = _mm256_min_ps(m, _mm256_shuffle_ps::<0b01_00_11_10>(m, m));
                let m = _mm256_min_ps(m, _mm256_shuffle_ps::<0b10_11_00_01>(m, m));
                for i in 0..V {
                    lo[i] = _mm256_sub_ps(lo[i], m);
                    hi[i] = _mm256_sub_ps(hi[i], m);
                }
            }
        }
        let mut pm = [0f32; 128];
        for i in 0..V {
            // SAFETY: bounds-checked 8-float slices.
            unsafe {
                _mm256_storeu_ps(pm[8 * i..8 * i + 8].as_mut_ptr(), lo[i]);
                _mm256_storeu_ps(pm[8 * (V + i)..8 * (V + i) + 8].as_mut_ptr(), hi[i]);
            }
        }
        let mut s = 0;
        for j in 1..ns {
            if pm[j] < pm[s] {
                s = j;
            }
        }
        s
    }

    /// Portable ACS (`H` = NS/2 butterflies), same layout and results as [`Self::acs_avx2`].
    fn acs_scalar<const NS: usize, const H: usize, const SOFT: bool, const CONS: bool>(&mut self, y: &[f32], cons: &[i8]) -> usize {
        let mut oe0 = [0f32; H];
        let mut oo0 = [0f32; H];
        let mut oe1 = [0f32; H];
        let mut oo1 = [0f32; H];
        for j in 0..H {
            oe0[j] = self.out[2 * j];
            oo0[j] = self.out[2 * j + 1];
            oe1[j] = self.out[NS + 2 * j];
            oo1[j] = self.out[NS + 2 * j + 1];
        }
        let mut pm = [0f32; NS];
        for (k, &yk) in y.iter().enumerate() {
            let mut np = [0f32; NS];
            let mut me = 0u64;
            let mut mo = 0u64;
            {
                let (lo, hi) = pm.split_at(H);
                for j in 0..H {
                    let e00 = yk - oe0[j];
                    let e01 = yk - oe1[j];
                    let e10 = yk - oo0[j];
                    let e11 = yk - oo1[j];
                    let me0 = lo[j] + e00 * e00;
                    let me1 = hi[j] + e01 * e01;
                    let mo0 = lo[j] + e10 * e10;
                    let mo1 = hi[j] + e11 * e11;
                    me |= ((me1 < me0) as u64) << j;
                    mo |= ((mo1 < mo0) as u64) << j;
                    np[2 * j] = if me1 < me0 { me1 } else { me0 };
                    np[2 * j + 1] = if mo1 < mo0 { mo1 } else { mo0 };
                    if SOFT {
                        self.delta[k * NS + 2 * j] = (me0 - me1).abs();
                        self.delta[k * NS + 2 * j + 1] = (mo0 - mo1).abs();
                    }
                }
            }
            if CONS && cons[k] >= 0 {
                for (st, v) in np.iter_mut().enumerate() {
                    if ((st & 1) ^ ((st >> 2) & 1)) as i8 != cons[k] {
                        *v += PRUNED;
                    }
                }
            }
            pm = np;
            self.surv64[k] = me as u128 | ((mo as u128) << 64);
            if k & 31 == 31 {
                let mn = pm.iter().copied().fold(f32::INFINITY, f32::min);
                for v in pm.iter_mut() {
                    *v -= mn;
                }
            }
        }
        let mut s = 0;
        for j in 1..NS {
            if pm[j] < pm[s] {
                s = j;
            }
        }
        s
    }

    /// Hagenauer SOVA update over a window of `W` steps (fast-path survivor layout; same
    /// algorithm as [`Self::sova`]).
    fn sova64(&self, n: usize, bits: &[u8], rel: &mut [f32]) {
        const W: usize = 24;
        let ns = self.ns;
        let top = self.m - 1;
        let path = &self.path;
        rel[..n].fill(f32::INFINITY);
        for k in 0..n {
            let sk = path[k] as usize;
            let dk = self.delta[k * ns + sk];
            let d = self.dec(k, sk);
            let mut s = (sk >> 1) | ((1 - d) << top);
            let mut j = k;
            while j > 0 && k - j < W {
                j -= 1;
                if (s & 1) as u8 != bits[j] && dk < rel[j] {
                    rel[j] = dk;
                }
                s = (s >> 1) | (self.dec(j, s) << top);
                if j > 0 && s == path[j - 1] as usize {
                    break;
                }
            }
        }
        for r in rel[..n].iter_mut() {
            if !r.is_finite() {
                *r = 1e3;
            }
        }
    }
    fn detect_generic(&mut self, y: &[f32], bits: &mut [u8], rel: Option<&mut [f32]>) {
        self.detect_generic_c(y, bits, rel, None)
    }

    /// Soft detection with a-priori known precoded data bits: `cons[k]` = 0/1 requires
    /// `a_k ^ a_{k-2}` (the recorded data bit before the 1/(1+D^2) precoder) to equal it,
    /// -1 = unconstrained. Branches that violate a constraint are pruned, so error events
    /// cannot extend into known bits (ECC feedback to the detector; generic f32 path, used
    /// only for blocks the product decoder could not repair).
    pub fn detect_constrained(&mut self, y: &[f32], bits: &mut [u8], rel: Option<&mut [f32]>, cons: &[i8]) {
        assert!(cons.len() >= y.len() && self.m >= 2);
        if !matches!(self.ns, 8 | 16 | 32 | 64 | 128) {
            let soft = std::mem::replace(&mut self.soft, true);
            self.detect_generic_c(y, bits, rel, Some(cons));
            self.soft = soft;
            return;
        }
        let n = y.len();
        assert!(bits.len() >= n);
        self.surv64.clear();
        self.surv64.resize(n, 0);
        let soft = rel.is_some();
        if soft {
            self.delta.clear();
            self.delta.resize(n * self.ns, 0.0);
        }
        let s_end = self.acs_cons(y, cons, soft);
        let top = self.m - 1;
        let mut s = s_end;
        self.path.clear();
        self.path.resize(n, 0);
        for k in (0..n).rev() {
            bits[k] = (s & 1) as u8;
            self.path[k] = s as u8;
            s = (s >> 1) | (self.dec(k, s) << top);
        }
        if let Some(rel) = rel {
            self.sova64(n, bits, rel);
        }
    }

    /// Soft ACS with constraints (see [`Self::detect_constrained`]): a new state's newest
    /// bits are a_k (bit 0) and a_{k-2} (bit 2), so a constraint prunes whole states. Both
    /// predecessors of a state carry the same penalty: decisions and metric differences are
    /// those of the unconstrained ACS on the remaining states.
    fn acs_cons(&mut self, y: &[f32], cons: &[i8], soft: bool) -> usize {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        if self.ns >= 16 {
            // SAFETY: AVX2 is enabled for the whole build (cfg above).
            return unsafe {
                match (self.ns, soft) {
                    (16, true) => self.acs_avx2::<1, true, true>(y, cons),
                    (32, true) => self.acs_avx2::<2, true, true>(y, cons),
                    (64, true) => self.acs_avx2::<4, true, true>(y, cons),
                    (_, true) => self.acs_avx2::<8, true, true>(y, cons),
                    (16, false) => self.acs_avx2::<1, false, true>(y, cons),
                    (32, false) => self.acs_avx2::<2, false, true>(y, cons),
                    (64, false) => self.acs_avx2::<4, false, true>(y, cons),
                    (_, false) => self.acs_avx2::<8, false, true>(y, cons),
                }
            };
        }
        match (self.ns, soft) {
            (8, true) => self.acs_scalar::<8, 4, true, true>(y, cons),
            (16, true) => self.acs_scalar::<16, 8, true, true>(y, cons),
            (32, true) => self.acs_scalar::<32, 16, true, true>(y, cons),
            (64, true) => self.acs_scalar::<64, 32, true, true>(y, cons),
            (_, true) => self.acs_scalar::<128, 64, true, true>(y, cons),
            (8, false) => self.acs_scalar::<8, 4, false, true>(y, cons),
            (16, false) => self.acs_scalar::<16, 8, false, true>(y, cons),
            (32, false) => self.acs_scalar::<32, 16, false, true>(y, cons),
            (64, false) => self.acs_scalar::<64, 32, false, true>(y, cons),
            (_, false) => self.acs_scalar::<128, 64, false, true>(y, cons),
        }
    }

    fn detect_generic_c(&mut self, y: &[f32], bits: &mut [u8], rel: Option<&mut [f32]>, cons: Option<&[i8]>) {
        let n = y.len();
        assert!(bits.len() >= n);
        let ns = self.ns;
        let mask = ns - 1;
        let top = self.m - 1;
        self.surv.clear();
        self.surv.resize(n, 0);
        if self.soft {
            self.delta.clear();
            self.delta.resize(n * ns, 0.0);
        }
        self.pm[..ns].fill(0.0);
        for k in 0..n {
            let yk = y[k];
            let mut word: u128 = 0;
            // new state ns_ = ((s << 1) | b) & mask; predecessors s0 = ns_ >> 1, s1 = s0 | 1<<top
            for nsx in 0..ns {
                let b = nsx & 1;
                let s0 = nsx >> 1;
                let s1 = s0 | (1 << top);
                let e0 = yk - self.out[(s0 << 1) | b];
                let e1 = yk - self.out[(s1 << 1) | b];
                let mut m0 = self.pm[s0] + e0 * e0;
                let mut m1 = self.pm[s1] + e1 * e1;
                if let Some(c) = cons {
                    // predecessor bit 1 = a_{k-2}
                    let ck = c[k];
                    if ck >= 0 {
                        if (b ^ ((s0 >> 1) & 1)) as i8 != ck {
                            m0 += PRUNED;
                        }
                        if (b ^ ((s1 >> 1) & 1)) as i8 != ck {
                            m1 += PRUNED;
                        }
                    }
                }
                let (m, d) = if m1 < m0 { (m1, 1u128) } else { (m0, 0u128) };
                self.npm[nsx] = m;
                word |= d << nsx;
                if self.soft {
                    self.delta[k * ns + nsx] = (m0 - m1).abs();
                }
            }
            self.surv[k] = word;
            // normalize
            let mn = self.npm[..ns].iter().copied().fold(f32::INFINITY, f32::min);
            for (p, q) in self.pm[..ns].iter_mut().zip(self.npm[..ns].iter()) {
                *p = q - mn;
            }
        }
        // traceback from best state
        let mut s = (0..ns).min_by(|&a, &b| self.pm[a].total_cmp(&self.pm[b])).unwrap();
        let mut path_states = if self.soft { vec![0usize; n] } else { Vec::new() };
        for k in (0..n).rev() {
            bits[k] = (s & 1) as u8;
            if self.soft {
                path_states[k] = s;
            }
            let d = ((self.surv[k] >> s) & 1) as usize;
            s = (s >> 1) | (d << top);
        }
        let _ = mask;
        if let Some(rel) = rel {
            self.sova(n, bits, &path_states, rel);
        }
    }

    /// Hagenauer SOVA update over a window of `W` steps.
    fn sova(&self, n: usize, bits: &[u8], path: &[usize], rel: &mut [f32]) {
        const W: usize = 24;
        let ns = self.ns;
        let top = self.m - 1;
        for r in rel[..n].iter_mut() {
            *r = f32::INFINITY;
        }
        for k in 0..n {
            let sk = path[k];
            let dk = self.delta[k * ns + sk];
            // competing path: take the other predecessor at step k and trace back
            let d = ((self.surv[k] >> sk) & 1) as usize;
            let mut s = (sk >> 1) | ((1 - d) << top);
            // the competing path's bit at time k equals the survivor's (same state => same newest bit),
            // differences appear at k-1, k-2, ... (bit of state at time j is its LSB)
            let mut j = k;
            while j > 0 && k - j < W {
                j -= 1;
                if (s & 1) as u8 != bits[j] && dk < rel[j] {
                    rel[j] = dk;
                }
                let dj = ((self.surv[j] >> s) & 1) as usize;
                s = (s >> 1) | (dj << top);
                if s == path[j.saturating_sub(1)] && j > 0 {
                    // merged with survivor — no further disagreements
                    break;
                }
            }
        }
        for r in rel[..n].iter_mut() {
            if !r.is_finite() {
                *r = 1e3;
            }
        }
        let _ = ns;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpr_signal(n: usize, noise: f32, seed: u64) -> (Vec<f32>, Vec<u8>, Vec<f32>) {
        gpr_signal_f(&[0.3f32, 0.7, 1.0, 0.7, 0.3], n, noise, seed)
    }

    fn gpr_signal_f(f: &[f32], n: usize, noise: f32, seed: u64) -> (Vec<f32>, Vec<u8>, Vec<f32>) {
        let c = transition_to_nrz(f);
        let mut seed = seed;
        let a: Vec<u8> = (0..n).map(|_| (xorshift(&mut seed) & 1) as u8).collect();
        let m = c.len() - 1;
        let mut y = vec![0f32; n];
        for k in 0..n {
            let mut acc = 0.0;
            for i in 0..=m {
                let s = if k >= i { 2.0 * a[k - i] as f32 - 1.0 } else { -1.0 };
                acc += c[i] * s;
            }
            let nz = ((xorshift(&mut seed) % 1000) as f32 / 1000.0 - 0.5) * noise;
            y[k] = acc + nz;
        }
        (c, a, y)
    }

    /// The fast paths (SIMD and portable) must give exactly the decisions and reliabilities
    /// of the generic ACS + SOVA.
    #[test]
    fn fast_paths_match_generic() {
        let targets: [&[f32]; 4] = [&[0.5, 1.0, 0.5], &[0.3, 1.0, 0.7, 0.2], &[0.3, 0.7, 1.0, 0.7, 0.3], &[0.1, 0.25, 0.6, 1.0, 0.6, 0.25, 0.1]];
        for ((seed, noise), f) in [(1u64, 0.1f32), (2, 1.0), (3, 2.0), (4, 3.0)].into_iter().flat_map(|sn| targets.iter().map(move |f| (sn, *f))) {
            let (c, _a, y) = gpr_signal_f(f, 900, noise, seed);
            let n = y.len();
            let mut v = Viterbi::new(&c, true);
            v.int_metrics = false;
            let (mut b1, mut b2) = (vec![0u8; n], vec![0u8; n]);
            let (mut r1, mut r2) = (vec![0f32; n], vec![0f32; n]);
            v.detect(&y, &mut b1, None);
            v.detect_generic(&y, &mut b2, None);
            assert_eq!(b1, b2, "hard, seed {seed}");
            v.detect(&y, &mut b1, Some(&mut r1));
            v.detect_generic(&y, &mut b2, Some(&mut r2));
            assert_eq!(b1, b2, "soft bits, seed {seed}");
            // the generic path renormalizes every step: reliabilities agree up to rounding
            let worst = r1.iter().zip(&r2).map(|(a, b)| (a - b).abs() / b.abs().max(1.0)).fold(0f32, f32::max);
            assert!(worst < 1e-4, "soft rel, seed {seed}: rel. diff {worst}");
            // portable path
            v.surv64.resize(n, 0);
            v.delta.resize(n * v.ns, 0.0);
            let s1 = v.acs(&y, true);
            let d1 = (v.surv64.clone(), v.delta.clone());
            let s2 = match v.ns {
                8 => v.acs_scalar::<8, 4, true, false>(&y, &[]),
                16 => v.acs_scalar::<16, 8, true, false>(&y, &[]),
                32 => v.acs_scalar::<32, 16, true, false>(&y, &[]),
                64 => v.acs_scalar::<64, 32, true, false>(&y, &[]),
                _ => v.acs_scalar::<128, 64, true, false>(&y, &[]),
            };
            assert_eq!(s1, s2);
            assert_eq!(d1, (v.surv64.clone(), v.delta.clone()));
        }
    }

    /// Constrained detection: the fast (SIMD / portable) paths prune states exactly like the
    /// generic path prunes branches; known data bits are always honoured, and knowing part
    /// of the bits removes error events in the unknown rest.
    #[test]
    fn constrained_detection() {
        let targets: [&[f32]; 3] = [&[0.5, 1.0, 0.5], &[0.3, 0.7, 1.0, 0.7, 0.3], &[0.1, 0.25, 0.6, 1.0, 0.6, 0.25, 0.1]];
        let (mut err_free, mut err_cons) = (0usize, 0usize);
        for (seed, f) in (1u64..9).flat_map(|s| targets.iter().map(move |f| (s, *f))) {
            let (c, a, y) = gpr_signal_f(f, 2000, 0.9, seed);
            let n = y.len();
            let mut v = Viterbi::new(&c, true);
            // every other run of 24 bits known (as with ECC-confirmed bytes)
            let cons: Vec<i8> = (0..n).map(|k| if k >= 2 && (k / 24) % 2 == 0 { (a[k] ^ a[k - 2]) as i8 } else { -1 }).collect();
            let (mut b0, mut b1, mut b2) = (vec![0u8; n], vec![0u8; n], vec![0u8; n]);
            let (mut r0, mut r1, mut r2) = (vec![0f32; n], vec![0f32; n], vec![0f32; n]);
            v.detect(&y, &mut b0, Some(&mut r0));
            v.detect_constrained(&y, &mut b1, Some(&mut r1), &cons);
            let mut bh = vec![0u8; n];
            v.detect_constrained(&y, &mut bh, None, &cons);
            assert_eq!(b1, bh, "constrained soft vs hard, seed {seed}");
            v.detect_generic_c(&y, &mut b2, Some(&mut r2), Some(&cons));
            assert_eq!(b1, b2, "constrained fast vs generic, seed {seed}");
            for k in 2..n {
                if cons[k] >= 0 {
                    assert_eq!((b1[k] ^ b1[k - 2]) as i8, cons[k], "constraint violated at {k}");
                }
            }
            // error count on the unknown bits only (skip the unknown start state)
            let unk = |b: &[u8]| (16..n).filter(|&k| cons[k] < 0 && (b[k] ^ b[k - 2]) != (a[k] ^ a[k - 2])).count();
            err_free += unk(&b0);
            err_cons += unk(&b1);
        }
        assert!(err_free > 50, "noise too low for the test: {err_free}");
        assert!(err_cons * 10 < err_free * 9, "constraints should remove error events: {err_cons} vs {err_free}");
    }

    /// The i16 hard detector must lose (almost) nothing against f32: bit error rates on
    /// noisy GPR signals (uniform noise, several levels and targets) within 3 % + 2 errors.
    #[test]
    fn int_metrics_ber() {
        let targets: [&[f32]; 3] = [&[0.3, 0.7, 1.0, 0.7, 0.3], &[0.1, 0.25, 0.6, 1.0, 0.6, 0.25], &[0.2, 0.5, 1.0, 0.8, 0.4, 0.2, 0.1]];
        for f in targets {
            for (seed, noise) in [(11u64, 1.2f32), (12, 1.6), (13, 2.0), (14, 0.3)] {
                let mut ef = 0usize;
                let mut ei = 0usize;
                let mut same = 0usize;
                let mut tot = 0usize;
                for rep in 0..40 {
                    let (c, a, y) = gpr_signal_f(f, 800, noise, seed * 1000 + rep);
                    let n = y.len();
                    let mut v = Viterbi::new(&c, false);
                    assert!(v.ns >= 32);
                    let (mut b1, mut b2) = (vec![0u8; n], vec![0u8; n]);
                    v.int_metrics = false;
                    v.detect(&y, &mut b1, None);
                    v.int_metrics = true;
                    v.detect(&y, &mut b2, None);
                    let m = c.len();
                    ef += (m..n).filter(|&k| b1[k] != a[k]).count();
                    ei += (m..n).filter(|&k| b2[k] != a[k]).count();
                    same += (0..n).filter(|&k| b1[k] == b2[k]).count();
                    tot += n;
                }
                println!("target {f:?} noise {noise}: errors f32 {ef} i16 {ei} | agree {:.5}", same as f64 / tot as f64);
                assert!(ei as f64 <= ef as f64 * 1.03 + 2.0, "i16 BER worse: {ei} vs {ef}");
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_viterbi() {
        let (c, _a, y) = gpr_signal(800, 1.0, 7);
        let mut v = Viterbi::new(&c, true);
        let mut bits = vec![0u8; y.len()];
        let mut rel = vec![0f32; y.len()];
        let reps = 2_000;
        let mut best = [f64::INFINITY; 4];
        for _round in 0..20 {
            for which in 0..4 {
                let t0 = std::time::Instant::now();
                let r = if which >= 3 { reps / 10 } else { reps };
                for _ in 0..r {
                    match which {
                        0 => v.detect(std::hint::black_box(&y), &mut bits, None),
                        1 => v.detect(std::hint::black_box(&y), &mut bits, Some(&mut rel)),
                        2 => {
                            v.int_metrics = false;
                            v.detect(std::hint::black_box(&y), &mut bits, None);
                            v.int_metrics = true;
                        }
                        _ => v.detect_generic(std::hint::black_box(&y), &mut bits, Some(&mut rel)),
                    }
                }
                best[which] = best[which].min(t0.elapsed().as_secs_f64() * 1e9 / (r * y.len()) as f64);
            }
        }
        println!("viterbi 32 states ns/bit (best of 20): i16 hard {:.2} soft {:.2} | f32 hard {:.2} | generic soft {:.2}", best[0], best[1], best[2], best[3]);
    }

    #[test]
    #[ignore]
    fn bench_viterbi_parts() {
        let (c, _a, y) = gpr_signal(800, 1.0, 7);
        let mut v = Viterbi::new(&c, false);
        let n = y.len();
        v.surv64.resize(n, 0);
        let mut bits = vec![0u8; n];
        let mut best = [f64::INFINITY; 3];
        for _ in 0..20 {
            let t0 = std::time::Instant::now();
            for _ in 0..2000 {
                std::hint::black_box(v.acs_int(std::hint::black_box(&y)));
            }
            best[0] = best[0].min(t0.elapsed().as_secs_f64() * 1e9 / (2000 * n) as f64);
            let t0 = std::time::Instant::now();
            for _ in 0..2000 {
                std::hint::black_box(v.acs(std::hint::black_box(&y), false));
            }
            best[1] = best[1].min(t0.elapsed().as_secs_f64() * 1e9 / (2000 * n) as f64);
            let t0 = std::time::Instant::now();
            for _ in 0..2000 {
                // SAFETY: test binary built with AVX2.
                std::hint::black_box(unsafe { v.acs_i16_32() });
            }
            println!("acs_i16_32 only {:.2}", t0.elapsed().as_secs_f64() * 1e9 / (2000 * n) as f64);
            let t0 = std::time::Instant::now();
            for _ in 0..2000 {
                v.detect(std::hint::black_box(&y), &mut bits, None);
            }
            best[2] = best[2].min(t0.elapsed().as_secs_f64() * 1e9 / (2000 * n) as f64);
        }
        println!("ns/bit: acs i16 {:.2} | acs f32 {:.2} | detect (i16 + traceback) {:.2}", best[0], best[1], best[2]);
    }

    fn xorshift(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    #[test]
    fn noiseless_gpr() {
        let f = [0.3f32, 0.7, 1.0, 0.7, 0.3];
        let c = transition_to_nrz(&f);
        let mut v = Viterbi::new(&c, true);
        let mut seed = 0x1234_5678_9abc_def0u64;
        let n = 2000;
        let a: Vec<u8> = (0..n).map(|_| (xorshift(&mut seed) & 1) as u8).collect();
        let m = c.len() - 1;
        let mut y = vec![0f32; n];
        for k in 0..n {
            let mut acc = 0.0;
            for i in 0..=m {
                let s = if k >= i { 2.0 * a[k - i] as f32 - 1.0 } else { -1.0 };
                acc += c[i] * s;
            }
            // small noise
            let nz = ((xorshift(&mut seed) % 1000) as f32 / 1000.0 - 0.5) * 0.1;
            y[k] = acc + nz;
        }
        let mut bits = vec![0u8; n];
        let mut rel = vec![0f32; n];
        v.detect(&y, &mut bits, Some(&mut rel));
        let errs = (m..n).filter(|&k| bits[k] != a[k]).count();
        assert_eq!(errs, 0);
    }
}
