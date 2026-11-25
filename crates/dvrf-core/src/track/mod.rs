//! Track assembly and product-code decoding.
//!
//! A track's audio and video sectors are each a Reed-Solomon product code:
//! rows = sync blocks (inner RS(85,77) over bytes 5..89), columns = byte positions
//! 5..81 across sync blocks (outer RS(14,9) audio / RS(149,138) video).
//!
//! Decoding (better than the classic deck approach of "inner corrects ≤ t, flags, outer
//! erases"):
//! 1. inner: errors-only with a conservative correction limit; on failure,
//!    reliability-guided erasure decoding (Chase/GMD-style) using SOVA byte reliabilities.
//! 2. outer: erasures = rows still failing; errors-and-erasures per column.
//! 3. iterate: rows fully repaired by the outer code re-enter as known-good; rows whose
//!    inner correction conflicts with the outer code are re-flagged.

use crate::ecc::{self, RsCode};
use crate::format::SectorKind;
use crate::phy::reader::{IdStatus, RawSyncBlock};

pub mod hd2;
pub mod store;

/// Status of a row (sync block) after decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RowStatus {
    /// Not read at all.
    #[default]
    Missing,
    /// Read, inner code clean.
    Clean,
    /// Inner code corrected `n` symbols.
    InnerCorrected(u8),
    /// Repaired by the outer code.
    OuterCorrected,
    /// Still bad after all decoding.
    Failed,
}

impl RowStatus {
    pub fn good(&self) -> bool {
        matches!(self, RowStatus::Clean | RowStatus::InnerCorrected(_) | RowStatus::OuterCorrected)
    }
}

/// Product-code sector buffer: `rows` × 77 payload bytes (+ 8 inner parity).
#[derive(Clone)]
pub struct Sector {
    pub first_syb: u8,
    pub rows: usize,
    pub data: Vec<[u8; 85]>,
    pub rel: Vec<[f32; 85]>,
    pub id: Vec<[u8; 2]>,
    pub status: Vec<RowStatus>,
    /// Bytes that the outer code had to correct per column (diagnostic)
    pub outer_fixes: usize,
    pub outer_failed_cols: usize,
}

impl Sector {
    pub fn new(first_syb: u8, rows: usize) -> Self {
        Sector {
            first_syb,
            rows,
            data: vec![[0u8; 85]; rows],
            rel: vec![[0f32; 85]; rows],
            id: vec![[0u8; 2]; rows],
            status: vec![RowStatus::Missing; rows],
            outer_fixes: 0,
            outer_failed_cols: 0,
        }
    }

    pub fn good_rows(&self) -> usize {
        self.status.iter().filter(|s| s.good()).count()
    }

    /// Insert a raw block; keeps the better of two copies (clean > not clean, then
    /// higher minimum reliability).
    pub fn insert(&mut self, b: &RawSyncBlock) {
        if b.nbytes != 90 {
            return;
        }
        let Some(i) = (b.syb as usize).checked_sub(self.first_syb as usize) else { return };
        if i >= self.rows {
            return;
        }
        let new_clean = b.inner_clean;
        let replace = match self.status[i] {
            RowStatus::Missing => true,
            RowStatus::Clean => false,
            _ => new_clean || mean_rel(&b.rel[5..90]) > mean_rel(&self.rel[i]),
        };
        if replace {
            self.data[i].copy_from_slice(&b.bytes[5..90]);
            self.rel[i].copy_from_slice(&b.rel[5..90]);
            self.id[i] = [b.id[0], b.id[1]];
            self.status[i] = if new_clean { RowStatus::Clean } else { RowStatus::Failed };
        }
    }

    /// Full iterative product decode of this sector with the given outer code.
    pub fn decode(&mut self, outer: &RsCode, opts: &DecodeOptions) {
        let inner = RsCode::dv_inner();
        for i in 0..self.rows {
            if self.status[i] == RowStatus::Failed {
                self.status[i] = inner_decode(inner, &mut self.data[i], &self.rel[i], opts);
            }
        }
        self.outer_fixes = 0;
        for _iter in 0..opts.iterations {
            let changed = self.outer_pass(outer, opts);
            if !changed {
                break;
            }
        }
    }

    /// One soft outer pass over all 85 columns, then re-validation of bad rows.
    /// Returns true if anything changed.
    fn outer_pass(&mut self, outer: &RsCode, opts: &DecodeOptions) -> bool {
        let n = self.rows;
        debug_assert_eq!(n, outer.n());
        let bad: Vec<usize> = (0..n).filter(|&i| !self.status[i].good()).collect();
        let r = outer.parity();
        self.outer_failed_cols = 0;
        let mut changed = false;
        let mut col = vec![0u8; n];
        let mut cand: Vec<usize> = Vec::with_capacity(bad.len());
        for c in 0..85 {
            for (i, row) in self.data.iter().enumerate() {
                col[i] = row[c];
            }
            if outer.is_valid(&col) {
                continue;
            }
            // candidate erasures: bytes of bad rows, least reliable first
            cand.clear();
            cand.extend_from_slice(&bad);
            cand.sort_by(|&a, &b| self.rel[a][c].total_cmp(&self.rel[b][c]));
            let orig = col.clone();
            let mut ok = false;
            // trial erasure counts: all bad rows if they fit, otherwise subsets that leave
            // at least one parity symbol of detection margin.
            let mut trials: [usize; 8] = [usize::MAX; 8];
            let mut nt = 0;
            if cand.len() <= r {
                trials[nt] = cand.len();
                nt += 1;
            }
            // erasure counts to try (least reliable bytes of bad rows first); every trial must
            // leave >= 1 parity symbol unused (checked below) to catch mis-corrections
            let wide: [usize; 6] = [r - 1, r - 2, r - 3, r - 4, 2, 0];
            let subsets: &[usize] = if !opts.soft_outer {
                &[0]
            } else if opts.wide_outer {
                &wide
            } else {
                &[r - 2, r - 4, r - 6, 2, 0]
            };
            for &f in subsets {
                if f < cand.len() && nt < trials.len() && !trials[..nt].contains(&f) {
                    trials[nt] = f;
                    nt += 1;
                }
            }
            for &f in &trials[..nt] {
                let full = f == cand.len();
                match outer.decode(&mut col, &cand[..f]) {
                    // an error-free (Clean) row is far more trustworthy than a column decode
                    // that would change it: treat that as a mis-correction
                    Ok(info) if (full || f + 2 * info.errors < r) && !(opts.wide_outer && (0..n).any(|i| col[i] != orig[i] && self.status[i] == RowStatus::Clean)) => {
                        ok = true;
                        break;
                    }
                    _ => col.copy_from_slice(&orig),
                }
            }
            if !ok {
                self.outer_failed_cols += 1;
                continue;
            }
            for i in 0..n {
                if col[i] != orig[i] {
                    self.data[i][c] = col[i];
                    self.rel[i][c] = 1e3;
                    self.outer_fixes += 1;
                    changed = true;
                    if self.status[i].good() {
                        // a row we believed good was wrong (inner mis-correction)
                        self.status[i] = RowStatus::OuterCorrected;
                    }
                }
            }
        }
        let inner = RsCode::dv_inner();
        // With more bad rows than parity symbols, a clean-looking column proves nothing
        // about rows that were never read; only rows with real data can be validated.
        let can_fill_missing = bad.len() <= r;
        for &i in &bad {
            if self.status[i] == RowStatus::Missing && !can_fill_missing {
                continue;
            }
            if inner.is_valid(&self.data[i]) {
                self.status[i] = RowStatus::OuterCorrected;
                changed = true;
            } else if self.status[i] != RowStatus::Missing {
                let st = inner_decode(inner, &mut self.data[i], &self.rel[i], opts);
                if st.good() {
                    self.status[i] = st;
                    changed = true;
                }
            }
        }
        changed
    }
}

fn mean_rel(r: &[f32]) -> f32 {
    r.iter().map(|v| v.min(50.0)).sum::<f32>() / r.len() as f32
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecodeOptions {
    /// Max symbols the inner code may correct in errors-only mode (≤ 4). Lower = fewer
    /// mis-corrections, more work for the outer code.
    pub inner_max_errors: usize,
    /// Enable reliability-guided erasure attempts on inner failures.
    pub inner_erasure_trials: bool,
    pub iterations: usize,
    /// Use per-byte reliabilities to choose outer-code erasures (vs. whole-row erasures).
    pub soft_outer: bool,
    /// More erasure-count trials per column, and never let a column decode change a
    /// row whose inner codeword was error-free.
    pub wide_outer: bool,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        DecodeOptions { inner_max_errors: 4, inner_erasure_trials: true, iterations: 4, soft_outer: true, wide_outer: std::env::var_os("DVRF_NARROWOUTER").is_none() }
    }
}

/// Decode one inner codeword (85 bytes) in place.
pub fn inner_decode(code: &RsCode, cw: &mut [u8; 85], rel: &[f32; 85], opts: &DecodeOptions) -> RowStatus {
    let orig = *cw;
    if let Ok(info) = code.decode(cw, &[]) {
        if info.corrected() <= opts.inner_max_errors {
            return if info.corrected() == 0 { RowStatus::Clean } else { RowStatus::InnerCorrected(info.corrected() as u8) };
        }
        *cw = orig;
    }
    if !opts.inner_erasure_trials {
        return RowStatus::Failed;
    }
    // Chase-style: erase the f least reliable bytes. Keep at least 2 parity symbols of
    // redundancy unused (f + 2e <= 6) so a wrong guess is detected with high probability.
    let mut idx: [usize; 85] = std::array::from_fn(|i| i);
    idx.sort_by(|&a, &b| rel[a].total_cmp(&rel[b]));
    for f in [2usize, 4, 6, 1, 3, 5] {
        let mut er = [0usize; 8];
        er[..f].copy_from_slice(&idx[..f]);
        if let Ok(info) = code.decode(cw, &er[..f]) {
            // accept only if the decoding didn't need extra unknown errors beyond a small margin
            if f + 2 * info.errors <= 6 {
                return RowStatus::InnerCorrected(info.corrected() as u8);
            }
        }
        *cw = orig;
    }
    RowStatus::Failed
}

/// Everything recovered from one track.
#[derive(Clone)]
pub struct DecodedTrack {
    pub audio: Sector,
    pub video: Sector,
    /// Subcode sync blocks 0..11: (ID0, ID1, 5 data bytes), None if unreadable.
    pub subcode: [Option<[u8; 7]>; 12],
    /// Track pair number (from IDs, majority vote).
    pub track_pair: Option<u8>,
    /// Sequence number (high nibble of ID0 of payload blocks), majority vote.
    pub seq: Option<u8>,
    /// Absolute track number from subcode IDs.
    pub abs_track: Option<u32>,
    /// Blank flag (true = continuous with the previous track).
    pub blank_flag: Option<bool>,
    /// Raw ABST/BF byte of each subcode sync block (ID0 low nibble, ID1 high nibble).
    pub abst_parts: [Option<u8>; 12],
}

/// Subcode RS(14,10) over GF(16): errors-only with ≤ 1 correction, else erase the 2 or 3
/// least reliable nibbles (no unknown errors allowed) — keeps ≥ 1 symbol of detection.
fn subcode_soft_decode(d: &mut [u8; 7], rel: &[f32]) -> bool {
    let orig = *d;
    if matches!(ecc::rs::subcode_decode(d, &[]), Ok(i) if i.corrected() <= 1) {
        return true;
    }
    *d = orig;
    // nibble reliabilities: both nibbles of a byte share the byte's reliability
    let mut idx: [usize; 14] = std::array::from_fn(|i| i);
    idx.sort_by(|&a, &b| rel[a / 2].total_cmp(&rel[b / 2]));
    for f in [2usize, 3] {
        if let Ok(i) = ecc::rs::subcode_decode(d, &idx[..f]) {
            if i.errors == 0 {
                return true;
            }
        }
        *d = orig;
    }
    false
}

/// Absolute track number + blank flag from the per-sync-block ID bytes
/// (IEC 61834-2 figs. 42/43: groups of 3 sync blocks carry ABST[6:0]|BF, ABST[14:7],
/// ABST[22:15]; four groups per track). Majority vote over complete groups.
pub fn abst_from_parts(parts: &[Option<u8>; 12]) -> Option<(u32, bool)> {
    let mut cand: [(u32, bool, u8); 4] = [(0, false, 0); 4];
    let mut n = 0;
    for g in 0..4 {
        if let (Some(a), Some(b), Some(c)) = (parts[3 * g], parts[3 * g + 1], parts[3 * g + 2]) {
            let v = ((a as u32) >> 1) | ((b as u32) << 7) | ((c as u32) << 15);
            cand[n] = (v, a & 1 == 1, 0);
            n += 1;
        }
    }
    if n == 0 {
        return None;
    }
    for i in 0..n {
        cand[i].2 = (0..n).filter(|&j| cand[j].0 == cand[i].0).count() as u8;
    }
    let best = cand[..n].iter().max_by_key(|c| c.2).unwrap();
    // with ≥ 2 groups require agreement
    (n == 1 || best.2 >= 2).then_some((best.0, best.1))
}

impl DecodedTrack {
    pub fn new() -> Self {
        DecodedTrack {
            audio: Sector::new(2, 14),
            video: Sector::new(19, 149),
            subcode: [None; 12],
            track_pair: None,
            seq: None,
            abs_track: None,
            blank_flag: None,
            abst_parts: [None; 12],
        }
    }

    /// Build from the raw blocks of one head pass.
    pub fn from_blocks(blocks: &[RawSyncBlock]) -> Self {
        let mut t = DecodedTrack::new();
        t.add_blocks(blocks);
        t
    }

    pub fn add_blocks(&mut self, blocks: &[RawSyncBlock]) {
        let mut trp = [0u16; 16];
        let mut seq = [0u16; 16];
        for b in blocks {
            match b.kind {
                SectorKind::Audio | SectorKind::Video => {
                    if b.syb <= 16 {
                        self.audio.insert(b)
                    } else {
                        self.video.insert(b)
                    }
                    if b.id_status == IdStatus::Ok {
                        trp[(b.id[0] & 15) as usize] += 1;
                        if matches!(b.syb, 2..=10 | 19..=156) {
                            seq[(b.id[0] >> 4) as usize] += 1;
                        }
                    }
                }
                SectorKind::Subcode => {
                    let i = b.syb as usize;
                    if i < 12 && b.id_status == IdStatus::Ok {
                        self.abst_parts[i] = Some(((b.id[0] & 0x0f) << 4) | (b.id[1] >> 4));
                    }
                    if i < 12 && b.id_status != IdStatus::Inferred {
                        let mut d = [0u8; 7];
                        d.copy_from_slice(&b.bytes[5..12]);
                        // GF(16) RS(14,10) mis-corrects often beyond 1 symbol: accept ≤ 1 fix
                        let ok = b.inner_clean || subcode_soft_decode(&mut d, &b.rel[5..12]);
                        if ok && self.subcode[i].is_none() {
                            let mut v = [0u8; 7];
                            v[0] = b.id[0];
                            v[1] = b.id[1];
                            v[2..].copy_from_slice(&d[..5]);
                            self.subcode[i] = Some(v);
                        }
                    }
                }
                SectorKind::Iti | SectorKind::Main => {}
            }
        }
        let vote = |h: &[u16; 16]| {
            let (i, c) = h.iter().enumerate().max_by_key(|(_, c)| **c).unwrap();
            (*c > 0).then_some(i as u8)
        };
        if let Some(v) = vote(&trp) {
            self.track_pair = Some(v);
        }
        if let Some(v) = vote(&seq) {
            self.seq = Some(v);
        }
        if let Some((a, bf)) = abst_from_parts(&self.abst_parts) {
            self.abs_track = Some(a);
            self.blank_flag = Some(bf);
        }
    }

    pub fn decode(&mut self, opts: &DecodeOptions) {
        self.audio.decode(RsCode::dv_audio_outer(), opts);
        self.video.decode(RsCode::dv_video_outer(), opts);
    }
}

impl Default for DecodedTrack {
    fn default() -> Self {
        Self::new()
    }
}
