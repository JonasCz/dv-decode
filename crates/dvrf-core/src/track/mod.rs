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
//!
//! Iterative mode (`DecodeOptions::turbo`, default; `DVRF_NOTURBO=1` = the decoder before
//! 2026-11-25):
//! * every column decode confirms the bytes of the bad rows in its column (`Sector::ver`);
//!   a bad row is re-decoded with its unconfirmed bytes as erasures (≤ 7, one spare
//!   symbol), and confirmed bytes are never Chase erasure candidates;
//! * every acceptance rule keeps ≥ 1 spare parity symbol, except a t = 4 errors-only inner
//!   correction, which is gated by the reliabilities and kept as "weak": any column decode
//!   that contradicts it sends the row back to its data as read;
//! * column decodes never change Clean rows, change other inner-corrected rows only with
//!   ≥ `OVERRULE_SPARE` spare symbols, and an overruled row must be a codeword again;
//! * bytes written by a column decode with a single spare symbol keep their reliability
//!   (a false codeword written as certain keeps attracting later decodes of its column);
//! * rows that look like noise (many very unreliable bytes) are not accepted by the
//!   2-spare Chase trials or t = 4.
//! The read channel feeds the confirmed bytes back into the detector
//! (`ReadChannel::redetect_sector`).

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
    /// Per row, bit c set = byte c was confirmed by a column decode that kept at least one
    /// spare parity symbol (iterative decoding: the unconfirmed bytes of a bad row are its
    /// erasure candidates).
    pub ver: Vec<u128>,
    /// Rows accepted by a t = 4 errors-only inner correction (no spare parity symbol), with
    /// their data as read: a column decode that contradicts such a row reverts it to bad.
    pub weak: Vec<Option<[u8; 85]>>,
    /// Bytes that the outer code had to correct per column (diagnostic)
    pub outer_fixes: usize,
    pub outer_failed_cols: usize,
    /// Other not-clean copies of a row (several reads of a track): tried by the inner
    /// decoder when the kept copy fails.
    pub alt: Vec<Vec<([u8; 85], [f32; 85])>>,
}

/// Copies of a row kept besides the best one.
const MAX_ALT: usize = 3;

impl Sector {
    pub fn new(first_syb: u8, rows: usize) -> Self {
        Sector {
            first_syb,
            rows,
            data: vec![[0u8; 85]; rows],
            rel: vec![[0f32; 85]; rows],
            id: vec![[0u8; 2]; rows],
            status: vec![RowStatus::Missing; rows],
            ver: vec![0; rows],
            weak: vec![None; rows],
            outer_fixes: 0,
            outer_failed_cols: 0,
            alt: vec![Vec::new(); rows],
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
        let mut copy = [0u8; 85];
        copy.copy_from_slice(&b.bytes[5..90]);
        let mut rel = [0f32; 85];
        rel.copy_from_slice(&b.rel[5..90]);
        if self.status[i] == RowStatus::Failed && !new_clean {
            // both copies bad: keep the other one as an alternative
            let other = if replace { (self.data[i], self.rel[i]) } else { (copy, rel) };
            if self.alt[i].len() < MAX_ALT && !self.alt[i].iter().any(|a| a.0 == other.0) && other.0 != if replace { copy } else { self.data[i] } {
                self.alt[i].push(other);
            }
        } else if new_clean {
            self.alt[i].clear();
        }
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
        self.ver.iter_mut().for_each(|v| *v = 0);
        for i in 0..self.rows {
            self.weak[i] = None;
            if self.status[i] == RowStatus::Failed {
                let mut orig = self.data[i];
                let (mut st, mut weak) = inner_decode_w(inner, &mut self.data[i], &self.rel[i], opts);
                if !st.good() {
                    for (d, r) in self.alt[i].iter() {
                        let mut cw = *d;
                        let (s2, w2) = inner_decode_w(inner, &mut cw, r, opts);
                        if s2.good() {
                            (self.data[i], self.rel[i], st, weak, orig) = (cw, *r, s2, w2, *d);
                            break;
                        }
                    }
                }
                self.status[i] = st;
                if weak {
                    self.weak[i] = Some(orig);
                }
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
        let mut overruled: Vec<usize> = Vec::new();
        for c in 0..85 {
            for (i, row) in self.data.iter().enumerate() {
                col[i] = row[c];
            }
            if outer.is_valid(&col) {
                if opts.turbo {
                    for &i in &bad {
                        self.ver[i] |= 1u128 << c;
                    }
                }
                continue;
            }
            // candidate erasures: bytes of bad rows, least reliable first
            cand.clear();
            cand.extend_from_slice(&bad);
            cand.sort_by(|&a, &b| self.rel[a][c].total_cmp(&self.rel[b][c]));
            let orig = col.clone();
            let mut ok = false;
            let mut col_spare = 0isize;
            let mut full_ok = false;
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
                    Ok(info) if (full || f + 2 * info.errors < r) => {
                        // An error-free (Clean) row is far more trustworthy than a column
                        // decode that would change it: treat that as a mis-correction. The
                        // iterative decoder also protects inner-corrected rows (accepted with
                        // >= 2 spare symbols, ~1e-5 false acceptance): a column decode with
                        // one spare symbol is false with probability ~1/256, and once written,
                        // a false column codeword keeps attracting later decodes of its
                        // column (measured: overruling at 3 spare symbols lost more right
                        // rows than it caught wrong ones). Only a strong column decode
                        // overrules such a row; a weak (t = 4) row may always be overruled.
                        let spare = r as isize - f as isize - 2 * info.errors as isize;
                        let protected = |i: usize| match self.status[i] {
                            RowStatus::Clean => opts.wide_outer,
                            _ if !opts.turbo || !self.status[i].good() || self.weak[i].is_some() => false,
                            _ => spare < OVERRULE_SPARE,
                        };
                        if (0..n).any(|i| col[i] != orig[i] && protected(i)) {
                            col.copy_from_slice(&orig);
                            continue;
                        }
                        ok = true;
                        col_spare = spare;
                        full_ok = full;
                        break;
                    }
                    _ => col.copy_from_slice(&orig),
                }
            }
            if !ok {
                self.outer_failed_cols += 1;
                continue;
            }
            if opts.turbo {
                for &i in &bad {
                    self.ver[i] |= 1u128 << c;
                }
            }
            for i in 0..n {
                if col[i] != orig[i] {
                    self.data[i][c] = col[i];
                    // A decode with a single spare symbol is a false codeword with probability
                    // ~1/256 when the column is beyond repair; written as certain, such a
                    // codeword would attract later decodes of the column. Its bytes keep their
                    // (low) reliability: still erasure candidates, for columns and rows.
                    if !(opts.turbo && col_spare < 2 && !full_ok) {
                        self.rel[i][c] = 1e3;
                    }
                    self.outer_fixes += 1;
                    changed = true;
                    if let Some(w) = self.weak[i].take() {
                        // the column code contradicts a t = 4 inner correction: back to the
                        // data as read, the row is bad again
                        self.data[i] = w;
                        self.status[i] = RowStatus::Failed;
                    } else if self.status[i].good() {
                        // a row we believed good was wrong (inner mis-correction)
                        self.status[i] = RowStatus::OuterCorrected;
                        if opts.turbo {
                            overruled.push(i);
                        }
                    }
                }
            }
        }
        // a row the columns overruled is good only if it is a codeword again afterwards
        // (one changed byte alone leaves an invalid row; the next pass re-decodes it)
        let inner = RsCode::dv_inner();
        for &i in &overruled {
            if !inner.is_valid(&self.data[i]) {
                self.status[i] = RowStatus::Failed;
            }
        }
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
                let orig = self.data[i];
                let mut rel = self.rel[i];
                if opts.turbo {
                    // confirmed bytes are never erasure candidates
                    for (c, r) in rel.iter_mut().enumerate() {
                        if self.ver[i] >> c & 1 == 1 {
                            *r = 1e4;
                        }
                    }
                }
                let (mut st, mut weak) = inner_decode_w(inner, &mut self.data[i], &rel, opts);
                if opts.turbo && (!st.good() || weak) {
                    // the unconfirmed bytes as erasures (one spare symbol) beat a t = 4 guess
                    let mut cw = orig;
                    let s2 = inner_decode_unverified(inner, &mut cw, self.ver[i]);
                    if s2.good() {
                        self.data[i] = cw;
                        (st, weak) = (s2, false);
                    }
                }
                if st.good() {
                    self.status[i] = st;
                    self.weak[i] = weak.then_some(orig);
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
    /// Iterative product decoding: bytes confirmed by column decodes are marked, and a bad
    /// row is re-decoded with its unconfirmed bytes as erasures (`DVRF_NOTURBO=1` disables).
    pub turbo: bool,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        DecodeOptions {
            inner_max_errors: 4,
            inner_erasure_trials: true,
            iterations: 4,
            soft_outer: true,
            wide_outer: std::env::var_os("DVRF_NARROWOUTER").is_none(),
            turbo: std::env::var_os("DVRF_NOTURBO").is_none(),
        }
    }
}

impl DecodeOptions {
    /// The decoder as of 2026-11-25 (before iterative soft product decoding).
    pub fn baseline() -> Self {
        DecodeOptions { turbo: false, ..Self::default() }
    }
}

/// Decode one inner codeword (85 bytes) in place.
pub fn inner_decode(code: &RsCode, cw: &mut [u8; 85], rel: &[f32; 85], opts: &DecodeOptions) -> RowStatus {
    inner_decode_w(code, cw, rel, opts).0
}

/// [`inner_decode`]; the flag is true for a t = 4 errors-only correction (no spare parity
/// symbol: "weak", the product decoder lets the column code overrule it).
fn inner_decode_w(code: &RsCode, cw: &mut [u8; 85], rel: &[f32; 85], opts: &DecodeOptions) -> (RowStatus, bool) {
    let orig = *cw;
    let mut weak = None;
    // Errors-only decoding up to t = 4 leaves no parity symbol unused: a garbage row lands
    // within distance 4 of a wrong codeword with probability ~5e-4, and an undetected wrong
    // row poisons every column decode that relies on it (with r rows erased, the outer code
    // completes the sector consistently around it). The iterative decoder keeps >= 1 spare
    // symbol in every acceptance rule; 4-error rows are left to the erasure trials / columns.
    let tmax = if opts.turbo { opts.inner_max_errors.min(3) } else { opts.inner_max_errors };
    if let Ok(info) = code.decode(cw, &[]) {
        // a t = 4 correction is kept only if the soft information agrees: every corrected
        // byte must be among the K least reliable ones (a miscorrection of a garbage row
        // picks 4 essentially random positions: P ~ C(K,4)/C(85,4))
        let weak_ok = || info.positions().all(|p| rel.iter().filter(|&&r| r < rel[p]).count() < T4_RANK) && !looks_garbage(rel);
        if info.corrected() <= tmax {
            return (if info.corrected() == 0 { RowStatus::Clean } else { RowStatus::InnerCorrected(info.corrected() as u8) }, false);
        }
        if opts.turbo && info.corrected() <= opts.inner_max_errors && weak_ok() {
            // kept as the last resort, after the erasure trials (which find the same
            // codeword with spare parity when the errors are among the least reliable bytes)
            weak = Some(*cw);
        }
        *cw = orig;
    }
    let fallback = |cw: &mut [u8; 85]| match weak {
        Some(w) => {
            *cw = w;
            (RowStatus::InnerCorrected(4), true)
        }
        None => (RowStatus::Failed, false),
    };
    if !opts.inner_erasure_trials {
        return fallback(cw);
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
            if f + 2 * info.errors <= 6 && (f < 4 || !opts.turbo || !looks_garbage(rel)) {
                return (RowStatus::InnerCorrected(info.corrected() as u8), false);
            }
        }
        *cw = orig;
    }
    fallback(cw)
}

/// A row whose reliabilities say it is mostly noise (many very unreliable bytes): a decode
/// that succeeds there with only 2 spare parity symbols (P ~ 1.5e-5 per trial on random
/// data) is far more likely a mis-correction than a row that really had <= 6 errors.
/// (LP capture: rows with <= 6 errors have fewer than 40 bytes below 0.125 in > 99 %, rows
/// with >= 20 errors in 12 %.)
fn looks_garbage(rel: &[f32; 85]) -> bool {
    rel.iter().filter(|&&r| r < 0.125).count() >= 40
}

/// A t = 4 errors-only correction is accepted only if every corrected byte is among the
/// `T4_RANK` least reliable ones (random positions pass with P = C(40,4)/C(85,4) ~ 4.5 %).
const T4_RANK: usize = 40;

/// Spare parity symbols a column decode needs to change an inner-corrected (non-weak) row.
/// Only the video outer code (r = 11) gets there.
const OVERRULE_SPARE: isize = 7;

/// Inner decode of a row whose bytes outside `ver` (bit c = byte c confirmed by its column
/// code) are erased: the column codes located the possible errors. Keeps one parity symbol
/// unused (f + 2e <= 7) as a check.
pub fn inner_decode_unverified(code: &RsCode, cw: &mut [u8; 85], ver: u128) -> RowStatus {
    let mut er = [0usize; 8];
    let mut f = 0;
    for c in 0..85 {
        if ver >> c & 1 == 0 {
            if f == 7 {
                return RowStatus::Failed;
            }
            er[f] = c;
            f += 1;
        }
    }
    if f == 0 {
        return RowStatus::Failed;
    }
    let orig = *cw;
    match code.decode(cw, &er[..f]) {
        Ok(info) if f + 2 * info.errors <= 7 => RowStatus::InnerCorrected(info.corrected() as u8),
        _ => {
            *cw = orig;
            RowStatus::Failed
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn byte(&mut self) -> u8 {
            (self.next() >> 24) as u8
        }
        fn unit(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 24) as f32
        }
    }

    /// Random product codeword: `outer` columns over the 77 data bytes, inner parity per row.
    fn product(outer: &RsCode, rng: &mut Rng) -> Vec<[u8; 85]> {
        let (n, k) = (outer.n(), outer.n() - outer.parity());
        let mut rows = vec![[0u8; 85]; n];
        for c in 0..77 {
            let data: Vec<u8> = (0..k).map(|_| rng.byte()).collect();
            let mut par = vec![0u8; n - k];
            outer.encode(&data, &mut par);
            for (i, v) in data.iter().chain(par.iter()).enumerate() {
                rows[i][c] = *v;
            }
        }
        for row in rows.iter_mut() {
            let mut par = [0u8; 8];
            RsCode::dv_inner().encode(&row[..77], &mut par);
            row[77..].copy_from_slice(&par);
        }
        rows
    }

    /// Sector as read: `rows` with soft reliabilities `rel`, inner-clean rows marked Clean.
    fn sector(first: u8, rows: &[[u8; 85]], rel: &[[f32; 85]]) -> Sector {
        let mut s = Sector::new(first, rows.len());
        for i in 0..rows.len() {
            s.data[i] = rows[i];
            s.rel[i] = rel[i];
            s.status[i] = if RsCode::dv_inner().is_valid(&rows[i]) { RowStatus::Clean } else { RowStatus::Failed };
        }
        s
    }

    fn wrong_good(s: &Sector, truth: &[[u8; 85]]) -> usize {
        (0..s.rows).filter(|&i| s.status[i].good() && s.data[i] != truth[i]).count()
    }

    /// Seven audio rows with 6 byte errors each, all in the same 6 columns and on bytes the
    /// detector called reliable: the columns there have 7 errors (> 5 parity), the rows 6
    /// (> t = 4, and not where the Chase erasures go). The column code confirms every other
    /// byte, so each row decodes with its 6 unconfirmed bytes as erasures, which the
    /// one-shot decoder cannot do.
    #[test]
    fn column_confirmed_bytes_locate_row_errors() {
        let outer = RsCode::dv_audio_outer();
        let mut rng = Rng(0x1234_5678_9abc_def1);
        let truth = product(outer, &mut rng);
        let mut rows = truth.clone();
        let mut rel = vec![[1e3f32; 85]; 14];
        let cols = [3usize, 17, 29, 44, 58, 80];
        for i in 0..7 {
            for c in 0..85 {
                rel[i][c] = 0.05 + 0.3 * rng.unit();
            }
            for &c in &cols {
                rows[i][c] ^= 1 + rng.byte() % 255;
                rel[i][c] = 0.9;
            }
        }
        let mut base = sector(2, &rows, &rel);
        base.decode(outer, &DecodeOptions::baseline());
        assert_eq!(base.good_rows(), 7, "baseline recovers only the clean rows");
        let mut s = sector(2, &rows, &rel);
        s.decode(outer, &DecodeOptions { turbo: true, ..DecodeOptions::default() });
        assert_eq!(s.good_rows(), 14);
        assert_eq!(wrong_good(&s, &truth), 0);
    }

    /// Unrecoverable audio sectors (six rows of noise with low reliabilities, more than the
    /// 5 outer parity symbols): the decoder must not declare any wrong row good. A t = 4
    /// errors-only acceptance alone would hit one noise row in ~2000.
    #[test]
    fn noise_rows_are_not_miscorrected() {
        let outer = RsCode::dv_audio_outer();
        let mut rng = Rng(0x0dd_ba11_cafe_f00d);
        let opts = DecodeOptions { turbo: true, ..DecodeOptions::default() };
        let mut wrong = 0;
        for _ in 0..1500 {
            let truth = product(outer, &mut rng);
            let mut rows = truth.clone();
            let mut rel = vec![[1e3f32; 85]; 14];
            for i in 0..6 {
                for c in 0..85 {
                    rows[i][c] = rng.byte();
                    rel[i][c] = 0.3 * rng.unit();
                }
            }
            let mut s = sector(2, &rows, &rel);
            s.decode(outer, &opts);
            wrong += wrong_good(&s, &truth);
        }
        assert_eq!(wrong, 0);
    }

    /// A row 5 errors away from its codeword and 4 from another one (minimum weight inner
    /// codeword): errors-only t = 4 decoding picks the wrong one. The video columns, with
    /// all other rows clean, contradict it: the weak row goes back to the data as read and
    /// the columns repair it.
    #[test]
    fn weak_t4_row_is_overruled_by_columns() {
        let outer = RsCode::dv_video_outer();
        let mut rng = Rng(0xfeed_beef_1234_4321);
        let truth = product(outer, &mut rng);
        // weight-9 inner codeword: message 0..0 1 -> nonzero at 76 and parity 77..84
        let mut c9 = [0u8; 85];
        c9[76] = 1;
        let mut par = [0u8; 8];
        RsCode::dv_inner().encode(&c9[..77], &mut par);
        c9[77..].copy_from_slice(&par);
        assert_eq!(c9.iter().filter(|&&v| v != 0).count(), 9);
        let x = 40;
        let mut rows = truth.clone();
        for p in 76..81 {
            rows[x][p] ^= c9[p];
        }
        let mut rel = vec![[1e3f32; 85]; 149];
        rel[x] = [0.5; 85];
        for p in [5usize, 11, 23, 37, 49, 61] {
            rel[x][p] = 0.01; // where the Chase erasures go: right bytes
        }
        for p in 81..85 {
            rel[x][p] = 0.2; // the wrong codeword's corrections: plausible positions
        }
        for p in 76..81 {
            rel[x][p] = 1.0; // the real errors look reliable
        }
        let opts = DecodeOptions { turbo: true, ..DecodeOptions::default() };
        let mut cw = rows[x];
        let (st, weak) = inner_decode_w(RsCode::dv_inner(), &mut cw, &rel[x], &opts);
        assert!(weak && st.good() && cw != truth[x], "set-up: expected a weak t = 4 mis-correction");
        let mut s = sector(19, &rows, &rel);
        s.decode(outer, &opts);
        assert!(s.status[x].good());
        assert_eq!(wrong_good(&s, &truth), 0);
    }
}
