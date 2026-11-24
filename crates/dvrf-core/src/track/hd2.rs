//! HDV HD2 track: the 139 main-sector rows after inner RS(109,99) decoding.
//!
//! This is the hand-off point to the payload layer (outer ECC across 16 tracks, PES/TS):
//! [`Hd2Track::rows`] holds every sync block as 111 bytes (`[0..2]` unused sync bytes, set
//! to zero; `[2]` ID0, `[3]` ID1, `[4]` ID2, `[5..101]` 96 data bytes, `[101..111]` inner
//! parity), de-randomized, with inner-code corrections applied for rows whose status is
//! `Clean` / `InnerCorrected`.

use crate::format::SectorKind;
use crate::format::hd2;
use crate::phy::reader::{IdStatus, RawSyncBlock};
use crate::track::{DecodeOptions, DecodedTrack, RowStatus};

/// Number of main-sector rows per track.
pub const ROWS: usize = crate::format::HD2_MAIN_BLOCKS;

#[derive(Clone)]
pub struct Hd2Track {
    /// 139 rows × 111 bytes (see module docs).
    pub rows: Vec<[u8; 111]>,
    /// Per-byte reliability from the detector (larger = better; 1e3 = corrected/known).
    pub rel: Vec<[f32; 111]>,
    pub status: Vec<RowStatus>,
    /// Track pair number (ID0 bits 4..0), majority vote over good rows.
    pub trp: Option<u8>,
    /// Frame type (ID0 bits 7..5; 0 = consumer), majority vote.
    pub ftyp: Option<u8>,
    /// Overwrite-protection value (ID2), majority vote.
    pub owp: Option<u8>,
    /// Absolute track number from the subcode sector (ABST).
    pub abst: Option<u32>,
    pub blank_flag: Option<bool>,
    /// Subcode sync blocks (ID0, ID1, 5 data bytes) as decoded by the SD subcode path.
    pub subcode: [Option<[u8; 7]>; 12],
    /// Good rows whose ID1 differs from their row index (diagnostic: mis-positioned blocks).
    pub id_mismatch: usize,
    /// Rows whose corrected ID1 agrees with the row index but were not clean (diagnostic).
    pub bad_id_rows: usize,
}

impl Hd2Track {
    pub fn new() -> Self {
        Hd2Track {
            rows: vec![[0u8; 111]; ROWS],
            rel: vec![[0f32; 111]; ROWS],
            status: vec![RowStatus::Missing; ROWS],
            trp: None,
            ftyp: None,
            owp: None,
            abst: None,
            blank_flag: None,
            subcode: [None; 12],
            id_mismatch: 0,
            bad_id_rows: 0,
        }
    }

    pub fn good_rows(&self) -> usize {
        self.status.iter().filter(|s| s.good()).count()
    }

    /// Build from the raw blocks of one head pass plus the already assembled subcode info.
    pub fn from_blocks(blocks: &[RawSyncBlock], sub: &DecodedTrack, opts: &DecodeOptions) -> Self {
        let mut t = Hd2Track::new();
        t.abst = sub.abs_track;
        t.blank_flag = sub.blank_flag;
        t.subcode = sub.subcode;
        // rank of the copy held per row: (clean, corrected-ID, mean reliability)
        let mut rank = vec![(0u8, 0f32); ROWS];
        for b in blocks.iter().filter(|b| b.kind == SectorKind::Main && b.nbytes == 111) {
            let i = b.syb as usize;
            if i >= ROWS {
                continue;
            }
            let q = match (b.inner_clean, b.id_status) {
                (true, _) => 3u8,
                (_, IdStatus::Corrected) => 2,
                (_, IdStatus::Ok) => 2,
                _ => 1,
            };
            let mr = b.rel[2..111].iter().map(|v| v.min(50.0)).sum::<f32>() / 109.0;
            let better = t.status[i] == RowStatus::Missing || (q, mr) > (rank[i].0, rank[i].1);
            if better {
                t.rows[i] = b.bytes;
                t.rows[i][0] = 0;
                t.rows[i][1] = 0;
                t.rel[i] = b.rel;
                t.status[i] = if b.inner_clean { RowStatus::Clean } else { RowStatus::Failed };
                rank[i] = (q, mr);
            }
        }
        for i in 0..ROWS {
            if t.status[i] == RowStatus::Failed {
                let mut cw = [0u8; 109];
                cw.copy_from_slice(&t.rows[i][2..111]);
                let mut rel = [0f32; 109];
                rel.copy_from_slice(&t.rel[i][2..111]);
                let st = inner_decode(&mut cw, &rel, opts);
                if st.good() {
                    t.rows[i][2..111].copy_from_slice(&cw);
                }
                t.status[i] = st;
            }
        }
        // ID votes over good rows
        let (mut h0, mut hf, mut h2) = ([0u16; 32], [0u16; 8], [0u16; 256]);
        for i in 0..ROWS {
            if t.status[i].good() {
                let r = &t.rows[i];
                if r[3] as usize != i {
                    t.id_mismatch += 1;
                    continue;
                }
                let (f, p) = hd2::split_id0(r[2]);
                h0[p as usize] += 1;
                hf[f as usize] += 1;
                h2[r[4] as usize] += 1;
            }
        }
        fn vote(h: &[u16]) -> Option<u8> {
            let (i, c) = h.iter().enumerate().max_by_key(|(_, c)| **c)?;
            (*c > 0).then_some(i as u8)
        }
        t.trp = vote(&h0);
        t.ftyp = vote(&hf);
        t.owp = vote(&h2);
        t
    }
}

impl Default for Hd2Track {
    fn default() -> Self {
        Self::new()
    }
}

/// Decode one inner codeword RS(109,99) in place: errors-only up to 5 symbols (limited by
/// `opts.inner_max_errors + 1`), then reliability-guided erasure decoding (Chase style).
pub fn inner_decode(cw: &mut [u8; 109], rel: &[f32; 109], opts: &DecodeOptions) -> RowStatus {
    let code = hd2::inner();
    let orig = *cw;
    let tmax = (opts.inner_max_errors + 1).min(5);
    if let Ok(info) = code.decode(cw, &[]) {
        if info.corrected() <= tmax {
            return if info.corrected() == 0 { RowStatus::Clean } else { RowStatus::InnerCorrected(info.corrected() as u8) };
        }
        *cw = orig;
    }
    if !opts.inner_erasure_trials {
        return RowStatus::Failed;
    }
    // erase the f least reliable bytes; keep >= 2 parity symbols unused (f + 2e <= 8)
    let mut idx: [usize; 109] = std::array::from_fn(|i| i);
    idx.sort_by(|&a, &b| rel[a].total_cmp(&rel[b]));
    for f in [2usize, 4, 6, 8, 1, 3, 5, 7] {
        let mut er = [0usize; 8];
        er[..f].copy_from_slice(&idx[..f]);
        if let Ok(info) = code.decode(cw, &er[..f]) {
            if f + 2 * info.errors <= 8 {
                return RowStatus::InnerCorrected(info.corrected() as u8);
            }
        }
        *cw = orig;
    }
    RowStatus::Failed
}
