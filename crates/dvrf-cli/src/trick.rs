//! Scan-agnostic decoding (any tape speed or direction: normal play, slow, reverse, search).
//!
//! `--scan-agnostic`: every scan's blocks (the per-track read's and the per-block reader's,
//! [`dvrf_core::phy::reader::ReadChannel::scan_blocks`]) go through a streaming [`Placer`]
//! that puts them on absolute tracks; [`crate::sa`] collects them per track and frame and
//! writes the output. `--trickplay FILE` writes the per-block reader's blocks;
//! `--merge-trick FILE` places them ([`place`]) and merges them into a normal decode.
//!
//! Placement (a scan may cross several tracks of its head's azimuth):
//! * coarse ABST of every scan: robust line (Theil-Sen) through the ABSTs of the 16 nearest
//!   scans that have one (own subcode IDs, else the per-track read's);
//! * frame: payload IDs carry a frame sequence number (mod 12); its offset is voted, and the
//!   coarse ABST is moved onto the frames the scan's sequence numbers name;
//! * track within the frame: the ID's track pair number plus the head's azimuth (ABST
//!   parity), voted from the subcode groups read within ±3 head passes on the global
//!   timeline (a pass ends in the subcode area), else from the scan-index parity;
//! * blocks whose ID failed go to the track of the valid-ID blocks around them in the scan
//!   if the block spacing confirms the reader's sync block number (or to the scan's track
//!   when the whole scan read one track);
//! * all copies of a row are kept in a [`TrackStore`]: disagreeing error-free copies are
//!   settled by majority, copies that are not error-free are soft-combined.
//!
//! Streaming: a scan is prepared (coarse ABST, subcode azimuth events) once [`LAG_PREP`]
//! later scans have arrived and placed after [`LAG_PLACE`]; the votes (ABST offset, sequence
//! number offset) accumulate over everything seen so far. Memory is bounded by the lag and
//! the ABST history ([`HIST`] scans), whatever the length of the capture.

use std::collections::{BTreeMap, VecDeque};
use std::io::{Read, Write};

use dvrf_core::ecc::RsCode;
use dvrf_core::format::SectorKind;
use dvrf_core::phy::reader::{IdStatus, RawSyncBlock};

const MAGIC: u32 = 0x54524B31; // "TRK1"
/// Scan header of a `--trickplay` record (magic, index, t, pass ABST).
const SCAN_HDR: usize = 4 + 8 + 8 + 4;
/// One block record (without reliabilities).
pub const BLOCK_REC: usize = 1 + 1 + 3 + 1 + 1 + 1 + 8 + 4 + 90;
const REC: usize = SCAN_HDR + BLOCK_REC;

pub struct Rec {
    pub index: u64,
    pub t: f64,
    pub pass_abs: i32,
    pub b: RawSyncBlock,
}

fn kind_code(k: SectorKind) -> u8 {
    match k {
        SectorKind::Audio => 0,
        SectorKind::Video => 1,
        SectorKind::Subcode => 2,
        SectorKind::Iti => 3,
        SectorKind::Main => 4,
    }
}

/// Append one block record: [`BLOCK_REC`] bytes, plus 111 bfloat16 reliabilities (bit 7 of
/// the kind byte) for blocks that are not inner-clean, which the track decoder retries.
pub fn write_block(h: &mut Vec<u8>, b: &RawSyncBlock) {
    let with_rel = !b.inner_clean;
    h.extend_from_slice(&[kind_code(b.kind) | if with_rel { 0x80 } else { 0 }, b.syb]);
    h.extend_from_slice(&b.id);
    h.extend_from_slice(&[b.id_status as u8, b.nbytes, b.inner_clean as u8]);
    h.extend_from_slice(&b.pos.to_le_bytes());
    h.extend_from_slice(&b.sync_score.to_le_bytes());
    h.extend_from_slice(&b.bytes[..90]);
    if with_rel {
        for r in b.rel.iter() {
            h.extend_from_slice(&((r.to_bits() + 0x8000) >> 16).min(0x7f80).to_le_bytes()[..2]);
        }
    }
}

/// Size of the block record starting at `v[0]` (kind byte).
pub fn block_len(v: &[u8]) -> usize {
    BLOCK_REC + if v[0] & 0x80 != 0 { 222 } else { 0 }
}

/// Parse one block record written by [`write_block`].
pub fn read_block(r: &[u8]) -> RawSyncBlock {
    let mut rel = [1.0f32; 111];
    if r[0] & 0x80 != 0 {
        for (i, d) in rel.iter_mut().enumerate() {
            let q = u16::from_le_bytes([r[BLOCK_REC + 2 * i], r[BLOCK_REC + 2 * i + 1]]);
            *d = f32::from_bits((q as u32) << 16);
        }
    }
    let kind = match r[0] & 0x7f {
        0 => SectorKind::Audio,
        1 => SectorKind::Video,
        2 => SectorKind::Subcode,
        3 => SectorKind::Iti,
        _ => SectorKind::Main,
    };
    let mut bytes = [0u8; 111];
    bytes[..90].copy_from_slice(&r[20..110]);
    RawSyncBlock {
        kind,
        syb: r[1],
        id: [r[2], r[3], r[4]],
        id_status: match r[5] {
            0 => IdStatus::Ok,
            1 => IdStatus::Corrected,
            _ => IdStatus::Inferred,
        },
        nbytes: r[6],
        bytes,
        rel,
        inner_clean: r[7] != 0,
        pos: f64::from_le_bytes(r[8..16].try_into().unwrap()),
        sync_score: f32::from_le_bytes(r[16..20].try_into().unwrap()),
        wave: None,
    }
}

pub fn write_scan(w: &mut impl Write, index: u64, t: f64, pass_abs: Option<u32>, blocks: &[RawSyncBlock]) {
    let mut h = Vec::with_capacity(REC);
    for b in blocks {
        h.clear();
        h.extend_from_slice(&MAGIC.to_le_bytes());
        h.extend_from_slice(&index.to_le_bytes());
        h.extend_from_slice(&t.to_le_bytes());
        h.extend_from_slice(&pass_abs.map(|v| v as i32).unwrap_or(-1).to_le_bytes());
        write_block(&mut h, b);
        w.write_all(&h).unwrap();
    }
}

pub fn read_file(p: &std::path::Path) -> Vec<Rec> {
    let mut v = Vec::new();
    std::fs::File::open(p).expect("open trick file").read_to_end(&mut v).expect("read trick file");
    read_bytes(&v)
}

/// Records written by [`write_scan`] (file contents or an in-memory buffer).
pub fn read_bytes(v: &[u8]) -> Vec<Rec> {
    let mut out = Vec::with_capacity(v.len() / REC);
    let mut o = 0;
    while o + REC <= v.len() {
        let r = &v[o..];
        assert_eq!(u32::from_le_bytes(r[0..4].try_into().unwrap()), MAGIC, "bad trick file");
        let b = read_block(&r[SCAN_HDR..]);
        out.push(Rec {
            index: u64::from_le_bytes(r[4..12].try_into().unwrap()),
            t: f64::from_le_bytes(r[12..20].try_into().unwrap()),
            pass_abs: i32::from_le_bytes(r[20..24].try_into().unwrap()),
            b,
        });
        o += SCAN_HDR + block_len(&r[SCAN_HDR..]);
    }
    out
}

/// Streaming reader of a `--trickplay` file, one scan at a time (files of any size).
pub struct ScanReader<R: Read> {
    r: R,
    next: Option<Rec>,
}

impl<R: Read> ScanReader<R> {
    pub fn new(r: R) -> Self {
        ScanReader { r, next: None }
    }

    fn rec(&mut self) -> Option<Rec> {
        let mut h = [0u8; SCAN_HDR + BLOCK_REC + 222];
        self.r.read_exact(&mut h[..SCAN_HDR + BLOCK_REC]).ok()?;
        assert_eq!(u32::from_le_bytes(h[0..4].try_into().unwrap()), MAGIC, "bad trick file");
        let n = block_len(&h[SCAN_HDR..]);
        if n > BLOCK_REC {
            self.r.read_exact(&mut h[SCAN_HDR + BLOCK_REC..SCAN_HDR + n]).ok()?;
        }
        Some(Rec {
            index: u64::from_le_bytes(h[4..12].try_into().unwrap()),
            t: f64::from_le_bytes(h[12..20].try_into().unwrap()),
            pass_abs: i32::from_le_bytes(h[20..24].try_into().unwrap()),
            b: read_block(&h[SCAN_HDR..]),
        })
    }

    /// Next scan: (index, start time, pass ABST, blocks).
    pub fn next_scan(&mut self) -> Option<(u64, f64, Option<u32>, Vec<RawSyncBlock>)> {
        let first = self.next.take().or_else(|| self.rec())?;
        let (index, t, mut pa) = (first.index, first.t, first.pass_abs);
        let mut v = vec![first.b];
        loop {
            match self.rec() {
                Some(r) if r.index == index => {
                    if r.pass_abs >= 0 {
                        pa = r.pass_abs;
                    }
                    v.push(r.b);
                }
                other => {
                    self.next = other;
                    break;
                }
            }
        }
        Some((index, t, (pa >= 0).then_some(pa as u32), v))
    }
}

// ---------------------------------------------------------------------------------------
// Per-track row store
// ---------------------------------------------------------------------------------------

/// Distinct error-free contents kept per row (normally 1; more only after misplacements or
/// miscorrections, which the majority vote settles).
const MAX_CLEAN_VARIANTS: usize = 6;
/// Not-clean copies kept per row while it has no clean copy (the most reliable ones).
const MAX_UNCLEAN: usize = 4;

/// Copies of one row of a track.
#[derive(Clone, Default)]
struct Row {
    /// error-free copies (distinct contents) with the number of reads of each
    clean: Vec<(RawSyncBlock, u32)>,
    /// copies that are not error-free, with the read (scan) they come from (only while the
    /// row has no clean copy)
    unclean: Vec<(RawSyncBlock, u32)>,
}

/// Row slot: subcode sync blocks 0..11, then payload by sync block number.
fn row_slot(b: &RawSyncBlock) -> usize {
    if b.kind == SectorKind::Subcode { (b.syb as usize).min(11) } else { 12 + b.syb as usize }
}

fn same(a: &RawSyncBlock, b: &RawSyncBlock) -> bool {
    if a.kind == SectorKind::Subcode {
        a.id == b.id && a.nbytes == b.nbytes && a.bytes[..a.nbytes as usize] == b.bytes[..b.nbytes as usize]
    } else {
        a.bytes[5..90] == b.bytes[5..90]
    }
}

fn rel_sum(b: &RawSyncBlock) -> f32 {
    b.rel[5..90].iter().sum()
}

/// Every placed copy of the rows of one absolute track, from any number of reads (scans,
/// head passes, runs over the same section). Memory per row is bounded: identical
/// error-free copies are counted, not stored again.
#[derive(Clone, Default)]
pub struct TrackStore {
    rows: Vec<Row>,
    /// blocks inserted (all copies)
    pub blocks: u32,
}

/// Effect of [`TrackStore::to_blocks`].
#[derive(Clone, Default, Debug)]
pub struct StoreStats {
    /// rows with disagreeing error-free copies: majority kept / tie (all dropped)
    pub row_votes: [usize; 2],
    /// rows without a clean copy that got a soft combination of ≥ 2 copies
    pub combined: usize,
}

impl TrackStore {
    /// Add a copy: an error-free one read `n` times (n > 1 when merging stores), or a
    /// not-clean one from read (scan) `read`.
    pub fn insert(&mut self, b: RawSyncBlock, n: u32, read: u32) {
        let k = row_slot(&b);
        if self.rows.len() <= k {
            self.rows.resize_with(k + 1, Row::default);
        }
        self.blocks += n;
        let r = &mut self.rows[k];
        if b.inner_clean {
            r.unclean.clear();
            match r.clean.iter().position(|c| same(&c.0, &b)) {
                Some(k) => r.clean[k].1 += n,
                None if r.clean.len() < MAX_CLEAN_VARIANTS => r.clean.push((b, n)),
                None => {}
            }
        } else if r.clean.is_empty() {
            r.unclean.push((b, read));
            if r.unclean.len() > MAX_UNCLEAN {
                let w = (0..r.unclean.len()).min_by(|&x, &y| rel_sum(&r.unclean[x].0).total_cmp(&rel_sum(&r.unclean[y].0))).unwrap();
                r.unclean.swap_remove(w);
            }
        }
    }

    pub fn is_empty(&self) -> bool {
        self.blocks == 0
    }

    /// Stored copies with their read count (error-free copies) or read id (others): run files.
    pub fn entries(&self) -> impl Iterator<Item = (&RawSyncBlock, u32)> {
        self.rows.iter().flat_map(|r| r.clean.iter().map(|(b, n)| (b, *n)).chain(r.unclean.iter().map(|(b, s)| (b, *s))))
    }

    /// Blocks for the track decoder: per row the error-free copy most reads agree on (none
    /// on a tie between different contents: a block placed on the wrong track of a pair, or
    /// a rare miscorrection), else every not-clean copy, led by their soft combination.
    pub fn to_blocks(&self, st: &mut StoreStats) -> Vec<RawSyncBlock> {
        let mut out = Vec::with_capacity(self.rows.len());
        for (k, r) in self.rows.iter().enumerate() {
            if !r.clean.is_empty() {
                let mut best = 0;
                for i in 1..r.clean.len() {
                    if r.clean[i].1 > r.clean[best].1 {
                        best = i;
                    }
                }
                if r.clean.len() > 1 && k >= 12 {
                    let tie = r.clean.iter().enumerate().any(|(i, c)| i != best && c.1 == r.clean[best].1);
                    st.row_votes[tie as usize] += 1;
                    if tie {
                        continue;
                    }
                }
                out.push(r.clean[best].0.clone());
            } else if !r.unclean.is_empty() {
                if let Some(c) = combine(&r.unclean) {
                    st.combined += 1;
                    out.push(c);
                }
                out.extend(r.unclean.iter().map(|u| u.0.clone()));
            }
        }
        out
    }
}

/// Soft combination of not-clean reads of one row from different scans: per byte the value
/// with the largest summed reliability, its reliability = that sum minus the others'
/// (independent reads: reliabilities add like log-likelihood ratios). Only the best copy of
/// each scan takes part: two detectors reading the same scan make the same errors, and
/// agreeing wrong bytes would get a false high reliability. The track decoder tries the
/// combination first.
///
/// (A stronger second stage would re-run the detector (Viterbi) over all reads of the block
/// jointly; that needs the equalized samples of each read (`ReadConfig::keep_wave`), which
/// the run file has room for but does not store yet.)
fn combine(all: &[(RawSyncBlock, u32)]) -> Option<RawSyncBlock> {
    if all.len() < 2 || all[0].0.kind == SectorKind::Subcode {
        return None;
    }
    let mut v: Vec<&RawSyncBlock> = Vec::with_capacity(all.len());
    let mut seen: Vec<u32> = Vec::with_capacity(all.len());
    for (_, s) in all {
        if !seen.contains(s) {
            seen.push(*s);
            v.push(&all.iter().filter(|x| x.1 == *s).max_by(|x, y| rel_sum(&x.0).total_cmp(&rel_sum(&y.0)))?.0);
        }
    }
    if v.len() < 2 {
        return None;
    }
    let lead = v.iter().max_by(|a, b| rel_sum(a).total_cmp(&rel_sum(b)))?;
    let mut out = (*lead).clone();
    for i in 5..90 {
        let mut c: [(u8, f32); MAX_UNCLEAN + 1] = [(0, 0.0); MAX_UNCLEAN + 1];
        let mut n = 0;
        let mut total = 0.0;
        for b in &v {
            let r = b.rel[i].max(0.0);
            total += r;
            match c[..n].iter().position(|x| x.0 == b.bytes[i]) {
                Some(k) => c[k].1 += r,
                None if n < c.len() => {
                    c[n] = (b.bytes[i], r);
                    n += 1;
                }
                None => {}
            }
        }
        let (val, s) = c[..n].iter().copied().max_by(|a, b| a.1.total_cmp(&b.1))?;
        out.bytes[i] = val;
        out.rel[i] = (2.0 * s - total).max(0.0);
    }
    out.wave = None;
    Some(out)
}

// ---------------------------------------------------------------------------------------
// Streaming placement
// ---------------------------------------------------------------------------------------

#[derive(Default, Debug)]
pub struct PlaceStats {
    pub scans: usize,
    pub scans_abst: usize,
    pub fit_resid: [usize; 4], // |resid| 0, 1..2, 3..6, >6 (leave-one-out, scans with ABST)
    pub blocks: usize,
    pub corrected: usize,
    pub unclean: usize,
    pub placed: [usize; 3], // audio, video, (unplaceable)
    /// subcode blocks placed by their own ID's ABST group / by the scan's ABST
    pub subcode: [usize; 2],
    /// payload blocks dropped because the sync block number contradicts the ID
    pub id_mismatch: usize,
    /// blocks without a valid ID placed by their valid-ID neighbours / not placeable
    pub anchored: [usize; 2],
    /// frame sequence number offset (seq = frame + c mod 12), if the IDs carry one
    pub seq_c: Option<u32>,
    /// scans whose coarse ABST the sequence numbers moved by half a frame or more
    pub seq_moved: usize,
    /// payload blocks whose azimuth came from their head pass's subcode: agreeing /
    /// disagreeing with the scan-index vote
    pub az_sub: [usize; 2],
    pub offset: u32,
}

/// Scans after a scan that must have arrived before its coarse ABST is fitted.
pub const LAG_PREP: u64 = 32;
/// Scans after a scan before it is placed (its subcode azimuth events need the next few
/// scans prepared).
pub const LAG_PLACE: u64 = 40;
/// ABST history kept for the fit (scans).
pub const HIST: u64 = 400;
/// One track (head pass), both systems.
const PERIOD: f64 = 1.0 / 300.0;

struct Scan {
    index: u64,
    t: f64,
    abst: Option<u32>,
    blocks: Vec<RawSyncBlock>,
    /// coarse ABST (moved by the sequence numbers) and index-parity azimuth
    co: Option<(f64, u32)>,
    prepared: bool,
}

/// Blocks of one scan with their absolute tracks.
pub struct Placed {
    pub index: u64,
    /// coarse ABST of the scan (read position), if it could be fitted
    pub pos: Option<f64>,
    pub blocks: Vec<(u32, RawSyncBlock)>,
}

/// Streaming placement; see the module documentation.
pub struct Placer {
    tpf: u32,
    fs: f64,
    buf: VecDeque<Scan>,
    /// (scan index, ABST) of scans that have one
    known: VecDeque<(u64, u32)>,
    off_votes: Vec<u32>,
    off: u32,
    cv: [u32; 12],
    /// subcode group events (time, ABST), sorted by time
    sub_ev: VecDeque<(f64, u32)>,
    last: u64,
    pub st: PlaceStats,
}

fn group_value(p: [u8; 3]) -> u32 {
    ((p[0] as u32) >> 1) | ((p[1] as u32) << 7) | ((p[2] as u32) << 15)
}

/// Subcode ID part of subcode sync block `k` of the scan (error-free ID only).
fn sub_parts(blocks: &[RawSyncBlock]) -> [Option<(u8, f64)>; 12] {
    let mut p = [None; 12];
    for b in blocks.iter().filter(|b| b.kind == SectorKind::Subcode && b.id_status == IdStatus::Ok) {
        if (b.syb as usize) < 12 && p[b.syb as usize].is_none() {
            p[b.syb as usize] = Some((((b.id[0] & 0x0f) << 4) | (b.id[1] >> 4), b.pos));
        }
    }
    p
}

impl Placer {
    /// `tpf`: tracks per frame (625-50: 12, 525-60: 10); `fs`: sample rate (scan times).
    pub fn new(tpf: u32, fs: f64) -> Self {
        Placer {
            tpf,
            fs,
            buf: VecDeque::new(),
            known: VecDeque::new(),
            off_votes: vec![0; tpf as usize],
            off: 0,
            cv: [0; 12],
            sub_ev: VecDeque::new(),
            last: 0,
            st: PlaceStats::default(),
        }
    }

    /// Current ABST offset (track pair 0 at `(a - off) mod tpf == 0`).
    pub fn offset(&self) -> u32 {
        self.off
    }

    fn seq_c(&self) -> Option<u32> {
        let total: u32 = self.cv.iter().sum();
        let (c, n) = self.cv.iter().enumerate().max_by_key(|(_, n)| **n).map(|(c, n)| (c as u32, *n)).unwrap();
        (total >= 50 && n * 10 >= total * 7).then_some(c)
    }

    fn seq_ok(&self, b: &RawSyncBlock) -> bool {
        b.nbytes == 90 && b.id_status == IdStatus::Ok && matches!(b.kind, SectorKind::Audio | SectorKind::Video) && b.id[1] == b.syb && matches!(b.syb, 2..=10 | 19..=156) && (b.id[0] >> 4) < 12 && ((b.id[0] & 15) as u32) < self.tpf / 2
    }

    /// Add the blocks of scan `index` (scans in increasing index order; `t` = its start time
    /// in seconds, `pass_abs` = the per-track read's ABST). Scans that have enough later
    /// scans around them are placed into `out`.
    pub fn push_scan(&mut self, index: u64, t: f64, pass_abs: Option<u32>, blocks: Vec<RawSyncBlock>, out: &mut Vec<Placed>) {
        let tpf = self.tpf;
        let parts = sub_parts(&blocks);
        let mut p12 = [None; 12];
        for (d, s) in p12.iter_mut().zip(parts.iter()) {
            *d = s.map(|x| x.0);
        }
        let abst = dvrf_core::track::abst_from_parts(&p12).map(|(a, _)| a).or(pass_abs);
        self.st.scans += 1;
        if let Some(a) = abst {
            self.st.scans_abst += 1;
            self.known.push_back((index, a));
            // ABST offset vote: (abst - 2 * trp) mod tpf from video blocks near the scan end
            for b in blocks.iter().filter(|b| b.kind == SectorKind::Video && b.syb >= 120 && b.id_status == IdStatus::Ok) {
                let tp = (b.id[0] & 15) as u32;
                if tp < tpf / 2 {
                    self.off_votes[((a + tpf * 1000 - 2 * tp) % tpf) as usize] += 1;
                }
            }
            let v = &self.off_votes;
            self.off = (0..tpf).step_by(2).max_by_key(|&o| (v[o as usize] + v[((o + 1) % tpf) as usize], std::cmp::Reverse(o))).unwrap_or(0);
            // Payload IDs carry a sequence number that counts frames modulo 12 (seq = frame
            // + c); with c known, a block's (track pair, azimuth, seq) fixes its track modulo
            // 12 frames, so the coarse ABST only has to be within ±6 frames.
            let off = self.off;
            let rel = (a + tpf * 1000 - off) % tpf;
            let f = ((a + tpf * 1000 - off) / tpf) as i64;
            let tpf2 = tpf / 2;
            let seq_ok = |b: &RawSyncBlock| b.nbytes == 90 && b.id_status == IdStatus::Ok && matches!(b.kind, SectorKind::Audio | SectorKind::Video) && b.id[1] == b.syb && matches!(b.syb, 2..=10 | 19..=156) && (b.id[0] >> 4) < 12 && ((b.id[0] & 15) as u32) < tpf2;
            for b in blocks.iter().filter(|b| seq_ok(b)) {
                // nearest track of the block's pair (either azimuth: same frame)
                let tp = (b.id[0] & 15) as i64;
                let d = 2 * tp - rel as i64;
                let fb = f + if d > (tpf / 2) as i64 { -1 } else if -d > (tpf / 2) as i64 { 1 } else { 0 };
                self.cv[((b.id[0] >> 4) as i64 - fb).rem_euclid(12) as usize] += 1;
            }
        }
        self.last = index;
        self.buf.push_back(Scan { index, t, abst, blocks, co: None, prepared: false });
        self.advance(false, out);
    }

    /// Place all remaining scans (end of input).
    pub fn finish(&mut self, out: &mut Vec<Placed>) {
        self.advance(true, out);
        self.st.offset = self.off;
        self.st.seq_c = self.seq_c();
    }

    fn advance(&mut self, all: bool, out: &mut Vec<Placed>) {
        for k in 0..self.buf.len() {
            if self.buf[k].prepared {
                continue;
            }
            if !all && self.last - self.buf[k].index < LAG_PREP {
                break;
            }
            self.prepare(k);
        }
        while let Some(s) = self.buf.front() {
            if !s.prepared || (!all && self.last - s.index < LAG_PLACE) {
                break;
            }
            let s = self.buf.pop_front().unwrap();
            out.push(self.place_scan(s));
        }
        // history no scan still to be prepared can reach
        let keep_from = self.buf.front().map_or(self.last, |s| s.index).saturating_sub(HIST);
        while self.known.front().is_some_and(|k| k.0 < keep_from) {
            self.known.pop_front();
        }
        if let Some(s) = self.buf.front() {
            let t0 = s.t - 4.0 * PERIOD;
            while self.sub_ev.front().is_some_and(|e| e.0 < t0) {
                self.sub_ev.pop_front();
            }
        }
    }

    /// Nearest ≤ 16 scans with ABST (by index, within ±400), excluding `i` if `skip`.
    fn near(&self, i: u64, skip: bool) -> Vec<(f64, f64)> {
        let known = &self.known;
        let p = known.partition_point(|&(j, _)| j < i);
        let (mut lo, mut hi) = (p, p);
        let mut v = Vec::with_capacity(16);
        while v.len() < 16 {
            let dl = (lo > 0).then(|| i - known[lo - 1].0);
            let dh = (hi < known.len()).then(|| known[hi].0.abs_diff(i));
            let take_lo = match (dl, dh) {
                (Some(a), Some(b)) => a <= b,
                (Some(_), None) => true,
                (None, Some(_)) => false,
                (None, None) => break,
            };
            let (j, a) = if take_lo {
                lo -= 1;
                known[lo]
            } else {
                hi += 1;
                known[hi - 1]
            };
            if j.abs_diff(i) > HIST {
                break;
            }
            if skip && j == i {
                continue;
            }
            v.push((j as f64 - i as f64, a as f64));
        }
        v
    }

    /// Coarse ABST of scan `i` (Theil-Sen over its neighbours) and its index-parity azimuth.
    fn coarse(&self, i: u64, skip: bool) -> Option<(f64, u32)> {
        let v = self.near(i, skip);
        if v.len() < 4 {
            return None;
        }
        let mut sl = Vec::with_capacity(v.len() * v.len() / 2);
        for a in 0..v.len() {
            for b in a + 1..v.len() {
                if v[a].0 != v[b].0 {
                    sl.push((v[b].1 - v[a].1) / (v[b].0 - v[a].0));
                }
            }
        }
        if sl.is_empty() {
            return None;
        }
        let m = sl.len() / 2;
        let s = *sl.select_nth_unstable_by(m, f64::total_cmp).1;
        let mut ic: Vec<f64> = v.iter().map(|&(d, a)| a - s * d).collect();
        let m = ic.len() / 2;
        let est = *ic.select_nth_unstable_by(m, f64::total_cmp).1;
        // azimuth parity: index parity -> ABST parity, voted over the neighbours
        let mut pv = [0u32; 2];
        for &(d, a) in &v {
            let j = (i as i64 + d as i64) as u64;
            pv[((a as u64 + j) % 2) as usize] += 1;
        }
        let c = if pv[1] > pv[0] { 1 } else { 0 };
        Some((est, ((i + c) % 2) as u32))
    }

    fn prepare(&mut self, k: usize) {
        let tpf = self.tpf;
        let (i, abst) = (self.buf[k].index, self.buf[k].abst);
        if let Some(a) = abst {
            if let Some((e, _)) = self.coarse(i, true) {
                let d = (e - a as f64).abs().round() as u32;
                self.st.fit_resid[match d {
                    0 => 0,
                    1..=2 => 1,
                    3..=6 => 2,
                    _ => 3,
                }] += 1;
            }
        }
        let co0 = self.coarse(i, false);
        // coarse ABST moved onto the track the scan's sequence numbers point to
        let co = co0.map(|(e, az)| {
            let Some(c) = self.seq_c() else { return (e, az) };
            let p = (tpf * 12) as f64;
            let mut d: Vec<f64> = self.buf[k]
                .blocks
                .iter()
                .filter(|b| self.seq_ok(b))
                .map(|b| {
                    let fm = ((b.id[0] >> 4) as u32 + 12 - c) % 12; // frame mod 12 (+1000 ≡ 4)
                    let fm = (fm + 12 - 1000 % 12) % 12;
                    let a0 = self.off as f64 + (2 * (b.id[0] & 15) as u32 + az) as f64 + tpf as f64 * fm as f64;
                    let a = a0 + ((e - a0) / p).round() * p;
                    a - e
                })
                .collect();
            if d.len() < 3 {
                return (e, az);
            }
            let m = d.len() / 2;
            let m = *d.select_nth_unstable_by(m, f64::total_cmp).1;
            if m.abs() >= tpf as f64 / 2.0 {
                self.st.seq_moved += 1;
            }
            (e + m, az)
        });
        // Head azimuth from the subcode the same head pass read: a pass ends in the subcode
        // area, so the first subcode group (whole ABST) read within one track period after a
        // block is from the same head, and its ABST parity is the head's azimuth. This does
        // not depend on how the input was cut into scans (a cut half a scan off would
        // otherwise swap the two tracks of every pair).
        if let Some((e, _)) = co0 {
            let s = &self.buf[k];
            let parts = sub_parts(&s.blocks);
            for g in 0..4 {
                if let (Some(a), Some(b), Some(c)) = (parts[3 * g], parts[3 * g + 1], parts[3 * g + 2]) {
                    let v = group_value([a.0, b.0, c.0]);
                    if (v as f64 - e).abs() < tpf as f64 {
                        let t = s.t + c.1 / self.fs;
                        let at = self.sub_ev.partition_point(|x| x.0 <= t);
                        self.sub_ev.insert(at, (t, v));
                    }
                }
            }
        }
        let s = &mut self.buf[k];
        s.co = co;
        s.prepared = true;
    }

    /// Every subcode group read within ±3 head passes votes: k whole passes after the
    /// block's own pass, its parity is the block's flipped k times (heads alternate).
    fn az_of(&self, t: f64) -> Option<u32> {
        let lo = self.sub_ev.partition_point(|e| e.0 < t - 3.0 * PERIOD);
        let mut v = [0u32; 2];
        for e in self.sub_ev.range(lo..).take_while(|e| e.0 <= t + 3.0 * PERIOD) {
            let k = ((e.0 - t) / PERIOD).floor() as i64;
            v[((e.1 as i64 + k).rem_euclid(2)) as usize] += 1;
        }
        (v[0] != v[1]).then_some(if v[1] > v[0] { 1 } else { 0 })
    }

    fn place_scan(&mut self, s: Scan) -> Placed {
        let tpf = self.tpf;
        let off = self.off;
        let co = s.co;
        let mut placed: Vec<(u32, RawSyncBlock)> = Vec::with_capacity(s.blocks.len());
        // subcode: every group of 3 sync blocks carries a whole ABST; blocks of groups that
        // are incomplete go to the scan's ABST
        let parts = sub_parts(&s.blocks);
        let grp = |g: usize| match (parts[3 * g], parts[3 * g + 1], parts[3 * g + 2]) {
            (Some(a), Some(b), Some(c)) => Some(group_value([a.0, b.0, c.0])),
            _ => None,
        };
        // the ABST must be near the scans' line (guards against bad ID parts and stray pass
        // ABSTs); without a line there is nothing to check it against
        let near_ok = |a: &u32| co.is_some_and(|(e, _)| (*a as f64 - e).abs() < tpf as f64);
        // (only error-free ones: a track is usually read more than once here, and a soft-
        // corrected subcode block can carry a wrong time code)
        for b in s.blocks.iter().filter(|b| b.kind == SectorKind::Subcode && b.id_status == IdStatus::Ok && b.inner_clean && b.syb < 12) {
            let (a, k) = match (grp(b.syb as usize / 3).filter(near_ok), s.abst.filter(near_ok)) {
                (Some(a), _) => (a, 0),
                (None, Some(a)) => (a, 1),
                _ => continue,
            };
            self.st.subcode[k] += 1;
            placed.push((a, b.clone()));
        }
        let inner = RsCode::dv_inner();
        // placed blocks of this scan: (kind, pos, syb, track) anchor damaged-ID blocks
        let mut anchors: Vec<(SectorKind, f64, u8, u32)> = Vec::new();
        let mut rest: Vec<RawSyncBlock> = Vec::new();
        for mut b in s.blocks.into_iter() {
            if b.nbytes != 90 || !matches!(b.kind, SectorKind::Audio | SectorKind::Video) {
                continue;
            }
            if b.id_status != IdStatus::Ok {
                rest.push(b);
                continue;
            }
            if b.id[1] != b.syb {
                self.st.id_mismatch += 1;
                continue;
            }
            self.st.blocks += 1;
            if !b.inner_clean {
                let mut cw = [0u8; 85];
                cw.copy_from_slice(&b.bytes[5..90]);
                match inner.decode(&mut cw, &[]) {
                    Ok(info) if info.corrected() <= 2 => {
                        b.bytes[5..90].copy_from_slice(&cw);
                        b.inner_clean = true;
                        self.st.corrected += 1;
                    }
                    // kept as a candidate: the track decoder retries it (erasures, outer code)
                    _ => self.st.unclean += 1,
                }
            }
            let tp = (b.id[0] & 15) as u32;
            let Some((est, az0)) = co.filter(|_| tp < tpf / 2) else {
                self.st.placed[2] += 1;
                continue;
            };
            let az = match self.az_of(s.t + b.pos / self.fs) {
                Some(az) => {
                    self.st.az_sub[(az != az0) as usize] += 1;
                    az
                }
                None => az0,
            };
            // (a - off) mod tpf == 2t + az', az' = (a - off) parity = a parity (off even)
            let want = 2 * tp + az;
            let base = est.round() as i64;
            let a = (-(tpf as i64)..=tpf as i64)
                .map(|k| base + k)
                .filter(|&a| a >= 0 && ((a as u32 + tpf * 1000 - off) % tpf) == want)
                .min_by_key(|&a| (a - base).abs());
            let Some(a) = a else {
                self.st.placed[2] += 1;
                continue;
            };
            self.st.placed[if b.kind == SectorKind::Audio { 0 } else { 1 }] += 1;
            anchors.push((b.kind, b.pos, b.syb, a as u32));
            placed.push((a as u32, b));
        }
        // Blocks whose ID did not check (weak spots, e.g. the audio sector at the track
        // start): their sync block number is the reader's guess from the position. Keep one
        // when valid-ID blocks of one track around it in this scan confirm that guess (block
        // spacing measured between them); it goes to their track.
        // A scan whose valid-ID blocks all lie on one track read that track from end to end
        // (normal speed): its other blocks are that track's too, like in the per-track path
        // (sectors whose IDs nearly all failed have no anchors of their own).
        let mut cnt: BTreeMap<u32, usize> = BTreeMap::new();
        for x in &anchors {
            *cnt.entry(x.3).or_default() += 1;
        }
        let whole = cnt.iter().max_by_key(|(_, c)| **c).filter(|(_, c)| **c >= 50 && **c * 20 >= anchors.len() * 19).map(|(a, _)| *a);
        for b in rest {
            let kind = if b.syb <= 16 { SectorKind::Audio } else { SectorKind::Video };
            match anchored(&anchors, kind, b.pos, b.syb).or(whole) {
                Some(a) => {
                    self.st.anchored[0] += 1;
                    placed.push((a, b));
                }
                None => self.st.anchored[1] += 1,
            }
        }
        Placed { index: s.index, pos: co.map(|c| c.0), blocks: placed }
    }
}

/// Place a whole set of records at once (`--merge-trick`): blocks per absolute track, rows
/// settled as by [`TrackStore::to_blocks`].
pub fn place(recs: Vec<Rec>, tpf: u32, fs: f64) -> (BTreeMap<u32, Vec<RawSyncBlock>>, PlaceStats, StoreStats) {
    let mut scans: BTreeMap<u64, (f64, i32, Vec<RawSyncBlock>)> = BTreeMap::new();
    for r in recs {
        let e = scans.entry(r.index).or_insert((r.t, -1, Vec::new()));
        if r.pass_abs >= 0 {
            e.1 = r.pass_abs;
        }
        e.2.push(r.b);
    }
    let mut p = Placer::new(tpf, fs);
    let mut placed = Vec::new();
    for (i, (t, pa, blocks)) in scans {
        p.push_scan(i, t, (pa >= 0).then_some(pa as u32), blocks, &mut placed);
    }
    p.finish(&mut placed);
    let mut stores: BTreeMap<u32, TrackStore> = BTreeMap::new();
    for s in placed {
        for (a, b) in s.blocks {
            stores.entry(a).or_default().insert(b, 1, s.index as u32);
        }
    }
    let mut ss = StoreStats::default();
    let out = stores.into_iter().map(|(a, s)| (a, s.to_blocks(&mut ss))).collect();
    (out, p.st, ss)
}

/// Track of a block at `pos` guessed as sync block `syb`, if the valid-ID blocks of the scan
/// around it (same sector, one track) put that sync block number at that position.
fn anchored(an: &[(SectorKind, f64, u8, u32)], kind: SectorKind, pos: f64, syb: u8) -> Option<u32> {
    // nearest anchor, then the nearest one with another sync block number on the same track
    let p = an.iter().filter(|x| x.0 == kind).min_by(|x, y| (x.1 - pos).abs().total_cmp(&(y.1 - pos).abs()))?;
    let q = an.iter().filter(|x| x.0 == kind && x.2 != p.2 && x.3 == p.3).min_by(|x, y| (x.1 - pos).abs().total_cmp(&(y.1 - pos).abs()))?;
    let r = (q.1 - p.1) / (q.2 as f64 - p.2 as f64);
    if r <= 0.0 || (syb as i32 - p.2 as i32).abs() > 4 {
        return None;
    }
    let pred = p.1 + (syb as f64 - p.2 as f64) * r;
    ((pred - pos).abs() < 0.25 * r).then_some(p.3)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blk(syb: u8, fill: u8, clean: bool, rel: f32) -> RawSyncBlock {
        let mut bytes = [fill; 111];
        bytes[..5].copy_from_slice(&[0, 0, 0, 0, 0]);
        RawSyncBlock { kind: SectorKind::Video, syb, id: [0, syb, 0], id_status: IdStatus::Ok, nbytes: 90, bytes, rel: [rel; 111], inner_clean: clean, pos: 0.0, sync_score: 1.0, wave: None }
    }

    #[test]
    fn majority_and_ties() {
        let mut s = TrackStore::default();
        s.insert(blk(30, 1, true, 1.0), 2, 0);
        s.insert(blk(30, 2, true, 1.0), 1, 0);
        s.insert(blk(31, 3, true, 1.0), 1, 0);
        s.insert(blk(31, 4, true, 1.0), 1, 0);
        let mut st = StoreStats::default();
        let v = s.to_blocks(&mut st);
        assert_eq!(st.row_votes, [1, 1]);
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].bytes[10], 1);
    }

    #[test]
    fn unclean_dropped_once_clean_and_combined_per_scan() {
        let mut s = TrackStore::default();
        // two reads of scan 7 (correlated) and one of scan 8
        let mut a = blk(40, 5, false, 1.0);
        a.bytes[20] = 9;
        s.insert(a.clone(), 1, 7);
        s.insert(a, 1, 7);
        s.insert(blk(40, 5, false, 3.0), 1, 8);
        let mut st = StoreStats::default();
        let v = s.to_blocks(&mut st);
        assert_eq!(st.combined, 1);
        // scan 8's value wins byte 20 (3.0 vs 1.0: scan 7 counted once)
        assert_eq!(v[0].bytes[20], 5);
        assert_eq!(v[0].rel[20], 2.0);
        assert_eq!(v[0].rel[30], 4.0);
        s.insert(blk(40, 6, true, 1.0), 1, 9);
        assert_eq!(s.to_blocks(&mut st).len(), 1);
    }

    #[test]
    fn block_record_roundtrip() {
        let mut b = blk(50, 7, false, 0.5);
        b.rel[60] = 2.25;
        let mut v = Vec::new();
        write_block(&mut v, &b);
        assert_eq!(v.len(), block_len(&v));
        let r = read_block(&v);
        assert_eq!(r.bytes[..90], b.bytes[..90]);
        assert_eq!((r.syb, r.inner_clean, r.rel[60], r.rel[61]), (50, false, 2.25, 0.5));
    }
}
