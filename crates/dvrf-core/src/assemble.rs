//! Tape assembler: attributes every sync block to its absolute track, merges all reads
//! of a track (re-reads after rewinds, or partial reads when a deck mistracks and a head
//! pass straddles two tracks), and emits complete frames.
//!
//! Track identity = absolute track number (ABST, subcode IDs). For each head pass:
//! * pass ABST = subcode ABST if readable, else predicted from the previous pass;
//! * every block whose ID is valid is assigned to the track `a` with the same azimuth
//!   parity as the pass (a head can only read tracks of its own azimuth) whose track pair
//!   number matches the block's, nearest to the pass ABST;
//! * blocks without a usable ID go to the pass's own track.
//!
//! Track index within a frame = (a − offset) mod tracks_per_frame, where the offset is
//! learned by vote (normally 0: ABST starts at 0 at the start of a recording).
//! Tracks are finalized once the read position has moved `horizon` tracks past them.

use std::collections::BTreeMap;

use crate::format::{SectorKind, System};
use crate::phy::reader::{IdStatus, RawSyncBlock};
use crate::track::{DecodeOptions, DecodedTrack};

pub struct AssembledFrame {
    /// Frame number (ABST / tracks per frame).
    pub number: u64,
    /// Slot i = track i of the frame (= DIF sequence i).
    pub tracks: Vec<Option<DecodedTrack>>,
}

pub struct TapeAssembler {
    tpf: u32,
    /// blocks per absolute track, plus the already decoded track when all of them come from
    /// one pass that was decoded with the same options (the common case: no re-decode needed)
    pending: BTreeMap<u32, (Vec<RawSyncBlock>, Option<DecodedTrack>)>,
    last_pass: Option<u32>,
    offset_votes: [u32; 12],
    horizon: u32,
    max_seen: u32,
    next_frame: Option<u64>,
    frames: BTreeMap<u64, Vec<Option<DecodedTrack>>>,
    opts: DecodeOptions,
    /// passes without readable ABST that were placed by prediction
    pub predicted_passes: u64,
    /// Extra blocks per absolute track from other reads (e.g. a trick-play capture of the
    /// same tape section, placed by the caller), merged when the track is finalized.
    extra: BTreeMap<u32, Vec<RawSyncBlock>>,
    pub merge: MergeStats,
}

/// Effect of merging [`TapeAssembler::inject`]ed blocks (tracks that had any).
#[derive(Clone, Debug, Default)]
pub struct MergeStats {
    pub tracks: u64,
    pub blocks: u64,
    /// extra payload blocks whose sequence number contradicts the track's (dropped)
    pub seq_rejects: u64,
    /// tracks built from injected blocks alone (no pushed pass had data for them)
    pub alone: u64,
    /// extra inner-clean rows vs rows the track already had good: identical / different
    pub agree: u64,
    pub disagree: u64,
    /// good rows (audio, video) before / after the merge
    pub before: [u64; 2],
    pub after: [u64; 2],
    /// tracks with complete (audio, video) before / after
    pub complete_before: [u64; 2],
    pub complete_after: [u64; 2],
    /// rows (audio, video) the merge made good that were bad before
    pub gained: [u64; 2],
    /// rows good before and bad after (should be 0)
    pub lost: [u64; 2],
}

impl TapeAssembler {
    pub fn new(system: System, opts: DecodeOptions) -> Self {
        let tpf = match system {
            System::Sd525_60 => 10,
            System::Sd625_50 => 12,
        };
        TapeAssembler {
            tpf,
            pending: BTreeMap::new(),
            last_pass: None,
            offset_votes: [0; 12],
            horizon: 2 * tpf + 4,
            max_seen: 0,
            next_frame: None,
            frames: BTreeMap::new(),
            opts,
            predicted_passes: 0,
            extra: BTreeMap::new(),
            merge: MergeStats::default(),
        }
    }

    /// Blocks to merge into absolute track `abs` when it is finalized.
    /// Tracks that get no block from a pushed pass are built from the injected blocks alone
    /// (a whole tape section can be decoded from injected blocks only).
    pub fn inject(&mut self, abs: u32, blocks: Vec<RawSyncBlock>) {
        self.extra.entry(abs).or_default().extend(blocks);
    }

    /// Votes for the ABST offset (track pair 0 at `(a - off) mod tpf == 0`), for callers that
    /// place blocks themselves and push no passes.
    pub fn vote_offset(&mut self, off: u32, n: u32) {
        self.offset_votes[(off % self.tpf) as usize] += n;
    }

    fn merge_extra(&mut self, a: u32, blocks: &[RawSyncBlock], t: DecodedTrack) -> DecodedTrack {
        let Some(mut ex) = self.extra.remove(&a) else { return t };
        let m = &mut self.merge;
        m.tracks += 1;
        if t.seq.is_none() && t.video.good_rows() + t.audio.good_rows() == 0 {
            m.alone += 1;
        }
        // payload sequence number: the track's, else the majority of the injected blocks
        let seq = t.seq.or_else(|| {
            let mut h = [0u32; 16];
            for b in ex.iter().filter(|b| b.id_status == IdStatus::Ok && b.kind != SectorKind::Subcode && matches!(b.syb, 2..=10 | 19..=156)) {
                h[(b.id[0] >> 4) as usize] += 1;
            }
            let (i, c) = h.iter().enumerate().max_by_key(|(_, c)| **c).unwrap();
            (*c > 0).then_some(i as u8)
        });
        if let Some(s) = seq {
            let n0 = ex.len();
            // (only blocks whose ID checked: a damaged ID says nothing about the block)
            ex.retain(|b| !(b.id_status == IdStatus::Ok && b.kind != SectorKind::Subcode && matches!(b.syb, 2..=10 | 19..=156) && b.id[0] >> 4 != s));
            m.seq_rejects += (n0 - ex.len()) as u64;
        }
        m.blocks += ex.len() as u64;
        for b in ex.iter().filter(|b| b.inner_clean && b.nbytes == 90) {
            let sec = if b.syb <= 16 { &t.audio } else { &t.video };
            if let Some(i) = (b.syb as usize).checked_sub(sec.first_syb as usize).filter(|&i| i < sec.rows) {
                if sec.status[i].good() {
                    if sec.data[i][..] == b.bytes[5..90] {
                        m.agree += 1;
                    } else {
                        m.disagree += 1;
                    }
                }
            }
        }
        let mut all: Vec<RawSyncBlock> = blocks.to_vec();
        all.extend(ex);
        let mut n = DecodedTrack::from_blocks(&all);
        n.decode(&self.opts);
        for (k, (s0, s1)) in [(&t.audio, &n.audio), (&t.video, &n.video)].into_iter().enumerate() {
            m.before[k] += s0.good_rows() as u64;
            m.after[k] += s1.good_rows() as u64;
            m.complete_before[k] += (s0.good_rows() == s0.rows) as u64;
            m.complete_after[k] += (s1.good_rows() == s1.rows) as u64;
            for i in 0..s0.rows {
                match (s0.status[i].good(), s1.status[i].good()) {
                    (false, true) => m.gained[k] += 1,
                    (true, false) => m.lost[k] += 1,
                    _ => {}
                }
            }
        }
        // keep the pass's subcode/ID view where the merge has none
        if n.seq.is_none() {
            n.seq = t.seq;
        }
        if n.track_pair.is_none() {
            n.track_pair = t.track_pair;
        }
        n
    }

    fn offset(&self) -> u32 {
        // votes are for (a - 2*trp) mod tpf; even track of a pair has h = 0, so the offset
        // is the first value of the most popular adjacent pair
        let t = self.tpf as usize;
        let mut best = (0u32, 0u32);
        // Ties happen when only one head's passes yield ABST (e.g. one head mistracks): all
        // votes then land on one value and both adjacent pairs score equally. Frames start
        // at an even ABST (ABST = 0 at the start of a recording), so prefer even offsets.
        for o in 0..t {
            let v = self.offset_votes[o] + self.offset_votes[(o + 1) % t];
            let better = v > best.1 || (v == best.1 && o % 2 == 0 && best.0 % 2 == 1);
            if better {
                best = (o as u32, v);
            }
        }
        best.0
    }

    fn trp_of(&self, a: u32) -> u8 {
        let off = self.offset();
        (((a + self.tpf * 1000 - off) % self.tpf) / 2) as u8
    }

    /// Feed the raw blocks of one head pass (plus its decoded track for the subcode ABST).
    pub fn push_pass(&mut self, blocks: Vec<RawSyncBlock>, pass: &DecodedTrack, out: &mut Vec<AssembledFrame>) {
        self.push_pass_inner(blocks, pass.abs_track, pass.track_pair, None, out)
    }

    /// Like [`Self::push_pass`], with `pass` = `DecodedTrack::from_blocks(&blocks)` already
    /// decoded with `opts`. If all blocks land on one track that has no other data and `opts`
    /// equals the assembler's options, that decode is reused instead of repeated.
    pub fn push_decoded_pass(&mut self, blocks: Vec<RawSyncBlock>, pass: DecodedTrack, opts: &DecodeOptions, out: &mut Vec<AssembledFrame>) {
        let (abst, trp) = (pass.abs_track, pass.track_pair);
        let reuse = (*opts == self.opts).then_some(pass);
        self.push_pass_inner(blocks, abst, trp, reuse, out)
    }

    fn push_pass_inner(&mut self, blocks: Vec<RawSyncBlock>, pass_abs: Option<u32>, pass_pair: Option<u8>, decoded: Option<DecodedTrack>, out: &mut Vec<AssembledFrame>) {
        // majority track pair of this pass
        let mut trp_h = [0u32; 16];
        for b in &blocks {
            if b.id_status == IdStatus::Ok && b.kind != SectorKind::Subcode {
                trp_h[(b.id[0] & 15) as usize] += 1;
            }
        }
        let pass_trp = trp_h.iter().enumerate().max_by_key(|(_, c)| **c).filter(|(_, c)| **c > 0).map(|(i, _)| i as u8);
        let pass_abst = match pass_abs {
            Some(a) if self.last_pass.is_none_or(|l| a.abs_diff(l) < 64) => {
                if let Some(t) = pass_pair {
                    self.offset_votes[((a + self.tpf * 1000 - 2 * t as u32) % self.tpf) as usize] += 1;
                }
                Some(a)
            }
            _ => {
                // predict: next pass is the other head (parity flips); snap by track pair
                self.last_pass.map(|l| {
                    self.predicted_passes += 1;
                    let base = l + 1;
                    match pass_trp {
                        Some(t) => (0..6).map(|k| base + 2 * k).find(|&a| self.trp_of(a) == t).unwrap_or(base),
                        None => base,
                    }
                })
            }
        };
        let Some(pa) = pass_abst else { return };
        self.last_pass = Some(pa);
        let mut targets: Vec<u32> = Vec::with_capacity(blocks.len());
        for b in &blocks {
            let a = if b.id_status == IdStatus::Ok && b.kind != SectorKind::Subcode {
                let t = b.id[0] & 15;
                // same parity as the pass, nearest with matching pair number
                let mut best = pa;
                for k in [0i64, -2, 2, -4, 4] {
                    let c = pa as i64 + k;
                    if c >= 0 && self.trp_of(c as u32) == t {
                        best = c as u32;
                        break;
                    }
                }
                best
            } else {
                pa
            };
            targets.push(a);
        }
        let single = targets.first().copied().filter(|&a0| targets.iter().all(|&a| a == a0) && !self.pending.contains_key(&a0));
        match (single, decoded) {
            (Some(a), Some(t)) => {
                self.pending.insert(a, (blocks, Some(t)));
            }
            _ => {
                for (b, a) in blocks.into_iter().zip(targets) {
                    let e = self.pending.entry(a).or_default();
                    e.1 = None; // blocks from several passes / partial pass: decode again
                    e.0.push(b);
                }
            }
        }
        self.max_seen = self.max_seen.max(pa);
        self.finalize(false, out);
    }

    fn finalize(&mut self, all: bool, out: &mut Vec<AssembledFrame>) {
        let limit = self.max_seen.saturating_sub(self.horizon);
        let mut ready: Vec<u32> = self.pending.keys().copied().filter(|&a| all || a < limit).collect();
        // injected tracks no pass reached: once the read position is past them (all of them
        // at the end, or always when no pass was pushed at all)
        let elim = if all || self.last_pass.is_none() { u32::MAX } else { limit };
        ready.extend(self.extra.keys().copied().filter(|&a| a < elim && !self.pending.contains_key(&a)));
        ready.sort_unstable();
        let off = self.offset();
        for a in ready {
            let (blocks, pre) = self.pending.remove(&a).unwrap_or_default();
            let t = match pre {
                Some(t) => t,
                None => {
                    let mut t = DecodedTrack::from_blocks(&blocks);
                    t.decode(&self.opts);
                    t
                }
            };
            let mut t = self.merge_extra(a, &blocks, t);
            t.abs_track = Some(a);
            let rel = a.wrapping_sub(off);
            let fno = (rel / self.tpf) as u64;
            let idx = (rel % self.tpf) as usize;
            if self.next_frame.is_some_and(|n| fno < n) {
                continue; // late arrival for an already emitted frame
            }
            let slots = self.frames.entry(fno).or_insert_with(|| (0..self.tpf).map(|_| None).collect());
            slots[idx] = Some(t);
        }
        // emit frames that can no longer receive tracks
        let frame_limit = if all { u64::MAX } else { (limit.saturating_sub(off) / self.tpf) as u64 };
        let done: Vec<u64> = self.frames.keys().copied().filter(|&f| f < frame_limit).collect();
        for f in done {
            let tracks = self.frames.remove(&f).unwrap();
            // fill skipped frame numbers with empty frames (keeps A/V timing)
            if let Some(n) = self.next_frame {
                for g in n..f {
                    if f - n > 50 {
                        break; // large discontinuity: don't synthesize
                    }
                    out.push(AssembledFrame { number: g, tracks: (0..self.tpf).map(|_| None).collect() });
                }
            }
            out.push(AssembledFrame { number: f, tracks });
            self.next_frame = Some(f + 1);
        }
    }

    pub fn finish(&mut self, out: &mut Vec<AssembledFrame>) {
        self.finalize(true, out);
    }
}
