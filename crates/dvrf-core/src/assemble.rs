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
        }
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
        let ready: Vec<u32> = self.pending.keys().copied().filter(|&a| all || a < limit).collect();
        let off = self.offset();
        for a in ready {
            let (blocks, pre) = self.pending.remove(&a).unwrap();
            let mut t = match pre {
                Some(t) => t,
                None => {
                    let mut t = DecodedTrack::from_blocks(&blocks);
                    t.decode(&self.opts);
                    t
                }
            };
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
