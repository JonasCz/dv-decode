//! Group decoded head passes into video frames (track index = DIF sequence number).
//!
//! Track index within a frame = 2·(track pair number) + h, where h distinguishes the two
//! tracks of a pair. h is taken from playback order (the first of two consecutive passes
//! with the same pair number is even). Unreadable tracks get the successor of the
//! previous index. A frame is emitted when the index wraps or a slot repeats.

use crate::format::System;
use crate::track::DecodedTrack;

pub struct FrameGrouper {
    tpf: usize,
    slots: Vec<Option<DecodedTrack>>,
    filled: usize,
    prev: Option<(u8, usize)>, // (track pair, index)
    pub frames: u64,
}

impl FrameGrouper {
    pub fn new(system: System) -> Self {
        let tpf = match system {
            System::Sd525_60 => 10,
            System::Sd625_50 => 12,
        };
        FrameGrouper { tpf, slots: (0..tpf).map(|_| None).collect(), filled: 0, prev: None, frames: 0 }
    }

    /// Add the next head pass; completed frames (slot i = DIF sequence i) are appended
    /// to `out`.
    pub fn push(&mut self, t: DecodedTrack, out: &mut Vec<Vec<Option<DecodedTrack>>>) {
        let idx = match (t.track_pair, self.prev) {
            (Some(trp), Some((ptrp, pidx))) if trp == ptrp && pidx == 2 * trp as usize => 2 * trp as usize + 1,
            (Some(trp), _) if (2 * trp as usize) < self.tpf => 2 * trp as usize,
            (_, Some((_, pidx))) => (pidx + 1) % self.tpf,
            _ => 0,
        };
        let wrap = matches!(self.prev, Some((_, p)) if idx <= p) || self.slots[idx].is_some();
        if wrap && self.filled > 0 {
            out.push(self.take());
        }
        self.prev = Some((t.track_pair.unwrap_or((idx / 2) as u8), idx));
        self.slots[idx] = Some(t);
        self.filled += 1;
        if idx == self.tpf - 1 {
            out.push(self.take());
        }
    }

    fn take(&mut self) -> Vec<Option<DecodedTrack>> {
        self.frames += 1;
        self.filled = 0;
        std::mem::replace(&mut self.slots, (0..self.tpf).map(|_| None).collect())
    }

    /// Flush a trailing partial frame.
    pub fn finish(&mut self) -> Option<Vec<Option<DecodedTrack>>> {
        (self.filled > 0).then(|| self.take())
    }
}
