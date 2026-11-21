//! Multi-pass track store: keeps the best copy of every sync block across re-reads of
//! the same tape area (e.g. after rewinding the deck), keyed by absolute track number.

use std::collections::BTreeMap;

use super::{DecodeOptions, DecodedTrack};
use crate::phy::reader::RawSyncBlock;

#[derive(Default)]
pub struct TrackStore {
    tracks: BTreeMap<u32, DecodedTrack>,
}

impl TrackStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Merge one pass of raw blocks for absolute track `abs`, re-decode, and return the
    /// merged track.
    pub fn merge(&mut self, abs: u32, blocks: &[RawSyncBlock], opts: &DecodeOptions) -> &DecodedTrack {
        let t = self.tracks.entry(abs).or_default();
        t.add_blocks(blocks);
        t.abs_track = Some(abs);
        t.decode(opts);
        t
    }

    /// Absolute track numbers whose video or audio sector is not fully recovered.
    pub fn incomplete(&self) -> impl Iterator<Item = u32> + '_ {
        self.tracks
            .iter()
            .filter(|(_, t)| t.video.good_rows() < t.video.rows || t.audio.good_rows() < t.audio.rows)
            .map(|(k, _)| *k)
    }

    pub fn get(&self, abs: u32) -> Option<&DecodedTrack> {
        self.tracks.get(&abs)
    }
}
