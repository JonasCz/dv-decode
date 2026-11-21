//! ID-part parsing for audio/video sync blocks (IEC 61834-2 3.3.3, figs. 8 and 11).
//!
//! ID0 low nibble = track pair number (Trp3..0). ID0 high nibble = sequence number
//! (Seq3..0) for data blocks carrying payload, and AP bits for pre-/post-/parity blocks.
//! ID1 = sync block number.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AvId {
    pub id0: u8,
    pub syb: u8,
}

impl AvId {
    #[inline]
    pub fn new(id0: u8, id1: u8) -> Self {
        AvId { id0, syb: id1 }
    }
    /// Track pair number (0..=4 for 525-60, 0..=5 for 625-50).
    #[inline]
    pub fn track_pair(&self) -> u8 {
        self.id0 & 0x0f
    }
    /// High nibble of ID0: sequence number for payload blocks, AP field otherwise.
    #[inline]
    pub fn upper(&self) -> u8 {
        self.id0 >> 4
    }
    /// Sync block carries payload whose ID0 high nibble is the sequence number.
    #[inline]
    pub fn has_seq(&self) -> bool {
        matches!(self.syb, 2..=10 | 19..=156)
    }
}
