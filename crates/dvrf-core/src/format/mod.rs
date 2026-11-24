//! Physical and logical tape format descriptions.
//!
//! The physical layer of all DV-family formats (DV SD 525/625, DVCAM, HDV) shares the
//! same channel code (randomizer + 24/25 + interleaved NRZI) and the same 90-byte
//! data-sync-block structure. What differs is track count per frame, track pitch,
//! sector payload interpretation and (for HDV) the payload format. [`TrackFormat`]
//! captures the parts the read channel and track assembler need.

pub mod hd2;
pub mod id;
pub mod randomizer;

/// Channel bit rate shared by DV SD / DVCAM / HDV (bits per second).
pub const CHANNEL_BIT_RATE: f64 = 41.85e6;

/// A pre-modulated (NRZ-domain, MSB first) sync pattern.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SyncPattern {
    /// Pattern bits, MSB = first bit on tape.
    pub bits: u32,
    /// Number of bits.
    pub len: u8,
}

impl SyncPattern {
    /// Bit `i` (0 = first on tape) as 0/1.
    #[inline]
    pub const fn bit(&self, i: usize) -> u8 {
        ((self.bits >> (self.len as usize - 1 - i)) & 1) as u8
    }
    /// The complementary pattern (e.g. G = !F).
    pub const fn complement(&self) -> SyncPattern {
        SyncPattern { bits: !self.bits & ((1u32 << self.len) - 1), len: self.len }
    }
}

/// Sync pattern F (audio/video sectors); G is its complement.
pub const SYNC_F: SyncPattern = SyncPattern { bits: 0b0_0011_1111_1111_0001, len: 17 };
/// Sync pattern D (subcode sector / APT saving area); E is its complement.
pub const SYNC_D: SyncPattern = SyncPattern { bits: 0b0_0000_1111_1111_1101, len: 17 };

/// HDV HD2 main-sector sync pattern M0 (IEC 61834-11), as printed in the standard; M1 is its
/// complement. NRZ-domain hypothesis (same convention as F/G); may be overridden for
/// experiments with the `DVRF_HDV_SYNC` environment variable (17 binary digits).
pub const SYNC_M0: SyncPattern = SyncPattern { bits: 0b0_1011_1111_1111_0000, len: 17 };

/// Bits per 25-bit codeword (one extra bit + 3 bytes, or 17-bit sync + 1 byte).
pub const CODEWORD_BITS: usize = 25;

/// Kind of sector on a helical track.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SectorKind {
    Iti,
    Audio,
    Video,
    Subcode,
    /// HDV HD2 main sector (139 data sync blocks of 111 bytes, no pre/post-sync).
    Main,
}

/// Layout of one sync-block sector.
#[derive(Clone, Copy, Debug)]
pub struct SectorLayout {
    pub kind: SectorKind,
    /// Sync pattern family (F/G or D/E).
    pub sync: SyncPattern,
    /// Bytes per data-sync block, including sync and ID (90, 111 or 12).
    pub block_bytes: usize,
    /// Number of pre-sync blocks (6 bytes each) preceding the data-sync blocks.
    pub pre_sync: usize,
    /// Number of data-sync blocks.
    pub data_blocks: usize,
    /// Number of post-sync blocks (6 bytes each).
    pub post_sync: usize,
    /// Sync block number of the first (pre-)sync block in this sector.
    pub first_syb: u8,
    /// Nominal offset of the first sync pattern from the start of the track (bits),
    /// i.e. start of the ITI preamble.
    pub nominal_offset_bits: u32,
}

impl SectorLayout {
    #[inline]
    pub const fn block_bits(&self) -> usize {
        self.block_bytes / 3 * CODEWORD_BITS
    }
}

/// Television system.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum System {
    /// 525 lines / 59.94 Hz ("NTSC")
    Sd525_60,
    /// 625 lines / 50 Hz ("PAL")
    Sd625_50,
}

/// Static description of a helical track format.
pub trait TrackFormat: Send + Sync {
    fn name(&self) -> &'static str;
    fn system(&self) -> System;
    fn tracks_per_frame(&self) -> usize;
    /// Track repetition period in seconds (one head pass).
    fn track_period_s(&self) -> f64;
    /// Total recorded bits per track excluding overwrite margin.
    fn track_bits(&self) -> u32;
    fn sectors(&self) -> &'static [SectorLayout];
    fn sector(&self, kind: SectorKind) -> Option<&'static SectorLayout> {
        self.sectors().iter().find(|s| s.kind == kind)
    }
}

/// DV SD (IEC 61834-2) track format. DVCAM shares this track structure (different
/// track pitch / tape speed only), so it is represented by the same type.
#[derive(Clone, Copy, Debug)]
pub struct DvSd {
    pub system: System,
}

// 525-60 nominal track layout (IEC 61834-2 fig. 3), offsets from start of ITI:
// ITI 3600 | G1 625 | PR1 500 (400 run-up + 2x50 pre-sync) | audio 14x750 | PO1 550 (50 post-sync + 500 guard)
// G2 700 | PR2 500 | video 149x750 | PO2 975 | G3 1550 | PR3 1200 | subcode 12x100 | PO3 1325 | OM 1250
const ITI_BITS: u32 = 3600;
const AUDIO_PRESYNC_525: u32 = ITI_BITS + 625 + 400;
const AUDIO_END_525: u32 = AUDIO_PRESYNC_525 + 100 + 14 * 750 + 550;
const VIDEO_PRESYNC_525: u32 = AUDIO_END_525 + 700 + 400;
const VIDEO_END_525: u32 = VIDEO_PRESYNC_525 + 100 + 149 * 750 + 975;
const SUBCODE_525: u32 = VIDEO_END_525 + 1550 + 1200;

static SECTORS_525: [SectorLayout; 3] = [
    SectorLayout {
        kind: SectorKind::Audio,
        sync: SYNC_F,
        block_bytes: 90,
        pre_sync: 2,
        data_blocks: 14,
        post_sync: 1,
        first_syb: 0,
        nominal_offset_bits: AUDIO_PRESYNC_525,
    },
    SectorLayout {
        kind: SectorKind::Video,
        sync: SYNC_F,
        block_bytes: 90,
        pre_sync: 2,
        data_blocks: 149,
        post_sync: 1,
        first_syb: 17,
        nominal_offset_bits: VIDEO_PRESYNC_525,
    },
    SectorLayout {
        kind: SectorKind::Subcode,
        sync: SYNC_D,
        block_bytes: 12,
        pre_sync: 0,
        data_blocks: 12,
        post_sync: 0,
        first_syb: 0,
        nominal_offset_bits: SUBCODE_525,
    },
];

impl TrackFormat for DvSd {
    fn name(&self) -> &'static str {
        match self.system {
            System::Sd525_60 => "DV SD 525-60",
            System::Sd625_50 => "DV SD 625-50",
        }
    }
    fn system(&self) -> System {
        self.system
    }
    fn tracks_per_frame(&self) -> usize {
        match self.system {
            System::Sd525_60 => 10,
            System::Sd625_50 => 12,
        }
    }
    fn track_period_s(&self) -> f64 {
        match self.system {
            System::Sd525_60 => 1001.0 / 30000.0 / 10.0,
            System::Sd625_50 => 1.0 / 25.0 / 12.0,
        }
    }
    fn track_bits(&self) -> u32 {
        match self.system {
            // 625-50 subcode postamble is 1200 bits instead of 1325 (IEC 61834-2 fig. 4)
            System::Sd525_60 => 134_975,
            System::Sd625_50 => 134_850,
        }
    }
    fn sectors(&self) -> &'static [SectorLayout] {
        // TODO(625-50): subcode postamble differs (1200 vs 1325 bits); sector offsets are identical
        // up to the subcode sector, so the same table is used for now.
        &SECTORS_525
    }
}

/// HDV HD2 (1080i, IEC 61834-11) track format: same channel code and track geometry as DV SD,
/// but the main sector is 139 back-to-back 111-byte sync blocks (RS(109,99) inner code over
/// ID + data + parity). `system` selects the frame rate family: `Sd525_60` = 1080i/59.94
/// (10 tracks per frame), `Sd625_50` = 1080i/50 (12 tracks per frame).
#[derive(Clone, Copy, Debug)]
pub struct Hdv2 {
    pub system: System,
}

/// Number of data sync blocks in the HD2 main sector.
pub const HD2_MAIN_BLOCKS: usize = 139;
/// Bytes per HD2 main sync block (sync 2 + ID 3 + data 96 + inner parity 10).
pub const HD2_BLOCK_BYTES: usize = 111;

static SECTORS_HD2: [SectorLayout; 2] = [
    SectorLayout {
        kind: SectorKind::Main,
        sync: SYNC_M0,
        block_bytes: HD2_BLOCK_BYTES,
        pre_sync: 0,
        data_blocks: HD2_MAIN_BLOCKS,
        post_sync: 0,
        first_syb: 0,
        nominal_offset_bits: ITI_BITS,
    },
    SectorLayout {
        kind: SectorKind::Subcode,
        sync: SYNC_D,
        block_bytes: 12,
        pre_sync: 0,
        data_blocks: 12,
        post_sync: 0,
        first_syb: 0,
        // 3600 (ITI) + 128575 (main) + 275 (gap/preamble)
        nominal_offset_bits: ITI_BITS + 128_575 + 275,
    },
];

impl TrackFormat for Hdv2 {
    fn name(&self) -> &'static str {
        match self.system {
            System::Sd525_60 => "HDV HD2 1080i/60",
            System::Sd625_50 => "HDV HD2 1080i/50",
        }
    }
    fn system(&self) -> System {
        self.system
    }
    fn tracks_per_frame(&self) -> usize {
        match self.system {
            System::Sd525_60 => 10,
            System::Sd625_50 => 12,
        }
    }
    fn track_period_s(&self) -> f64 {
        match self.system {
            System::Sd525_60 => 1001.0 / 300_000.0,
            System::Sd625_50 => 1.0 / 300.0,
        }
    }
    fn track_bits(&self) -> u32 {
        match self.system {
            System::Sd525_60 => 134_975,
            System::Sd625_50 => 134_850,
        }
    }
    fn sectors(&self) -> &'static [SectorLayout] {
        &SECTORS_HD2
    }
}

/// Bytes per pre-/post-sync block.
pub const PRESYNC_BYTES: usize = 6;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sync_patterns() {
        assert_eq!(SYNC_F.bit(0), 0);
        assert_eq!(SYNC_F.bit(3), 1);
        assert_eq!(SYNC_F.bit(16), 1);
        assert_eq!(SYNC_F.complement().bits, 0b1_1100_0000_0000_1110);
        assert_eq!(SYNC_D.complement().bits, 0b1_1111_0000_0000_0010);
    }

    #[test]
    fn hd2_layout() {
        assert_eq!(SECTORS_HD2[0].block_bits(), 925);
        assert_eq!(139 * 925, 128_575);
        assert_eq!(SYNC_M0.bit(1), 1);
        assert_eq!(SYNC_M0.bit(3), 1);
        assert_eq!(SYNC_M0.bit(12), 1);
        assert_eq!(SYNC_M0.bit(13), 0);
        assert_eq!(SYNC_M0.bit(0), 0);
    }

    #[test]
    fn track_total_525() {
        assert_eq!(SUBCODE_525 + 12 * 100 + 1325, 134_975);
        assert_eq!(SECTORS_525[1].block_bits(), 750);
        assert_eq!(SECTORS_525[2].block_bits(), 100);
    }
}
