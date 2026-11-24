//! Sync block headers (Table 31) and AUX packs (§8.3).

/// Kind of a main sync block, from the SB header byte (byte position 5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SbKind {
    Null,
    /// AUX data; `sbsc` = scramble flag, `cc` = continuity counter.
    Aux { sbsc: bool, cc: u8 },
    /// Audio PES data. `partial` = PET (last SB of a PES with a length byte).
    PesA { partial: bool, cc: u8 },
    /// Video PES data.
    PesV { partial: bool, cc: u8 },
    /// 8x / 24x search data (ignored for the normal stream).
    Search,
    Reserved,
}

impl SbKind {
    pub fn parse(h: u8) -> SbKind {
        let cc = h & 0x0F;
        let bit4 = h & 0x10 != 0;
        match h >> 5 {
            0 => {
                if h == 0 {
                    SbKind::Null
                } else {
                    SbKind::Reserved
                }
            }
            1 => SbKind::Aux { sbsc: bit4, cc },
            2 => SbKind::PesA { partial: bit4, cc },
            3 => SbKind::PesV { partial: bit4, cc },
            6 => SbKind::Search,
            _ => SbKind::Reserved,
        }
    }

    pub fn header(&self) -> u8 {
        match *self {
            SbKind::Null | SbKind::Reserved | SbKind::Search => 0,
            SbKind::Aux { sbsc, cc } => 0x20 | ((sbsc as u8) << 4) | (cc & 15),
            SbKind::PesA { partial, cc } => 0x40 | ((partial as u8) << 4) | (cc & 15),
            SbKind::PesV { partial, cc } => 0x60 | ((partial as u8) << 4) | (cc & 15),
        }
    }
}

/// AUX keywords (Table 40).
pub mod kw {
    pub const AUDIO_FRAME: u8 = 0x40;
    pub const VIDEO_FRAME: u8 = 0x44;
    pub const VBV: u8 = 0x45;
    pub const DV_MULTI: u8 = 0x48;
    pub const ECCTB: u8 = 0x50;
    pub const NO_INFO: u8 = 0x3F;
    pub const NULL: u8 = 0x7F;
}

/// Total size (keyword included) of the pack starting at `data[0]`, if determinable.
pub fn pack_size(data: &[u8]) -> Option<usize> {
    let k = *data.first()? & 0x7F;
    if k < 0x40 {
        Some(5)
    } else {
        Some(2 + *data.get(1)? as usize)
    }
}

/// Iterate over the packs of an AUX byte stream: `(keyword, whole pack bytes)`.
/// Stops at the first incomplete pack.
pub fn iter_packs(data: &[u8]) -> impl Iterator<Item = (u8, &[u8])> {
    let mut rest = data;
    std::iter::from_fn(move || {
        let sz = pack_size(rest)?;
        if sz > rest.len() {
            return None;
        }
        let (p, r) = rest.split_at(sz);
        rest = r;
        Some((p[0] & 0x7F, p))
    })
}

/// True if `data` consists of complete packs only (and is non-empty).
pub fn packs_complete(data: &[u8]) -> bool {
    let mut rest = data;
    while !rest.is_empty() {
        match pack_size(rest) {
            Some(sz) if sz <= rest.len() => rest = &rest[sz..],
            _ => return false,
        }
    }
    !data.is_empty()
}

fn get33(b: &[u8]) -> u64 {
    (b[0] as u64) | (b[1] as u64) << 8 | (b[2] as u64) << 16 | (b[3] as u64) << 24 | ((b[4] & 1) as u64) << 32
}

fn put33(v: u64, b: &mut [u8]) {
    b[0] = v as u8;
    b[1] = (v >> 8) as u8;
    b[2] = (v >> 16) as u8;
    b[3] = (v >> 24) as u8;
    b[4] = ((v >> 32) & 1) as u8;
}

/// Audio frame pack (keyword 40h, Table 42): 17 bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioFramePack {
    /// Extended track number (24 bit), `DTS / 300.3`.
    pub etn: u32,
    pub mute_frames: u8,
    /// Number of AAUs in the Pack-A (0xF = no information).
    pub n_aau: u8,
    /// PTS of the first AAU (90 kHz, 33 bit).
    pub pts: u64,
    /// Lip-sync compensation (90 kHz units).
    pub compensation: i16,
    /// Audio mode bytes 14..=17 (bit rate/FS, compress/channel mode, ancillary, CGMS/REC ST).
    pub mode: [u8; 4],
}

impl AudioFramePack {
    pub const LEN: usize = 17;

    pub fn parse(p: &[u8]) -> Option<Self> {
        if p.len() < Self::LEN || p[0] & 0x7F != kw::AUDIO_FRAME {
            return None;
        }
        Some(AudioFramePack {
            etn: p[2] as u32 | (p[3] as u32) << 8 | (p[4] as u32) << 16,
            mute_frames: p[5] >> 4,
            n_aau: p[5] & 15,
            pts: get33(&p[6..11]),
            compensation: i16::from_le_bytes([p[11], p[12]]),
            mode: [p[13], p[14], p[15], p[16]],
        })
    }

    pub fn to_bytes(&self) -> [u8; Self::LEN] {
        let mut p = [0u8; Self::LEN];
        p[0] = kw::AUDIO_FRAME;
        p[1] = 0x0F;
        p[2] = self.etn as u8;
        p[3] = (self.etn >> 8) as u8;
        p[4] = (self.etn >> 16) as u8;
        p[5] = (self.mute_frames << 4) | (self.n_aau & 15);
        put33(self.pts, &mut p[6..11]);
        p[11..13].copy_from_slice(&self.compensation.to_le_bytes());
        p[13..17].copy_from_slice(&self.mode);
        p
    }

    /// 384 kb/s, 48 kHz, MPEG-1 Layer II stereo, ancillary data present (as recorded by decks).
    pub const DEFAULT_MODE: [u8; 4] = [0xE1, 0x20, 0x00, 0x20];
}

/// Video frame pack (keyword 44h, Table 43): 59 bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoFramePack {
    pub etn: u32,
    pub n_frames: u8,
    /// Picture type of the first PES-V (0 stuffing, 1 I, 2 B, 3 P, 4 copy, 5 V-END, ...).
    pub data_h: u8,
    /// vbv_delay of the first picture (90 kHz units).
    pub vbv_delay: u16,
    /// Header size / video rate step.
    pub header_size: u8,
    /// DTS of the first PES-V (90 kHz, 33 bit).
    pub dts: u64,
    pub pf: bool,
    pub tf: bool,
    pub rf: bool,
    pub sfr: u8,
    /// The complete 59 bytes, for fields not modelled above.
    pub raw: Vec<u8>,
}

impl VideoFramePack {
    pub const LEN: usize = 59;

    /// Reference deck template (1440x1080, 25 Mb/s, N=15 M=3, 29.97 Hz): bytes 15.. as recorded.
    const TEMPLATE: [u8; Self::LEN] = [
        0x44, 0x39, 0x22, 0x04, 0x07, 0x03, 0x03, 0x1c, 0x56, 0x01, 0xaf, 0xf2, 0x3a, 0x08, 0x00, 0x44, 0x16,
        0xa0, 0x05, 0x38, 0x04, 0x34, 0x24, 0xf4, 0x00, 0xc0, 0x01, 0x46, 0x04, 0x7b, 0x07, 0x89, 0xb2, 0xa5,
        0xc0, 0xff, 0xf1, 0xf2, 0x11, 0xff, 0xb1, 0x81, 0xd8, 0x30, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    ];

    pub fn parse(p: &[u8]) -> Option<Self> {
        if p.len() < Self::LEN || p[0] & 0x7F != kw::VIDEO_FRAME {
            return None;
        }
        Some(VideoFramePack {
            etn: p[2] as u32 | (p[3] as u32) << 8 | (p[4] as u32) << 16,
            n_frames: p[5],
            data_h: p[6] & 15,
            vbv_delay: u16::from_le_bytes([p[7], p[8]]),
            header_size: p[9],
            dts: get33(&p[10..15]),
            pf: p[15] & 0x80 != 0,
            tf: p[15] & 0x40 != 0,
            rf: p[15] & 0x20 != 0,
            sfr: p[15] & 15,
            raw: p[..Self::LEN].to_vec(),
        })
    }

    /// A pack with the reference video mode (1440x1080 29.97i, 25 Mb/s) and the given
    /// timing fields.
    pub fn new(etn: u32, n_frames: u8, data_h: u8, vbv_delay: u16, dts: u64) -> Self {
        let mut v = Self::parse(&Self::TEMPLATE).unwrap();
        v.etn = etn;
        v.n_frames = n_frames;
        v.data_h = data_h;
        v.vbv_delay = vbv_delay;
        v.dts = dts;
        v.raw = Self::TEMPLATE.to_vec();
        v
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut p = if self.raw.len() >= Self::LEN { self.raw.clone() } else { Self::TEMPLATE.to_vec() };
        p[0] = kw::VIDEO_FRAME;
        p[1] = 0x39;
        p[2] = self.etn as u8;
        p[3] = (self.etn >> 8) as u8;
        p[4] = (self.etn >> 16) as u8;
        p[5] = self.n_frames;
        p[6] = self.data_h & 15;
        p[7..9].copy_from_slice(&self.vbv_delay.to_le_bytes());
        p[9] = self.header_size;
        put33(self.dts, &mut p[10..15]);
        p[15] = ((self.pf as u8) << 7) | ((self.tf as u8) << 6) | ((self.rf as u8) << 5) | (self.sfr & 15);
        p
    }
}

/// Parsed content of an AUX group.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub enum PackInfo {
    #[default]
    None,
    Audio(AudioFramePack),
    Video(VideoFramePack),
}

impl PackInfo {
    /// Parse the first pack of an AUX-A / AUX-V group.
    pub fn parse(audio: bool, packs: &[u8]) -> PackInfo {
        if audio {
            AudioFramePack::parse(packs).map(PackInfo::Audio).unwrap_or_default()
        } else {
            VideoFramePack::parse(packs).map(PackInfo::Video).unwrap_or_default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_roundtrip() {
        for h in 0..=255u8 {
            let k = SbKind::parse(h);
            match k {
                SbKind::Aux { .. } | SbKind::PesA { .. } | SbKind::PesV { .. } => assert_eq!(k.header(), h),
                _ => {}
            }
        }
        assert_eq!(SbKind::parse(0), SbKind::Null);
    }

    #[test]
    fn audio_pack_matches_reference_bytes() {
        // From the reference deck's AUX-A PES.
        let raw = [0x40, 0x0f, 0x40, 0x04, 0x07, 0x05, 0xdf, 0x22, 0x3b, 0x08, 0x00, 0x00, 0x00, 0xe1, 0x20, 0x00, 0x20];
        let a = AudioFramePack::parse(&raw).unwrap();
        assert_eq!(a.etn, 0x070440);
        assert_eq!((a.mute_frames, a.n_aau), (0, 5));
        assert_eq!(a.pts, 138_093_279);
        assert_eq!(a.to_bytes(), raw);
    }

    #[test]
    fn video_pack_roundtrip() {
        let v = VideoFramePack::new(0x070422, 3, 3, 22044, 138_080_943);
        let b = v.to_bytes();
        let p = VideoFramePack::parse(&b).unwrap();
        assert_eq!(p.etn, 0x070422);
        assert_eq!(p.vbv_delay, 22044);
        assert_eq!(p.dts, 138_080_943);
        assert!(p.tf && !p.pf);
        assert_eq!(p.sfr, 4);
        assert_eq!(p.to_bytes(), b);
    }

    #[test]
    fn pack_iteration() {
        let mut d = AudioFramePack { etn: 1, mute_frames: 0, n_aau: 4, pts: 5, compensation: 0, mode: AudioFramePack::DEFAULT_MODE }
            .to_bytes()
            .to_vec();
        d.extend_from_slice(&[0x3F, 1, 2, 3, 4]);
        d.extend_from_slice(&[0x7F, 2, 0xFF, 0xFF]);
        let k: Vec<u8> = iter_packs(&d).map(|(k, _)| k).collect();
        assert_eq!(k, vec![0x40, 0x3F, 0x7F]);
        assert!(packs_complete(&d));
        assert!(!packs_complete(&d[..d.len() - 1]));
    }
}
