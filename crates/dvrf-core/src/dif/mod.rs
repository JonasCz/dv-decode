//! DIF assembly: decoded tape tracks -> DIF sequences -> DIF frames (IEC 61834-2 clause 11).
//!
//! A DIF frame is `n` DIF sequences (n = 10 for 525-60, 12 for 625-50) of 150 DIF blocks of
//! 80 bytes each: a 3-byte ID followed by 77 data bytes. Transmission order inside a DIF
//! sequence (fig. 65): H0, SC0, SC1, VA0, VA1, VA2, then 9 × (A_k, V_15k .. V_15k+14).
//!
//! Mapping from tape (all clause/table numbers refer to IEC 61834-2):
//!
//! * Header H0 (fig. 67): synthesized (DSF, DFTIA, TF1..3, APT, AP1..AP3).
//! * Subcode SC0/SC1 (fig. 68, table 40): SSYB 0..5 / 6..11 of the track with the same
//!   number as the DIF sequence; each SSYB = tape ID0, ID1, FFh (instead of ID parity),
//!   5 subcode data bytes (tape byte positions 2..9 of fig. 12, IDP replaced).
//! * VAUX VA0..VA2 (table 41): sync blocks 19, 20, 156 of the same track.
//! * Audio A0..A8 (table 42): sync blocks 2..10 of the same track, in order (the audio
//!   shuffle of clause 6 is applied before recording, the DIF carries tape order).
//! * Video V0..V134 (clause 11.4.2 rule, table 43, 7.4.6, 7.10): NOT the same track.
//!   DIF sequence p, block V(5k+q) carries compressed macro block CM i,j,k with
//!   (i, j) = ((p + [2,6,8,0,4][q]) mod n, [2,1,3,0,4][q]); CM i,j,k is recorded on track i
//!   in sync block 27j + k + 21. A video segment (5 CMs compressed together) is thus spread
//!   over five tracks on tape and gathered into one DIF sequence on the interface.
//!
//! Error signalling (no data invented):
//! * video: STA = 0111b ("error exists, not concealed", table 26) and the video error code
//!   1000000000000110b (7.9) at the start of all six DCT areas; remaining bits are filled
//!   with EOB codes (0110b) so that pass-3 overflow of other macro blocks in the segment
//!   terminates instead of decoding garbage. Optionally mid-grey DC instead of the error code.
//! * audio ([`AudioFill`]): by default samples -> 0 (silence) and the AAUX pack is copied
//!   from a surviving block in the same position (see [`AudioCarry`]), so every frame keeps
//!   its AAUX SOURCE pack and players / NLEs see a continuous audio track. Alternatively the
//!   strict form: AAUX pack -> NO INFO (FFh), samples -> audio error code 8000h (16 bit) or
//!   800h (12 bit nonlinear, 32k-2ch), 6.4.3; quantization taken from an AAUX SOURCE pack.
//!   TODO(audio recovery): silence is a stopgap. On PAL LP captures ~55% of audio blocks
//!   are lost (odd tracks far worse than even ones); better audio-sector recovery (and
//!   interpolation / concealment across the clause-6 shuffle) should replace most of it.
//! * VAUX: all FFh (NO INFO packs + reserved), 11.4.2.
//! * subcode: data -> NO INFO pack; the ID is rebuilt from sibling SSYBs where possible,
//!   otherwise Syb = 1111b ("no transmitting subcode ID").

use crate::format::System;
use crate::track::DecodedTrack;

/// Bytes per DIF block.
pub const DIF_BLOCK_BYTES: usize = 80;
/// DIF blocks per DIF sequence.
pub const BLOCKS_PER_SEQ: usize = 150;
/// Bytes per DIF sequence.
pub const SEQ_BYTES: usize = DIF_BLOCK_BYTES * BLOCKS_PER_SEQ;

/// Video error code (7.9): DC = 100000000b, mode/class = 000b, EOB = 0110b.
pub const VIDEO_ERROR_CODE: [u8; 2] = [0x80, 0x06];
/// STA = 0111b: error exists, not concealed (table 26).
pub const STA_ERROR: u8 = 0b0111;
/// Byte offsets and lengths of the DCT areas Y0..Y3, CR, CB inside a compressed macro block
/// (fig. 37; byte 0 = STA/QNO).
pub const CM_AREAS: [(usize, usize); 6] = [(1, 14), (15, 14), (29, 14), (43, 14), (57, 10), (67, 10)];

/// Number of DIF sequences (= tracks) per frame.
pub const fn seqs_per_frame(system: System) -> usize {
    match system {
        System::Sd525_60 => 10,
        System::Sd625_50 => 12,
    }
}

/// Bytes of one DIF frame (120000 / 144000).
pub const fn frame_bytes(system: System) -> usize {
    seqs_per_frame(system) * SEQ_BYTES
}

/// DIF block section type (SCT, table 36).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Section {
    Header = 0,
    Subcode = 1,
    Vaux = 2,
    Audio = 3,
    Video = 4,
}

impl Section {
    pub fn from_sct(sct: u8) -> Option<Self> {
        Some(match sct {
            0 => Section::Header,
            1 => Section::Subcode,
            2 => Section::Vaux,
            3 => Section::Audio,
            4 => Section::Video,
            _ => return None,
        })
    }
}

/// 3-byte DIF block ID (fig. 66):
/// * ID0 = SCT2..0 | RSV(1) | Seq3..0
/// * ID1 = Dseq3..0 | 0 (FSC in IEC 61883 / 50 Mb/s formats) | RSV RSV RSV (111b)
/// * ID2 = DBN7..0
///
/// `seq` is forced to 1111b for header and subcode blocks (11.4.1).
#[inline]
pub fn dif_id(sct: Section, seq: u8, dseq: u8, dbn: u8) -> [u8; 3] {
    let seq = if matches!(sct, Section::Header | Section::Subcode) { 0xF } else { seq & 0xF };
    [((sct as u8) << 5) | 0x10 | seq, ((dseq & 0xF) << 4) | 0x07, dbn]
}

/// Parsed DIF block ID.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DifId {
    pub sct: u8,
    pub seq: u8,
    pub dseq: u8,
    pub fsc: bool,
    pub dbn: u8,
}

pub fn parse_dif_id(b: &[u8]) -> DifId {
    DifId { sct: b[0] >> 5, seq: b[0] & 0xF, dseq: b[1] >> 4, fsc: b[1] & 0x08 != 0, dbn: b[2] }
}

/// Section and DIF block number of block `index` (0..150) of a DIF sequence (fig. 65).
pub const fn block_kind(index: usize) -> (Section, u8) {
    match index {
        0 => (Section::Header, 0),
        1 | 2 => (Section::Subcode, (index - 1) as u8),
        3..=5 => (Section::Vaux, (index - 3) as u8),
        _ => {
            let r = index - 6;
            let (k, m) = (r / 16, r % 16);
            if m == 0 { (Section::Audio, k as u8) } else { (Section::Video, (k * 15 + m - 1) as u8) }
        }
    }
}

/// Index (0..150) inside the DIF sequence of the block with this section / DBN.
pub const fn block_index(sct: Section, dbn: usize) -> usize {
    match sct {
        Section::Header => 0,
        Section::Subcode => 1 + dbn,
        Section::Vaux => 3 + dbn,
        Section::Audio => 6 + dbn * 16,
        Section::Video => 7 + (dbn / 15) * 16 + dbn % 15,
    }
}

const VIDEO_ROW_OFFSET: [usize; 5] = [2, 6, 8, 0, 4];
const VIDEO_COLUMN: [usize; 5] = [2, 1, 3, 0, 4];

/// Tape source of DIF video block `vblock` (0..135) of DIF sequence `dseq`:
/// returns (track number in frame, sync block number 21..=155).
#[inline]
pub const fn video_source(system: System, dseq: usize, vblock: usize) -> (usize, u8) {
    let n = seqs_per_frame(system);
    let (k, q) = (vblock / 5, vblock % 5);
    let track = (dseq + VIDEO_ROW_OFFSET[q]) % n;
    let syb = 27 * VIDEO_COLUMN[q] + k + 21;
    (track, syb as u8)
}

/// Inverse of [`video_source`]: (DIF sequence, video block) carrying track `track`, SB `syb`.
pub const fn video_dest(system: System, track: usize, syb: u8) -> (usize, usize) {
    let n = seqs_per_frame(system);
    let r = syb as usize - 21;
    let (j, k) = (r / 27, r % 27);
    let mut q = 0;
    while VIDEO_COLUMN[q] != j {
        q += 1;
    }
    let dseq = (track + n - VIDEO_ROW_OFFSET[q] % n) % n;
    (dseq, 5 * k + q)
}

/// What to put into video blocks whose data is lost.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum VideoFill {
    /// STA = 0111b + the standard video error code in every DCT block (decoders that
    /// ignore STA show DC = -256: dark / green blocks).
    #[default]
    ErrorCode,
    /// STA = 0111b, every DCT block DC = 0 (mid grey), EOB.
    Grey,
}

/// What to put into audio blocks whose data is lost.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum AudioFill {
    /// Samples 0 (silence) and the AAUX pack rebuilt from a surviving block in the same
    /// position, so demuxers that read the AAUX SOURCE pack of one fixed block (ffmpeg,
    /// MediaInfo: DIF seq 0, A3) still find an audio track in every frame.
    #[default]
    Silence,
    /// AAUX NO INFO + the standard audio error code (6.4.3). Strictly correct, but frames
    /// whose seq-0 AAUX SOURCE block was lost show no audio in most software.
    ErrorCode,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FrameOptions {
    pub video_fill: VideoFill,
    pub audio_fill: AudioFill,
}

/// AAUX packs remembered across frames, for [`AudioFill::Silence`].
///
/// Keyed by (frame half, DIF sequence parity, audio block): the pack layout repeats on
/// every other DIF sequence, and in 4-channel modes the two halves of a frame carry
/// different audio blocks (CH1 / CH2) with different SOURCE packs. Within a frame any
/// surviving sibling is used; across frames only SOURCE (50h) and SOURCE CONTROL (51h) are
/// carried, since REC DATE / REC TIME (52h / 53h) change and a stale copy would be wrong.
#[derive(Clone, Debug, Default)]
pub struct AudioCarry {
    packs: [[Option<[u8; 5]>; 9]; 4],
}

impl AudioCarry {
    fn group(p: usize, n: usize) -> usize {
        (p * 2 / n) * 2 + p % 2
    }

    /// True once an AAUX SOURCE pack (50h) has been seen.
    pub fn has_source(&self) -> bool {
        self.packs.iter().flatten().flatten().any(|p| p[0] == 0x50)
    }

    /// Back-fill an already assembled frame (built before any pack had been seen, e.g. the
    /// damaged start of a stream): every audio block with a NO INFO pack in a position for
    /// which a pack is now known gets that pack. Samples are left as they are.
    pub fn patch_frame(&self, system: System, frame: &mut [u8]) {
        let n = seqs_per_frame(system);
        for p in 0..n {
            let g = Self::group(p, n);
            for a in 0..9 {
                if let Some(pk) = self.packs[g][a] {
                    let o = p * SEQ_BYTES + block_index(Section::Audio, a) * DIF_BLOCK_BYTES + 3;
                    if frame[o] == 0xFF {
                        frame[o..o + 5].copy_from_slice(&pk);
                    }
                }
            }
        }
    }
}

/// Statistics of one assembled frame.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FrameReport {
    /// DIF sequences whose track was `None`.
    pub missing_tracks: usize,
    /// Video DIF blocks (of n*135) replaced by error blocks.
    pub bad_video: usize,
    /// Audio DIF blocks (of n*9) replaced by error samples.
    pub bad_audio: usize,
    /// VAUX DIF blocks (of n*3) replaced by NO INFO.
    pub bad_vaux: usize,
    /// Subcode sync blocks (of n*12) replaced by NO INFO.
    pub bad_subcode: usize,
    /// Subcode sync blocks whose ID could not be reconstructed (Syb = 1111b).
    pub subcode_id_unknown: usize,
    /// Values written to the header (3 bits each; 111b = no information).
    pub apt: u8,
    pub ap1: u8,
    pub ap2: u8,
    pub ap3: u8,
    /// Frame sequence number (majority of track seqs), if any track had one.
    pub seq: Option<u8>,
    /// AAUX SOURCE QU (0 = 16 bit linear, 1 = 12 bit nonlinear), if found.
    pub audio_quant: Option<u8>,
}

impl FrameReport {
    pub fn total_bad(&self) -> usize {
        self.bad_video + self.bad_audio + self.bad_vaux + self.bad_subcode
    }
}

/// Assemble one DIF frame with default options. See [`build_frame_with`].
pub fn build_frame(tracks: &[Option<&DecodedTrack>], system: System, out: &mut [u8]) -> FrameReport {
    build_frame_with(tracks, system, &FrameOptions::default(), out)
}

/// Assemble one DIF frame.
///
/// `tracks[i]` is the decoded track of DIF sequence i (track i of the frame); missing entries
/// (or a short slice) count as lost tracks. `out` must be exactly [`frame_bytes`] long.
pub fn build_frame_with(
    tracks: &[Option<&DecodedTrack>],
    system: System,
    opts: &FrameOptions,
    out: &mut [u8],
) -> FrameReport {
    build_frame_carry(tracks, system, opts, &mut AudioCarry::default(), out)
}

/// [`build_frame_with`], remembering AAUX packs across frames in `carry` (use one
/// `AudioCarry` per output stream) so frames whose every copy of a pack was lost still get it.
pub fn build_frame_carry(
    tracks: &[Option<&DecodedTrack>],
    system: System,
    opts: &FrameOptions,
    carry: &mut AudioCarry,
    out: &mut [u8],
) -> FrameReport {
    let n = seqs_per_frame(system);
    assert_eq!(out.len(), frame_bytes(system), "DIF frame buffer size");
    let track = |i: usize| -> Option<&DecodedTrack> { tracks.get(i).copied().flatten() };

    let mut rep = FrameReport::default();
    rep.missing_tracks = (0..n).filter(|&i| track(i).is_none()).count();

    // ---- frame-wide values (majority votes) ----
    let mut seq_votes = [0u16; 16];
    let mut apt_v = [0u16; 8];
    let mut ap1_v = [0u16; 8];
    let mut ap2_v = [0u16; 8];
    let mut ap3_v = [0u16; 8];
    let mut quant: Option<u8> = None;
    for t in (0..n).filter_map(track) {
        if let Some(s) = t.seq {
            seq_votes[(s & 15) as usize] += 1;
        }
        // AP1: ID0 bits 7..5 of audio parity sync blocks 11..15 (fig. 8)
        for r in 9..t.audio.rows.min(t.audio.id.len()).min(t.audio.status.len()) {
            if t.audio.status[r] != crate::track::RowStatus::Missing {
                ap1_v[(t.audio.id[r][0] >> 5) as usize] += 1;
            }
        }
        // AP2: ID0 bits 7..5 of video parity sync blocks 157..167 (fig. 11)
        for r in 138..t.video.rows.min(t.video.id.len()).min(t.video.status.len()) {
            if t.video.status[r] != crate::track::RowStatus::Missing {
                ap2_v[(t.video.id[r][0] >> 5) as usize] += 1;
            }
        }
        // AP3: SSYB 0 and 6, APT: SSYB 11 (ID0 bits 6..4, fig. 13)
        for (j, sb) in t.subcode.iter().enumerate() {
            if let Some(sb) = sb {
                let v = ((sb[0] >> 4) & 7) as usize;
                match j {
                    0 | 6 => ap3_v[v] += 1,
                    11 => apt_v[v] += 1,
                    _ => {}
                }
            }
        }
        if quant.is_none() {
            quant = aaux_quant(t);
        }
    }
    let vote = |v: &[u16]| -> Option<usize> {
        let (i, &c) = v.iter().enumerate().max_by_key(|&(i, &c)| (c, usize::MAX - i))?;
        (c > 0).then_some(i)
    };
    rep.seq = vote(&seq_votes).map(|s| s as u8);
    // Consumer DV default 000b when nothing was read (11.4.2: "no information" would be 111b,
    // but 000b is what every consumer recording uses and decoders key on it).
    rep.apt = vote(&apt_v).unwrap_or(0) as u8;
    rep.ap1 = vote(&ap1_v).unwrap_or(0) as u8;
    rep.ap2 = vote(&ap2_v).unwrap_or(0) as u8;
    rep.ap3 = vote(&ap3_v).unwrap_or(0) as u8;
    rep.audio_quant = quant;
    let frame_seq = rep.seq.unwrap_or(0xF);
    let dsf: u8 = if n == 12 { 1 } else { 0 };

    // AAUX packs of this frame's surviving audio blocks; cross-frame carry keeps 50h/51h only.
    let mut frame_packs: [[Option<[u8; 5]>; 9]; 4] = [[None; 9]; 4];
    if opts.audio_fill == AudioFill::Silence {
        for p in 0..n {
            let g = AudioCarry::group(p, n);
            for a in 0..9 {
                if let Some(row) = track(p).and_then(|t| good_row(&t.audio, a)) {
                    if row[0] != 0xFF && frame_packs[g][a].is_none() {
                        let pk: [u8; 5] = row[..5].try_into().unwrap();
                        frame_packs[g][a] = Some(pk);
                        if matches!(pk[0], 0x50 | 0x51) {
                            carry.packs[g][a] = Some(pk);
                        }
                    }
                }
            }
        }
        for g in 0..4 {
            for a in 0..9 {
                let c = carry.packs[g][a];
                if frame_packs[g][a].is_none() && c.is_some() {
                    frame_packs[g][a] = c;
                }
            }
        }
    }

    for p in 0..n {
        let seqbuf = &mut out[p * SEQ_BYTES..(p + 1) * SEQ_BYTES];
        let t = track(p);
        let tseq = t.and_then(|t| t.seq).unwrap_or(frame_seq);

        // ---- H0 (fig. 67) ----
        {
            let b = &mut seqbuf[0..80];
            b[..3].copy_from_slice(&dif_id(Section::Header, 0xF, p as u8, 0));
            b[3] = (dsf << 7) | 0x3F; // DSF, 0, RSV×6
            b[4] = 0xF0 | 0x08 | rep.apt; // DFTIA = 1111b (no ITI info), RSV, APT
            b[5] = 0x78 | rep.ap1; // TF1 = 0, RSV×4, AP1
            b[6] = 0x78 | rep.ap2; // TF2
            b[7] = 0x78 | rep.ap3; // TF3
            b[8..].fill(0xFF);
        }

        // ---- SC0, SC1 (fig. 68, table 40) ----
        for d in 0..2usize {
            let b = &mut seqbuf[(1 + d) * 80..(2 + d) * 80];
            b[..3].copy_from_slice(&dif_id(Section::Subcode, 0xF, p as u8, d as u8));
            for s in 0..6 {
                let j = d * 6 + s;
                let o = 3 + s * 8;
                let ssyb = &mut b[o..o + 8];
                match t.and_then(|t| t.subcode[j]) {
                    Some(sb) => {
                        ssyb[0] = sb[0];
                        ssyb[1] = sb[1];
                        ssyb[2] = 0xFF;
                        ssyb[3..8].copy_from_slice(&sb[2..7]);
                    }
                    None => {
                        rep.bad_subcode += 1;
                        let (id0, id1) = rebuild_ssyb_id(t, j, p, n, &rep);
                        if id1 & 0x0F == 0x0F {
                            rep.subcode_id_unknown += 1;
                        }
                        ssyb[0] = id0;
                        ssyb[1] = id1;
                        ssyb[2..8].fill(0xFF);
                    }
                }
            }
            b[51..].fill(0xFF);
        }

        // ---- VA0..VA2 (fig. 69, table 41): SB 19, 20, 156 ----
        for (d, syb) in [19usize, 20, 156].into_iter().enumerate() {
            let b = &mut seqbuf[(3 + d) * 80..(4 + d) * 80];
            b[..3].copy_from_slice(&dif_id(Section::Vaux, tseq, p as u8, d as u8));
            match t.and_then(|t| good_row(&t.video, syb - 19)) {
                Some(row) => b[3..].copy_from_slice(&row[..77]),
                None => {
                    rep.bad_vaux += 1;
                    b[3..].fill(0xFF);
                }
            }
        }

        // ---- A0..A8 (fig. 70, table 42): SB 2..10 ----
        let q12 = t.and_then(aaux_quant).or(quant) == Some(1);
        for a in 0..9usize {
            let idx = block_index(Section::Audio, a);
            let b = &mut seqbuf[idx * 80..idx * 80 + 80];
            b[..3].copy_from_slice(&dif_id(Section::Audio, tseq, p as u8, a as u8));
            match t.and_then(|t| good_row(&t.audio, a)) {
                Some(row) => b[3..].copy_from_slice(&row[..77]),
                None => {
                    rep.bad_audio += 1;
                    match opts.audio_fill {
                        AudioFill::ErrorCode => fill_audio_error(&mut b[3..], q12),
                        AudioFill::Silence => {
                            // TODO(audio recovery): conceal from neighbouring samples instead.
                            b[3..8].copy_from_slice(&frame_packs[AudioCarry::group(p, n)][a].unwrap_or([0xFF; 5]));
                            b[8..].fill(0); // 0 = silence for 16-bit linear and 12-bit nonlinear
                        }
                    }
                }
            }
        }

        // ---- V0..V134 (fig. 71, table 43) ----
        for v in 0..135usize {
            let idx = block_index(Section::Video, v);
            let (ti, syb) = video_source(system, p, v);
            let src = track(ti);
            let vseq = src.and_then(|t| t.seq).unwrap_or(frame_seq);
            let b = &mut seqbuf[idx * 80..idx * 80 + 80];
            b[..3].copy_from_slice(&dif_id(Section::Video, vseq, p as u8, v as u8));
            match src.and_then(|t| good_row(&t.video, syb as usize - 19)) {
                Some(row) => b[3..].copy_from_slice(&row[..77]),
                None => {
                    rep.bad_video += 1;
                    fill_video_error(&mut b[3..], opts.video_fill);
                }
            }
        }
    }
    rep
}

#[inline]
fn good_row(s: &crate::track::Sector, i: usize) -> Option<&[u8; 85]> {
    match (s.status.get(i), s.data.get(i)) {
        (Some(st), Some(row)) if st.good() => Some(row),
        _ => None,
    }
}

/// QU of the first AAUX SOURCE pack (50h) found in the good audio rows of `t`.
fn aaux_quant(t: &DecodedTrack) -> Option<u8> {
    (0..9).find_map(|r| good_row(&t.audio, r).filter(|row| row[0] == 0x50).map(|row| row[4] & 7))
}

/// Fill a 77-byte audio DIF payload with NO INFO AAUX and audio error samples (6.4.3).
pub fn fill_audio_error(payload: &mut [u8], twelve_bit: bool) {
    payload[..5].fill(0xFF);
    if twelve_bit {
        // pairs of 12-bit samples Y, Z -> Y[11:4], Z[11:4], Y[3:0]Z[3:0] (fig. 18)
        for c in payload[5..77].chunks_exact_mut(3) {
            c.copy_from_slice(&[0x80, 0x80, 0x00]);
        }
    } else {
        for c in payload[5..77].chunks_exact_mut(2) {
            c.copy_from_slice(&[0x80, 0x00]);
        }
    }
}

/// Fill a 77-byte video DIF payload (compressed macro block) for a lost block.
pub fn fill_video_error(payload: &mut [u8], fill: VideoFill) {
    let code = match fill {
        VideoFill::ErrorCode => VIDEO_ERROR_CODE,
        VideoFill::Grey => [0x00, 0x06],
    };
    write_cm(payload, STA_ERROR, 0, code);
}

/// Write a compressed macro block whose six DCT blocks each consist of the 16-bit `dc_word`
/// (DC, mode, class, EOB) followed by EOB padding.
pub fn write_cm(payload: &mut [u8], sta: u8, qno: u8, dc_word: [u8; 2]) {
    payload[0] = (sta << 4) | (qno & 0xF);
    for (o, l) in CM_AREAS {
        payload[o..o + 2].copy_from_slice(&dc_word);
        payload[o + 2..o + l].fill(0x66);
    }
}

/// Rebuild the ID of lost subcode sync block `j` of track `p` (fig. 13 / fig. 42):
/// ID0 = FR | AP3 (SSYB 0,6) / TAG (1..5, 7..10) / APT (11) | ABST/BF nibble,
/// ID1 = ABST/BF nibble | Syb. The ABST/BF bytes repeat with period 3 (SSYB 3m..3m+2 carry
/// one copy of BF + 23-bit ABST), TAG bits are equal across the frame.
fn rebuild_ssyb_id(t: Option<&DecodedTrack>, j: usize, p: usize, n: usize, rep: &FrameReport) -> (u8, u8) {
    let fr: u8 = if p < n / 2 { 0x80 } else { 0x00 };
    let sib = |pred: &dyn Fn(usize) -> bool| -> Option<[u8; 7]> {
        let t = t?;
        (0..12).filter(|&k| k != j && pred(k)).find_map(|k| t.subcode[k])
    };
    let mid = match j {
        0 | 6 => rep.ap3,
        11 => rep.apt,
        _ => sib(&|k| !matches!(k, 0 | 6 | 11)).map(|s| (s[0] >> 4) & 7).unwrap_or(7),
    };
    let fr = sib(&|_| true).map(|s| s[0] & 0x80).unwrap_or(fr);
    match sib(&|k| k % 3 == j % 3) {
        Some(s) => (fr | (mid << 4) | (s[0] & 0x0F), (s[1] & 0xF0) | j as u8),
        None => (fr | (mid << 4) | 0x0F, 0xFF),
    }
}

/// Split a DIF frame back into per-track tape data (inverse of [`build_frame`]): useful as a
/// test-vector generator. Rows are marked `Clean`; inner/outer parity bytes are left zero;
/// sync-block IDs carry seq / track pair (and AP1/AP2 = 000b on parity rows).
pub fn frame_to_tracks(frame: &[u8], system: System) -> Vec<DecodedTrack> {
    use crate::track::RowStatus;
    let n = seqs_per_frame(system);
    assert_eq!(frame.len(), frame_bytes(system));
    let mut tracks: Vec<DecodedTrack> = (0..n).map(|_| DecodedTrack::new()).collect();
    for p in 0..n {
        let sq = &frame[p * SEQ_BYTES..(p + 1) * SEQ_BYTES];
        let blk = |i: usize| &sq[i * 80..i * 80 + 80];
        let seq = parse_dif_id(blk(3)).seq;
        {
            let t = &mut tracks[p];
            t.seq = (seq != 0xF).then_some(seq);
            t.track_pair = Some((p / 2) as u8);
            let id0 = |s: u8| (s << 4) | (p as u8 / 2);
            for r in 0..t.audio.rows {
                t.audio.id[r] = [if r < 9 { id0(seq) } else { p as u8 / 2 }, 2 + r as u8];
            }
            for r in 0..t.video.rows {
                t.video.id[r] = [if r < 138 { id0(seq) } else { p as u8 / 2 }, 19 + r as u8];
            }
            for d in 0..2 {
                let b = blk(1 + d);
                for s in 0..6 {
                    let o = 3 + s * 8;
                    let mut sb = [0u8; 7];
                    sb[0] = b[o];
                    sb[1] = b[o + 1];
                    sb[2..].copy_from_slice(&b[o + 3..o + 8]);
                    t.subcode[d * 6 + s] = Some(sb);
                }
            }
            for (d, syb) in [19usize, 20, 156].into_iter().enumerate() {
                t.video.data[syb - 19][..77].copy_from_slice(&blk(3 + d)[3..]);
            }
            for a in 0..9 {
                t.audio.data[a][..77].copy_from_slice(&blk(block_index(Section::Audio, a))[3..]);
            }
            t.audio.status.fill(RowStatus::Clean);
            t.video.status.fill(RowStatus::Clean);
        }
        for v in 0..135 {
            let (ti, syb) = video_source(system, p, v);
            tracks[ti].video.data[syb as usize - 19][..77]
                .copy_from_slice(&blk(block_index(Section::Video, v))[3..]);
        }
    }
    tracks
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::track::RowStatus;

    fn synth_track(i: usize, seq: u8) -> DecodedTrack {
        let mut t = DecodedTrack::new();
        t.seq = Some(seq);
        t.track_pair = Some((i / 2) as u8);
        for r in 0..t.audio.rows {
            t.audio.data[r] = [0u8; 85];
            t.audio.data[r][0] = 0xA0 | r as u8; // marker: AAUX byte = A<row>
            t.audio.data[r][1] = i as u8;
            t.audio.data[r][76] = 0x5A;
            t.audio.id[r] = [(if r < 9 { seq << 4 } else { 0 }) | (i / 2) as u8, 2 + r as u8];
            t.audio.status[r] = RowStatus::Clean;
        }
        for r in 0..t.video.rows {
            let syb = 19 + r;
            t.video.data[r] = [0u8; 85];
            t.video.data[r][0] = (syb >> 8) as u8;
            t.video.data[r][1] = syb as u8;
            t.video.data[r][2] = i as u8;
            t.video.data[r][76] = 0xC3;
            t.video.id[r] = [(if r < 138 { seq << 4 } else { 0 }) | (i / 2) as u8, syb as u8];
            t.video.status[r] = RowStatus::Clean;
        }
        let fr = if i < 5 { 0x80 } else { 0 };
        for j in 0..12 {
            let mid = if matches!(j, 0 | 6 | 11) { 0 } else { 0x70 };
            t.subcode[j] = Some([fr | mid | 0x3, 0x90 | j as u8, 0x13, j as u8, i as u8, 0x44, 0x55]);
        }
        t
    }

    #[test]
    fn id_layout() {
        assert_eq!(dif_id(Section::Header, 3, 0, 0), [0x1F, 0x07, 0x00]);
        assert_eq!(dif_id(Section::Subcode, 3, 0, 1), [0x3F, 0x07, 0x01]);
        assert_eq!(dif_id(Section::Vaux, 4, 1, 2), [0x54, 0x17, 0x02]);
        assert_eq!(dif_id(Section::Audio, 0, 9, 8), [0x70, 0x97, 0x08]);
        assert_eq!(dif_id(Section::Video, 0xF, 11, 134), [0x9F, 0xB7, 134]);
        for i in 0..150 {
            let (s, d) = block_kind(i);
            assert_eq!(block_index(s, d as usize), i);
        }
    }

    #[test]
    fn video_mapping_matches_table_43() {
        let s = System::Sd525_60;
        // DIF seq 0: V0 = CM 2,2,0  V1 = CM 6,1,0  V2 = CM 8,3,0  V3 = CM 0,0,0  V4 = CM 4,4,0
        let cm = |i: usize, j: usize, k: usize| (i, (27 * j + k + 21) as u8);
        assert_eq!(video_source(s, 0, 0), cm(2, 2, 0));
        assert_eq!(video_source(s, 0, 1), cm(6, 1, 0));
        assert_eq!(video_source(s, 0, 2), cm(8, 3, 0));
        assert_eq!(video_source(s, 0, 3), cm(0, 0, 0));
        assert_eq!(video_source(s, 0, 4), cm(4, 4, 0));
        assert_eq!(video_source(s, 0, 133), cm(0, 0, 26));
        assert_eq!(video_source(s, 1, 2), cm(9, 3, 0));
        assert_eq!(video_source(s, 9, 0), cm(1, 2, 0));
        assert_eq!(video_source(s, 9, 3), cm(9, 0, 0));
        assert_eq!(video_source(s, 9, 134), cm(3, 4, 26));
        // bijection, both systems
        for sys in [System::Sd525_60, System::Sd625_50] {
            let n = seqs_per_frame(sys);
            let mut seen = vec![false; n * 135];
            for p in 0..n {
                for v in 0..135 {
                    let (t, syb) = video_source(sys, p, v);
                    assert!((21..=155).contains(&syb));
                    assert_eq!(video_dest(sys, t, syb), (p, v));
                    let k = t * 135 + syb as usize - 21;
                    assert!(!seen[k]);
                    seen[k] = true;
                }
            }
        }
    }

    #[test]
    fn full_frame_525() {
        let sys = System::Sd525_60;
        let tr: Vec<DecodedTrack> = (0..10).map(|i| synth_track(i, 4)).collect();
        let refs: Vec<Option<&DecodedTrack>> = tr.iter().map(Some).collect();
        let mut out = vec![0u8; frame_bytes(sys)];
        let rep = build_frame(&refs, sys, &mut out);
        assert_eq!(rep.total_bad(), 0);
        assert_eq!(rep.missing_tracks, 0);
        assert_eq!(rep.seq, Some(4));
        assert_eq!((rep.apt, rep.ap1, rep.ap2, rep.ap3), (0, 0, 0, 0));
        for p in 0..10 {
            let sq = &out[p * SEQ_BYTES..][..SEQ_BYTES];
            for i in 0..150 {
                let b = &sq[i * 80..i * 80 + 80];
                let id = parse_dif_id(b);
                let (s, dbn) = block_kind(i);
                assert_eq!(id.sct, s as u8);
                assert_eq!(id.dbn, dbn);
                assert_eq!(id.dseq, p as u8);
                assert!(!id.fsc);
                assert_eq!(b[1] & 7, 7);
                assert_eq!(b[0] & 0x10, 0x10);
                assert_eq!(id.seq, if (s as u8) < 2 { 0xF } else { 4 });
                match s {
                    Section::Header => assert_eq!(&b[3..8], &[0x3F, 0xF8, 0x78, 0x78, 0x78]),
                    Section::Subcode => {
                        for k in 0..6 {
                            let j = dbn as usize * 6 + k;
                            let ss = &b[3 + k * 8..11 + k * 8];
                            assert_eq!(ss[1], 0x90 | j as u8);
                            assert_eq!(ss[2], 0xFF);
                            assert_eq!(&ss[3..6], &[0x13, j as u8, p as u8]);
                        }
                        assert!(b[51..].iter().all(|&x| x == 0xFF));
                    }
                    Section::Vaux => {
                        let syb = [19u16, 20, 156][dbn as usize];
                        assert_eq!(&b[3..6], &[(syb >> 8) as u8, syb as u8, p as u8]);
                    }
                    Section::Audio => {
                        assert_eq!(&b[3..5], &[0xA0 | dbn, p as u8]);
                        assert_eq!(b[79], 0x5A);
                    }
                    Section::Video => {
                        let (t, syb) = video_source(sys, p, dbn as usize);
                        assert_eq!(&b[3..6], &[0, syb, t as u8]);
                        assert_eq!(b[79], 0xC3);
                    }
                }
            }
        }
        // round trip through the inverse mapping
        let back = frame_to_tracks(&out, sys);
        let refs2: Vec<Option<&DecodedTrack>> = back.iter().map(Some).collect();
        let mut out2 = vec![0u8; frame_bytes(sys)];
        build_frame(&refs2, sys, &mut out2);
        assert!(out == out2);
    }

    #[test]
    fn missing_track_and_bad_rows_625() {
        let sys = System::Sd625_50;
        let mut tr: Vec<DecodedTrack> = (0..12).map(|i| synth_track(i, 2)).collect();
        // track 1: one bad audio row with a 12-bit AAUX source pack elsewhere, bad VAUX, lost SSYB
        tr[1].audio.data[3][0] = 0x50;
        tr[1].audio.data[3][4] = 0x01; // QU = 12 bit
        tr[1].audio.status[5] = RowStatus::Failed;
        tr[1].video.status[1] = RowStatus::Missing; // SB 20 = VA1
        tr[1].subcode[4] = None;
        tr[1].video.status[21 - 19] = RowStatus::Failed; // CM 1,0,0
        let mut refs: Vec<Option<&DecodedTrack>> = tr.iter().map(Some).collect();
        refs[7] = None;
        let mut out = vec![0u8; frame_bytes(sys)];
        let strict = FrameOptions { audio_fill: AudioFill::ErrorCode, ..Default::default() };
        let rep = build_frame_with(&refs, sys, &strict, &mut out);
        assert_eq!(rep.missing_tracks, 1);
        assert_eq!(rep.bad_video, 135 + 1);
        assert_eq!(rep.bad_audio, 9 + 1);
        assert_eq!(rep.bad_vaux, 3 + 1);
        assert_eq!(rep.bad_subcode, 12 + 1);
        assert_eq!(rep.audio_quant, Some(1));
        assert_eq!(out[3] & 0x80, 0x80); // DSF = 1

        let blk = |p: usize, i: usize| &out[p * SEQ_BYTES + i * 80..][..80];
        // missing track 7: its own audio/VAUX/subcode are error-filled, seq from frame
        let a = blk(7, block_index(Section::Audio, 0));
        assert_eq!(parse_dif_id(a).seq, 2);
        assert!(a[3..8].iter().all(|&x| x == 0xFF));
        assert_eq!(&a[8..11], &[0x80, 0x80, 0x00]); // 12-bit error code pair
        assert!(blk(7, 3)[3..].iter().all(|&x| x == 0xFF));
        let sc = blk(7, 1);
        assert_eq!(sc[3] & 0x80, 0); // FR = 0: second half of the frame
        assert_eq!(sc[4], 0xFF); // no subcode ID available
        // video from track 7 appears in DIF seqs 7, 1, 11, 9, 3 (offsets 0, 6, 8, 2, 4)
        let (p, v) = video_dest(sys, 7, 21);
        assert_eq!(p, 7);
        let vb = blk(p, block_index(Section::Video, v));
        assert_eq!(vb[3] >> 4, STA_ERROR);
        assert_eq!(&vb[4..6], &VIDEO_ERROR_CODE);
        assert_eq!(&vb[18..20], &VIDEO_ERROR_CODE);
        assert_eq!(vb[6], 0x66);
        // seq 7 still has good video from other tracks
        let (t0, syb0) = video_source(sys, 7, 0);
        assert_ne!(t0, 7);
        assert_eq!(blk(7, 7)[4], syb0);
        // track 1 failures
        let a = blk(1, block_index(Section::Audio, 5));
        assert_eq!(&a[8..11], &[0x80, 0x80, 0x00]);
        assert!(blk(1, 4)[3..].iter().all(|&x| x == 0xFF)); // VA1
        let (p, v) = video_dest(sys, 1, 21);
        assert_eq!(blk(p, block_index(Section::Video, v))[3], 0x70);
        // rebuilt SSYB 4 ID from siblings
        let ss = &blk(1, 1)[3 + 4 * 8..][..8];
        assert_eq!(ss[0], 0x80 | 0x70 | 0x3);
        assert_eq!(ss[1], 0x94);
        assert!(ss[2..].iter().all(|&x| x == 0xFF));
    }

    #[test]
    fn no_tracks_at_all() {
        let sys = System::Sd525_60;
        let mut out = vec![0u8; frame_bytes(sys)];
        let rep = build_frame(&[], sys, &mut out);
        assert_eq!(rep.missing_tracks, 10);
        assert_eq!(rep.bad_video, 1350);
        assert_eq!(rep.seq, None);
        assert_eq!(parse_dif_id(&out[7 * 80..]).seq, 0xF);
        // default: silence, NO INFO pack when nothing is known
        assert_eq!(&out[6 * 80 + 3..6 * 80 + 12], &[0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0]);
        // strict: 16-bit error code when quantization unknown
        let strict = FrameOptions { audio_fill: AudioFill::ErrorCode, ..Default::default() };
        build_frame_with(&[], sys, &strict, &mut out);
        assert_eq!(&out[6 * 80 + 8..6 * 80 + 12], &[0x80, 0x00, 0x80, 0x00]);
    }

    #[test]
    fn silence_fill_rebuilds_aaux() {
        let sys = System::Sd625_50;
        let n = 12;
        let mut tr: Vec<DecodedTrack> = (0..n).map(|i| synth_track(i, 2)).collect();
        for t in tr.iter_mut() {
            t.audio.data[3][..5].copy_from_slice(&[0x50, 0xD7, 0x00, 0xE0, 0xC0]);
            t.audio.data[4][..5].copy_from_slice(&[0x53, 1, 2, 3, 4]);
        }
        let blk = |o: &[u8], p: usize, a: usize| o[p * SEQ_BYTES + block_index(Section::Audio, a) * 80..][..80].to_vec();
        let mut carry = AudioCarry::default();
        let mut out = vec![0u8; frame_bytes(sys)];
        let opts = FrameOptions::default();

        // frame 1: seq 0 A3 lost, sibling seq 2 survives -> pack copied, samples silent
        tr[0].audio.status[3] = RowStatus::Failed;
        tr[0].audio.status[4] = RowStatus::Failed;
        let refs: Vec<Option<&DecodedTrack>> = tr.iter().map(Some).collect();
        let rep = build_frame_carry(&refs, sys, &opts, &mut carry, &mut out);
        assert_eq!(rep.bad_audio, 2);
        let a = blk(&out, 0, 3);
        assert_eq!(&a[3..8], &[0x50, 0xD7, 0x00, 0xE0, 0xC0]);
        assert!(a[8..].iter().all(|&x| x == 0));
        assert_eq!(blk(&out, 0, 4)[3], 0x53);

        // frame 2: every even seq in the first half lost A3/A4 -> 50h carried, 53h not
        for p in (0..n / 2).step_by(2) {
            tr[p].audio.status[3] = RowStatus::Failed;
            tr[p].audio.status[4] = RowStatus::Failed;
        }
        let refs: Vec<Option<&DecodedTrack>> = tr.iter().map(Some).collect();
        build_frame_carry(&refs, sys, &opts, &mut carry, &mut out);
        assert_eq!(&blk(&out, 0, 3)[3..8], &[0x50, 0xD7, 0x00, 0xE0, 0xC0]);
        assert_eq!(blk(&out, 4, 4)[3], 0xFF);
    }
}
