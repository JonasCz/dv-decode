//! Synthetic HD2 recorder: packs PES / AUX data into sync blocks, interleaves them into
//! ECC units and adds the outer and inner parity. Used for round-trip tests (and as a
//! reference for the layout); it is not a real-time tape writer.
//!
//! Every ECC unit starts with an AUX-SYS sync block holding a placeholder ECCTB pack
//! (keyword 50h) at track 0, SB 18, as required by §8.3.8.

use super::ecc_unit::{DATA_SBS, Hd2TrackIn, SB_AREA, SBS_PER_TRACK, PARITY_SBS, UNIT_DATA_SBS, encode_unit};
use super::pack::{SbKind, kw};

/// One Pack-Unit: AUX-A, Pack-A (PES-A packets), AUX-V, Pack-V (PES-V packets).
#[derive(Clone, Debug, Default)]
pub struct PackUnit {
    /// AUX-A pack bytes (audio frame pack + optional packs).
    pub aux_a: Vec<u8>,
    pub pes_a: Vec<Vec<u8>>,
    /// AUX-V pack bytes (video frame pack + optional packs).
    pub aux_v: Vec<u8>,
    pub pes_v: Vec<Vec<u8>>,
}

/// Tape position (in tracks) of data-SB slot `slot` (same model as the demux).
pub fn slot_time(slot: u64) -> f64 {
    let track = slot / DATA_SBS as u64;
    let d = slot % DATA_SBS as u64;
    track as f64 + ((PARITY_SBS as u64 + d) as f64 + 0.5) / SBS_PER_TRACK as f64
}

/// First data-SB slot at or after tape position `tracks`.
pub fn time_slot(tracks: f64) -> u64 {
    if tracks <= 0.0 {
        return 0;
    }
    let track = tracks.floor();
    let frac = tracks - track;
    let d = ((frac * SBS_PER_TRACK as f64 - 0.5 - PARITY_SBS as f64).ceil()).max(0.0) as u64;
    track as u64 * DATA_SBS as u64 + d.min(DATA_SBS as u64)
}

/// Builds ECC units from a logical sync-block sequence.
pub struct Hd2Encoder {
    cc: [u8; 4],
    sbs: Vec<[u8; SB_AREA]>,
    units_done: u64,
    first_unit: u32,
    ftyp: u8,
    owp: u8,
    dcf_next: bool,
    out: Vec<Hd2TrackIn>,
}

impl Hd2Encoder {
    /// `first_abst` is the ABST of track 0 of the first unit (must be a multiple of 16).
    pub fn new(first_abst: u32) -> Self {
        assert_eq!(first_abst % 16, 0);
        Hd2Encoder {
            cc: [0; 4],
            sbs: Vec::with_capacity(UNIT_DATA_SBS),
            units_done: 0,
            first_unit: first_abst / 16,
            ftyp: 0,
            owp: 0,
            dcf_next: false,
            out: Vec::new(),
        }
    }

    /// Absolute data-SB slot of the next SB to be written (slot 0 = first unit, track 0, SB 18).
    pub fn slot(&self) -> u64 {
        self.units_done * UNIT_DATA_SBS as u64 + self.sbs.len() as u64 + (self.sbs.is_empty() as u64)
    }

    /// Set the DCF (discontinuity) flag in the next unit's ECCTB sync block.
    pub fn set_discontinuity(&mut self) {
        self.dcf_next = true;
    }

    fn push_sb(&mut self, sb: [u8; SB_AREA]) {
        if self.sbs.is_empty() {
            let unit_id = self.first_unit + self.units_done as u32;
            let mut e = [0u8; SB_AREA];
            e[0] = SbKind::Aux { sbsc: false, cc: 0 }.header();
            let n = 40usize;
            e[1] = n as u8 | if self.dcf_next { 0x80 } else { 0 };
            self.dcf_next = false;
            e[2] = kw::ECCTB;
            e[3] = (n - 2) as u8;
            let abst = unit_id.wrapping_mul(16);
            e[4] = abst as u8;
            e[5] = (abst >> 8) as u8;
            e[6] = (abst >> 16) as u8;
            self.sbs.push(e);
        }
        self.sbs.push(sb);
        if self.sbs.len() == UNIT_DATA_SBS {
            self.finish_unit();
        }
    }

    fn finish_unit(&mut self) {
        let unit_id = self.first_unit + self.units_done as u32;
        let tracks = encode_unit(&self.sbs, unit_id, self.ftyp, self.owp);
        self.out.extend(tracks);
        self.sbs.clear();
        self.units_done += 1;
    }

    pub fn push_null(&mut self) {
        self.push_sb([0u8; SB_AREA]);
    }

    /// Pad with null sync blocks until the next SB is data slot `slot` (no-op if already past).
    pub fn pad_to_slot(&mut self, slot: u64) {
        while self.slot() < slot {
            self.push_null();
        }
    }

    /// Write one PES (video or audio) into consecutive sync blocks.
    pub fn push_pes(&mut self, video: bool, pes: &[u8]) {
        assert!(!pes.is_empty());
        let idx = if video { 3 } else { 2 };
        let mut rest = pes;
        while !rest.is_empty() {
            let n = rest.len().min(95);
            let partial = n < 95;
            let cc = self.cc[idx];
            self.cc[idx] = (cc + 1) & 15;
            let mut sb = [0u8; SB_AREA];
            sb[0] = if video { SbKind::PesV { partial, cc } } else { SbKind::PesA { partial, cc } }.header();
            if partial {
                sb[1] = n as u8;
                sb[2..2 + n].copy_from_slice(&rest[..n]);
            } else {
                sb[1..96].copy_from_slice(&rest[..95]);
            }
            rest = &rest[n..];
            self.push_sb(sb);
        }
    }

    /// Write AUX pack bytes into AUX sync blocks (94 bytes each).
    pub fn push_aux(&mut self, audio: bool, packs: &[u8]) {
        let idx = if audio { 0 } else { 1 };
        for chunk in packs.chunks(94) {
            let cc = self.cc[idx];
            self.cc[idx] = (cc + 1) & 15;
            let mut sb = [0u8; SB_AREA];
            sb[0] = SbKind::Aux { sbsc: false, cc }.header();
            sb[1] = chunk.len() as u8;
            sb[2..2 + chunk.len()].copy_from_slice(chunk);
            self.push_sb(sb);
        }
    }

    /// Record a Pack-Unit: AUX-A, PES-As, AUX-V, PES-Vs.
    pub fn push_pack_unit(&mut self, pu: &PackUnit) {
        if !pu.aux_a.is_empty() {
            self.push_aux(true, &pu.aux_a);
        }
        for p in &pu.pes_a {
            self.push_pes(false, p);
        }
        if !pu.aux_v.is_empty() {
            self.push_aux(false, &pu.aux_v);
        }
        for p in &pu.pes_v {
            self.push_pes(true, p);
        }
    }

    /// Tracks of the units completed so far (16 per unit, in order).
    pub fn take_tracks(&mut self) -> Vec<Hd2TrackIn> {
        std::mem::take(&mut self.out)
    }

    /// Pad the current unit with null SBs and return all remaining tracks.
    pub fn finish(&mut self) -> Vec<Hd2TrackIn> {
        if !self.sbs.is_empty() {
            while !self.sbs.is_empty() {
                self.push_null();
            }
        }
        self.take_tracks()
    }
}
