//! HDV (IEC 61834-11) HD2 mode payload layer: from inner-corrected main sync-block rows
//! to a playable MPEG-2 transport stream (`.m2t`). Pure software, no RF involved.
//!
//! ```text
//! Hd2TrackIn (139 rows, good flags)
//!   -> EccUnitAssembler   16 tracks -> outer RS(139,121) with erasures -> EccUnit (16 x 121 SBs)
//!   -> Hd2Demux           SB headers, CC checks, PES-V / PES-A / AUX-A / AUX-V reassembly
//!   -> TsMux              TS packets, PCR from tape position, PAT/PMT/SIT/DIT
//! ```
//!
//! [`Hd2Pipeline`] wires the three stages together. See `docs/hdv-payload.md`.

use crate::format::System;

pub mod demux;
pub mod ecc_unit;
pub mod encoder;
pub mod pack;
pub mod tsmux;
pub mod tsparse;

#[cfg(test)]
mod tests;

pub use demux::{DemuxStats, Hd2Demux, Hd2Event, PesUnit, StreamKind};
pub use ecc_unit::{EccStats, EccUnit, EccUnitAssembler, Hd2TrackIn, decode_unit, encode_unit};
pub use pack::PackInfo;
pub use encoder::{Hd2Encoder, PackUnit};
pub use tsmux::{TsMux, TsMuxConfig, TsMuxStats};

/// Tracks in, transport stream bytes out.
pub struct Hd2Pipeline {
    pub assembler: EccUnitAssembler,
    pub demux: Hd2Demux,
    pub mux: TsMux,
    /// Statistics of all ECC units decoded so far.
    pub units: Vec<EccStats>,
    keep_unit_stats: bool,
    frame_rate_code: Option<u8>,
}

impl Hd2Pipeline {
    pub fn new(cfg: TsMuxConfig) -> Self {
        Hd2Pipeline {
            assembler: EccUnitAssembler::new(),
            demux: Hd2Demux::new(),
            mux: TsMux::new(cfg),
            units: Vec::new(),
            keep_unit_stats: true,
            frame_rate_code: None,
        }
    }

    /// Stop recording per-unit statistics in `units` (long runs).
    pub fn keep_unit_stats(&mut self, keep: bool) {
        self.keep_unit_stats = keep;
    }

    /// MPEG-2 `frame_rate_code` of the first sequence header seen in a video PES (4 = 29.97,
    /// 3 = 25, ...), falling back to the AUX video frame pack's frame rate field.
    pub fn frame_rate_code(&self) -> Option<u8> {
        self.frame_rate_code
    }

    /// Frame-rate family of the stream: `Sd525_60` for 29.97/30 Hz, `Sd625_50` for 25 Hz.
    pub fn rate_system(&self) -> Option<System> {
        match self.frame_rate_code? {
            4 | 5 => Some(System::Sd525_60),
            3 => Some(System::Sd625_50),
            _ => None,
        }
    }

    fn note_rate(&mut self, ev: &Hd2Event) {
        if self.frame_rate_code.is_some() {
            return;
        }
        let Hd2Event::Pes(u) = ev else { return };
        match u.kind {
            StreamKind::PesV => {
                let es = &u.data[(9 + u.data.get(8).copied().unwrap_or(0) as usize).min(u.data.len())..];
                let lim = es.len().min(512);
                if let Some(j) = (0..lim.saturating_sub(8)).find(|&j| es[j..j + 4] == [0, 0, 1, 0xB3]) {
                    let c = es[j + 7] & 15;
                    if (1..=8).contains(&c) {
                        self.frame_rate_code = Some(c);
                    }
                }
            }
            StreamKind::AuxV => {
                if let PackInfo::Video(v) = &u.info {
                    if matches!(v.sfr, 3 | 4 | 5) {
                        self.frame_rate_code = Some(v.sfr);
                    }
                }
            }
            _ => {}
        }
    }

    fn run_units(&mut self, units: Vec<EccUnit>) -> Vec<u8> {
        for u in units {
            if self.keep_unit_stats {
                self.units.push(u.stats);
            }
            for ev in self.demux.push_unit(&u) {
                self.note_rate(&ev);
                self.mux.push(&ev);
            }
            self.mux.advance(self.demux.watermark());
        }
        self.mux.take_output()
    }

    /// Feed one decoded track; returns the TS bytes that became final (possibly empty).
    pub fn push_track(&mut self, t: Hd2TrackIn) -> Vec<u8> {
        let units = self.assembler.push_track(t);
        self.run_units(units)
    }

    /// Flush the incomplete unit, close open PES and release all queued TS packets.
    pub fn finish(&mut self) -> Vec<u8> {
        let units = self.assembler.flush();
        let mut out = self.run_units(units);
        for ev in self.demux.finish() {
            self.note_rate(&ev);
            self.mux.push(&ev);
        }
        self.mux.finish();
        out.extend(self.mux.take_output());
        out
    }
}
