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
}

impl Hd2Pipeline {
    pub fn new(cfg: TsMuxConfig) -> Self {
        Hd2Pipeline {
            assembler: EccUnitAssembler::new(),
            demux: Hd2Demux::new(),
            mux: TsMux::new(cfg),
            units: Vec::new(),
            keep_unit_stats: true,
        }
    }

    /// Stop recording per-unit statistics in `units` (long runs).
    pub fn keep_unit_stats(&mut self, keep: bool) {
        self.keep_unit_stats = keep;
    }

    fn run_units(&mut self, units: Vec<EccUnit>) -> Vec<u8> {
        for u in units {
            if self.keep_unit_stats {
                self.units.push(u.stats);
            }
            for ev in self.demux.push_unit(&u) {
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
            self.mux.push(&ev);
        }
        self.mux.finish();
        out.extend(self.mux.take_output());
        out
    }
}
