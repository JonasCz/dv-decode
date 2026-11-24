//! HD2 sync-block demultiplexer: ECC units -> PES-V / PES-A packets and AUX-A / AUX-V
//! packs (IEC 61834-11 §8.1-8.3).
//!
//! The demux walks the data SBs of each [`EccUnit`] in logical order (track 0..15, SB
//! 18..138). PES data are reassembled across SBs, tracks and ECC units:
//!
//! * PES-A: the PES header carries the length, so the end is known; the last SB is
//!   partial (PET = 1).
//! * PES-V: `PES_packet_length` is 0, the PES ends at a partial SB or when the next
//!   SB starts with a PES start code (a PES never shares an SB with another one).
//! * AUX: a group starts with an audio (40h) or video (44h) frame pack (50h = ECCTB, which
//!   is only inspected for the discontinuity flag) and continues over further AUX SBs
//!   until the next group start or a non-AUX SB.
//!
//! CC (4 bit, counted per SB and independently for AUX-A, AUX-V, PES-A, PES-V) and SB
//! validity are used to detect lost data: a damaged PES is reported as
//! [`Hd2Event::Damaged`] and never as data.

use super::ecc_unit::{DATA_SBS, EccUnit, SBS_PER_TRACK, PARITY_SBS, UNIT_DATA_SBS};
use super::pack::{PackInfo, SbKind, kw, pack_size, packs_complete};

/// The four recorded data streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StreamKind {
    PesV,
    PesA,
    AuxA,
    AuxV,
}

/// A reassembled PES packet (`PesV`/`PesA`: complete PES including header) or AUX group
/// (`AuxA`/`AuxV`: the concatenated pack bytes, i.e. the payload of the AUX PES).
#[derive(Clone, Debug)]
pub struct PesUnit {
    pub kind: StreamKind,
    pub data: Vec<u8>,
    /// Tape position (in tracks, fractional) of the first and last SB carrying data.
    pub t_start: f64,
    pub t_end: f64,
    /// Parsed frame pack for AUX groups.
    pub info: PackInfo,
}

/// Demux output.
#[derive(Clone, Debug)]
pub enum Hd2Event {
    Pes(PesUnit),
    /// A PES / AUX group was lost or damaged and dropped. `t` = position of its first SB.
    Damaged { kind: StreamKind, t: f64 },
    /// DCF flag seen in an AUX sync block: the recording stream is discontinuous here.
    Discontinuity { t: f64 },
}

/// Counters.
#[derive(Clone, Debug, Default)]
pub struct DemuxStats {
    pub sbs: u64,
    pub sbs_invalid: u64,
    pub null_sbs: u64,
    pub search_sbs: u64,
    pub pes_v: u64,
    pub pes_a: u64,
    pub aux_a: u64,
    pub aux_v: u64,
    pub damaged_v: u64,
    pub damaged_a: u64,
    pub damaged_aux: u64,
    pub cc_jumps: u64,
    pub orphan_sbs: u64,
    pub discontinuities: u64,
}

struct Prog {
    buf: Vec<u8>,
    t_start: f64,
    t_last: f64,
    damaged: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GroupKind {
    A,
    V,
    Sys,
    Other,
}

struct AuxGroup {
    kind: GroupKind,
    buf: Vec<u8>,
    t_start: f64,
    t_last: f64,
    damaged: bool,
}

const CC_AUX_A: usize = 0;
const CC_AUX_V: usize = 1;
const CC_PES_A: usize = 2;
const CC_PES_V: usize = 3;

/// SB-level HD2 demultiplexer.
pub struct Hd2Demux {
    cc_last: [Option<u8>; 4],
    v: Option<Prog>,
    a: Option<Prog>,
    aux: Option<AuxGroup>,
    now: f64,
    next_base: f64,
    events: Vec<Hd2Event>,
    pub stats: DemuxStats,
}

impl Default for Hd2Demux {
    fn default() -> Self {
        Self::new()
    }
}

fn is_pes_start(p: &[u8], video: bool) -> bool {
    if p.len() < 4 || p[0] != 0 || p[1] != 0 || p[2] != 1 {
        return false;
    }
    if video { (0xE0..=0xEF).contains(&p[3]) } else { (0xC0..=0xDF).contains(&p[3]) }
}

/// Total PES size if the header has a non-zero length.
fn pes_total(b: &[u8]) -> Option<usize> {
    if b.len() < 6 {
        return None;
    }
    let l = (b[4] as usize) << 8 | b[5] as usize;
    if l == 0 { None } else { Some(6 + l) }
}

impl Hd2Demux {
    pub fn new() -> Self {
        Hd2Demux {
            cc_last: [None; 4],
            v: None,
            a: None,
            aux: None,
            now: 0.0,
            next_base: 0.0,
            events: Vec::new(),
            stats: DemuxStats::default(),
        }
    }

    /// Process one ECC unit (all of its 16 x 121 SBs) and return the events completed.
    pub fn push_unit(&mut self, u: &EccUnit) -> Vec<Hd2Event> {
        let base = match u.abs_track {
            Some(a) => a as f64,
            None => self.next_base,
        };
        self.next_base = base + 16.0;
        for i in 0..UNIT_DATA_SBS {
            let t = (i / DATA_SBS) as f64;
            let s = PARITY_SBS + i % DATA_SBS;
            let time = base + t + (s as f64 + 0.5) / SBS_PER_TRACK as f64;
            if u.valid[i] {
                self.sb(&u.sbs[i], time);
            } else {
                self.missing(time);
            }
        }
        std::mem::take(&mut self.events)
    }

    /// Close everything still open (end of stream) and return the remaining events.
    pub fn finish(&mut self) -> Vec<Hd2Event> {
        self.close_aux();
        if let Some(p) = self.v.take() {
            // A PES-V of unknown length that ends at the end of the data is accepted.
            self.complete(true, p);
        }
        if let Some(p) = self.a.take() {
            self.stats.damaged_a += 1;
            self.events.push(Hd2Event::Damaged { kind: StreamKind::PesA, t: p.t_start });
        }
        std::mem::take(&mut self.events)
    }

    /// Everything that will still be emitted starts at or after this tape position.
    pub fn watermark(&self) -> f64 {
        let mut w = self.now;
        for p in [&self.v, &self.a].into_iter().flatten() {
            w = w.min(p.t_start);
        }
        if let Some(g) = &self.aux {
            w = w.min(g.t_start);
        }
        w
    }

    fn missing(&mut self, t: f64) {
        self.now = t;
        self.stats.sbs += 1;
        self.stats.sbs_invalid += 1;
    }

    fn sb(&mut self, sb: &[u8; 96], t: f64) {
        self.now = t;
        self.stats.sbs += 1;
        let kind = SbKind::parse(sb[0]);
        // Search / reserved headers do not occur in a normal-speed stream: they are
        // corrupted SBs that slipped through the ECC. Treat them like a missing SB (the
        // open AUX group stays open; the CC jump of the next SB flags the damage).
        if !matches!(kind, SbKind::Aux { .. } | SbKind::Search | SbKind::Reserved) {
            self.close_aux();
        }
        match kind {
            SbKind::Null => self.stats.null_sbs += 1,
            SbKind::Search => {
                self.stats.search_sbs += 1;
                self.stats.sbs_invalid += 1;
            }
            SbKind::Reserved => {
                self.stats.sbs_invalid += 1;
            }
            SbKind::PesV { partial, cc } => self.pes_sb(true, partial, cc, &sb[1..], t),
            SbKind::PesA { partial, cc } => self.pes_sb(false, partial, cc, &sb[1..], t),
            SbKind::Aux { cc, .. } => self.aux_sb(sb, cc, t),
        }
    }

    fn cc_lost(&mut self, idx: usize, cc: u8) -> u8 {
        let lost = match self.cc_last[idx] {
            Some(l) => cc.wrapping_sub(l).wrapping_sub(1) & 15,
            None => 0,
        };
        self.cc_last[idx] = Some(cc);
        if lost > 0 {
            self.stats.cc_jumps += 1;
        }
        lost
    }

    fn pes_sb(&mut self, video: bool, partial: bool, cc: u8, data: &[u8], t: f64) {
        let lost = self.cc_lost(if video { CC_PES_V } else { CC_PES_A }, cc);
        let mut bad_len = false;
        let payload: &[u8] = if partial {
            let n = data[0] as usize;
            if n == 0 || n > 94 {
                bad_len = true;
            }
            &data[1..1 + n.clamp(1, 94)]
        } else {
            data
        };
        if lost > 0 {
            if let Some(p) = if video { self.v.as_mut() } else { self.a.as_mut() } {
                p.damaged = true;
            }
        }
        let starts = is_pes_start(payload, video);
        if starts {
            // The previous PES of this stream ends here.
            let prev = if video { self.v.take() } else { self.a.take() };
            if let Some(p) = prev {
                self.complete(video, p);
            }
            let p = Prog { buf: payload.to_vec(), t_start: t, t_last: t, damaged: bad_len };
            if video { self.v = Some(p) } else { self.a = Some(p) }
        } else {
            let slot = if video { &mut self.v } else { &mut self.a };
            match slot {
                None => {
                    self.stats.orphan_sbs += 1;
                    return;
                }
                Some(p) => {
                    p.buf.extend_from_slice(payload);
                    p.t_last = t;
                    p.damaged |= bad_len;
                }
            }
        }
        // Completion tests.
        let slot = if video { &mut self.v } else { &mut self.a };
        let p = slot.as_mut().unwrap();
        let total = pes_total(&p.buf);
        let done = partial || matches!(total, Some(tot) if p.buf.len() >= tot);
        if done {
            let mut p = slot.take().unwrap();
            if let Some(tot) = total {
                if p.buf.len() == tot {
                    // exact
                } else if p.buf.len() > tot {
                    p.buf.truncate(tot);
                } else {
                    p.damaged = true; // partial SB but PES shorter than its length field
                }
            }
            self.complete(video, p);
        }
    }

    fn complete(&mut self, video: bool, mut p: Prog) {
        let kind = if video { StreamKind::PesV } else { StreamKind::PesA };
        let ok = !p.damaged && p.buf.len() >= 9 && {
            let hdr = 9 + p.buf[8] as usize;
            p.buf.len() > hdr
                && match pes_total(&p.buf) {
                    Some(tot) => tot == p.buf.len(),
                    None => video,
                }
        };
        if ok {
            if video {
                self.stats.pes_v += 1;
            } else {
                self.stats.pes_a += 1;
            }
            let buf = std::mem::take(&mut p.buf);
            self.events.push(Hd2Event::Pes(PesUnit { kind, data: buf, t_start: p.t_start, t_end: p.t_last, info: PackInfo::None }));
        } else {
            if video {
                self.stats.damaged_v += 1;
            } else {
                self.stats.damaged_a += 1;
            }
            self.events.push(Hd2Event::Damaged { kind, t: p.t_start });
        }
    }

    fn aux_sb(&mut self, sb: &[u8; 96], cc: u8, t: f64) {
        let dcf = sb[1] & 0x80 != 0;
        let len = (sb[1] & 0x7F) as usize;
        if dcf {
            self.stats.discontinuities += 1;
            self.events.push(Hd2Event::Discontinuity { t });
        }
        if len == 0 {
            return;
        }
        let bytes = &sb[2..2 + len.min(94)];
        let first_kw = bytes[0] & 0x7F;
        let continuing = match &self.aux {
            Some(g) => !packs_complete(&g.buf) || !matches!(first_kw, kw::AUDIO_FRAME | kw::VIDEO_FRAME | kw::ECCTB),
            None => false,
        };
        let kind = if continuing {
            self.aux.as_ref().unwrap().kind
        } else {
            match first_kw {
                kw::AUDIO_FRAME => GroupKind::A,
                kw::VIDEO_FRAME => GroupKind::V,
                kw::ECCTB => GroupKind::Sys,
                _ => GroupKind::Other,
            }
        };
        let idx = match kind {
            GroupKind::A => Some(CC_AUX_A),
            GroupKind::V => Some(CC_AUX_V),
            _ => None,
        };
        // SBs lost between the previous SB of this stream and this one belong to the group
        // that was open (a continuation lost) or to the one that is about to be closed (its
        // tail lost), never to the group that starts here.
        let lost = idx.map_or(0, |i| self.cc_lost(i, cc));
        if lost > 0 {
            if let Some(g) = self.aux.as_mut() {
                if g.kind == kind {
                    g.damaged = true;
                }
            }
        }
        if !continuing {
            self.close_aux();
            if kind == GroupKind::Other {
                self.stats.orphan_sbs += 1;
                return;
            }
            self.aux = Some(AuxGroup { kind, buf: Vec::new(), t_start: t, t_last: t, damaged: false });
        }
        let g = self.aux.as_mut().unwrap();
        g.buf.extend_from_slice(bytes);
        g.t_last = t;
    }

    fn close_aux(&mut self) {
        let Some(g) = self.aux.take() else { return };
        let audio = match g.kind {
            GroupKind::A => true,
            GroupKind::V => false,
            _ => return,
        };
        let kind = if audio { StreamKind::AuxA } else { StreamKind::AuxV };
        let want = if audio { 17 } else { 59 };
        let first_ok = pack_size(&g.buf) == Some(want) && g.buf.len() >= want;
        if g.damaged || !first_ok || !packs_complete(&g.buf) {
            self.stats.damaged_aux += 1;
            self.events.push(Hd2Event::Damaged { kind, t: g.t_start });
            return;
        }
        if audio {
            self.stats.aux_a += 1;
        } else {
            self.stats.aux_v += 1;
        }
        let info = PackInfo::parse(audio, &g.buf);
        self.events.push(Hd2Event::Pes(PesUnit { kind, data: g.buf, t_start: g.t_start, t_end: g.t_last, info }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn aux_sb(cc: u8, bytes: &[u8]) -> [u8; 96] {
        let mut sb = [0u8; 96];
        sb[0] = 0x20 | cc;
        sb[1] = bytes.len() as u8;
        sb[2..2 + bytes.len()].copy_from_slice(bytes);
        sb
    }

    /// AUX-V group: frame pack (59) + 2 more packs in the continuation SB.
    fn v_start() -> Vec<u8> {
        let mut b = vec![kw::VIDEO_FRAME, 57];
        b.extend(std::iter::repeat_n(0xFF, 57));
        b.extend_from_slice(&[0x01, 0, 0, 0, 0, 0x4A, 15]);
        b.extend(std::iter::repeat_n(0xFF, 15));
        b
    }
    fn v_cont() -> Vec<u8> {
        let mut b = vec![0x4B, 15];
        b.extend(std::iter::repeat_n(0xFF, 15));
        b.extend_from_slice(&[0x49, 15]);
        b.extend(std::iter::repeat_n(0xFF, 15));
        b
    }
    fn count(d: &mut Hd2Demux) -> (usize, usize) {
        let ev = d.finish();
        (
            ev.iter().filter(|e| matches!(e, Hd2Event::Pes(_))).count(),
            ev.iter().filter(|e| matches!(e, Hd2Event::Damaged { .. })).count(),
        )
    }

    #[test]
    fn aux_group_spanning_two_sbs_is_complete() {
        let mut d = Hd2Demux::new();
        d.sb(&aux_sb(2, &v_start()), 0.0);
        d.sb(&aux_sb(3, &v_cont()), 1.0);
        d.sb(&aux_sb(4, &v_start()), 2.0);
        d.sb(&aux_sb(5, &v_cont()), 3.0);
        assert_eq!(count(&mut d), (2, 0));
    }

    #[test]
    fn aux_group_with_lost_continuation_is_damaged_not_truncated() {
        for corrupt in [false, true] {
            let mut d = Hd2Demux::new();
            d.sb(&aux_sb(2, &v_start()), 0.0);
            // The continuation (cc 3) is replaced by nothing / by a corrupted search SB.
            if corrupt {
                let mut s = [0u8; 96];
                s[0] = 0xC4;
                d.sb(&s, 1.0);
            } else {
                d.missing(1.0);
            }
            d.sb(&aux_sb(4, &v_start()), 2.0);
            d.sb(&aux_sb(5, &v_cont()), 3.0);
            let mut ev = std::mem::take(&mut d.events);
            ev.extend(d.finish());
            let pes: Vec<_> = ev.iter().filter_map(|e| if let Hd2Event::Pes(p) = e { Some(p.data.len()) } else { None }).collect();
            let dm = ev.iter().filter(|e| matches!(e, Hd2Event::Damaged { .. })).count();
            // The first group is dropped; the second (intact) one is still emitted whole.
            assert_eq!(pes, vec![115], "corrupt={corrupt}");
            assert_eq!(dm, 1, "corrupt={corrupt}");
        }
    }
}
