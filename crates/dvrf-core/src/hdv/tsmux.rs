//! MPEG-2 transport stream multiplexer for demuxed HD2 data.
//!
//! The layout mirrors what an HDV deck emits on its FireWire/TS output (verified against
//! a reference recording, see `docs/hdv-payload.md`):
//!
//! * program 100, PMT PID 0x81, PCR PID 0x134 (adaptation-only packets, one per frame
//!   period), video 0x810 (type 0x02), audio 0x814 (type 0x03), AUX-A 0x815 (type 0xA0),
//!   AUX-V 0x811 (type 0xA1); SIT on PID 0x1F, DIT on PID 0x1E;
//! * PES packets start in a new TS packet and the last TS packet of each PES is padded
//!   with adaptation-field stuffing (flags 00h, 0xFF fill), so PES-V with
//!   `PES_packet_length = 0` need no trailing bytes;
//! * PAT/PMT/SIT bytes are copied verbatim from the reference (CRCs included).
//!
//! Timing: every PES carries the tape position of its first and last sync block; TS
//! packets are stamped by interpolating between the two and released in tape order
//! through a min-heap (so streams interleave exactly as they were recorded). A shaper
//! keeps packets at least `188 * 8 / peak_rate` apart. The 27 MHz PCR clock is
//! `tape_time + offset`; the offset is anchored so that the first packet of the first
//! decoded picture lands at `DTS - vbv_delay` (§8.7.10.5) and is kept afterwards. On a
//! DCF flag (or a picture whose timing is more than half a second off the anchor) the
//! mux inserts a DIT (§8.7.6), flags the next PCR as discontinuous and re-anchors.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use super::demux::{Hd2Event, PesUnit, StreamKind};

pub const PID_PAT: u16 = 0x0000;
pub const PID_PMT: u16 = 0x0081;
pub const PID_DIT: u16 = 0x001E;
pub const PID_SIT: u16 = 0x001F;
pub const PID_PCR: u16 = 0x0134;
pub const PID_VIDEO: u16 = 0x0810;
pub const PID_AUX_V: u16 = 0x0811;
pub const PID_AUDIO: u16 = 0x0814;
pub const PID_AUX_A: u16 = 0x0815;

/// PAT section (program 100 -> PID 0x81, network PID = SIT PID 0x1F), copied from the reference.
pub static PAT_SECTION: [u8; 20] = [
    0x00, 0xb0, 0x11, 0x00, 0xff, 0xc1, 0x00, 0x00, 0x00, 0x00, 0xe0, 0x1f, 0x00, 0x64, 0xe0, 0x81, 0x71, 0x84, 0xa0,
    0xd0,
];
/// PMT section: registration descriptor "TSHV", video 0x810 (0x02), audio 0x814 (0x03),
/// AUX-A 0x815 (0xA0), AUX-V 0x811 (0xA1), PCR PID 0x134.
pub static PMT_SECTION: [u8; 49] = [
    0x02, 0xb0, 0x2e, 0x00, 0x64, 0xc1, 0x00, 0x00, 0xe1, 0x34, 0xf0, 0x0d, 0x05, 0x0b, 0x54, 0x53, 0x48, 0x56, 0xff,
    0x10, 0x00, 0xff, 0xff, 0xff, 0xff, 0x02, 0xe8, 0x10, 0xf0, 0x00, 0x03, 0xe8, 0x14, 0xf0, 0x00, 0xa0, 0xe8, 0x15,
    0xf0, 0x00, 0xa1, 0xe8, 0x11, 0xf0, 0x00, 0x3c, 0x8c, 0xba, 0x4d,
];
/// SIT section with partial_transport_stream_descriptor (peak rate 33 Mb/s).
pub static SIT_SECTION: [u8; 28] = [
    0x7f, 0xb0, 0x19, 0xff, 0xff, 0xc1, 0x00, 0x00, 0xf0, 0x0a, 0x63, 0x08, 0xc1, 0x42, 0x44, 0xff, 0xff, 0xff, 0xff,
    0xff, 0x00, 0x64, 0x80, 0x00, 0x15, 0x4c, 0x9e, 0xb0,
];
/// DIT section (transition_flag = 1).
pub static DIT_SECTION: [u8; 4] = [0x7e, 0x70, 0x01, 0xff];

/// 27 MHz ticks per 33-bit-base PCR wrap.
const PCR_WRAP: i64 = (1i64 << 33) * 300;

/// Mux parameters.
#[derive(Clone, Debug)]
pub struct TsMuxConfig {
    /// 27 MHz ticks per recorded track (1001/300000 s = 90090 for 1080i/60, 90000 for 1080i/50).
    pub track_ticks: f64,
    /// PCR packet interval in 27 MHz ticks (reference deck: 900900 = one frame).
    pub pcr_interval: i64,
    /// PAT / PMT / SIT repetition interval (27 MHz ticks; spec max 100 ms for PAT/PMT).
    pub psi_interval: i64,
    /// Minimum packet spacing is `188 * 8 / peak_rate_bps`.
    pub peak_rate_bps: f64,
    /// Re-anchor (and signal a discontinuity) if a picture is further than this many
    /// 90 kHz ticks away from the anchored `DTS - vbv_delay`.
    pub reanchor_threshold_90k: i64,
}

impl Default for TsMuxConfig {
    fn default() -> Self {
        TsMuxConfig::hd2_1080i60()
    }
}

impl TsMuxConfig {
    pub fn hd2_1080i60() -> Self {
        TsMuxConfig {
            track_ticks: 27_000_000.0 * 1001.0 / 300_000.0,
            pcr_interval: 900_900,
            psi_interval: 95 * 27_000,
            peak_rate_bps: 33_000_000.0,
            reanchor_threshold_90k: 45_000,
        }
    }

    pub fn hd2_1080i50() -> Self {
        TsMuxConfig { track_ticks: 90_000.0, pcr_interval: 1_080_000, ..Self::hd2_1080i60() }
    }
}

/// Mux counters.
#[derive(Clone, Debug, Default)]
pub struct TsMuxStats {
    pub packets: u64,
    pub video_pes: u64,
    pub audio_pes: u64,
    pub aux_a_pes: u64,
    pub aux_v_pes: u64,
    /// PES / AUX groups dropped because the demux reported them damaged.
    pub dropped_damaged: u64,
    pub pcr_packets: u64,
    pub dit_pairs: u64,
    pub anchors: u64,
    /// Number of pictures whose start packet was timed (picture start vs `DTS - vbv`).
    pub timed_pictures: u64,
    /// Largest |picture start PCR - (DTS - vbv_delay)| seen, in 90 kHz ticks.
    pub max_timing_err_90k: i64,
    /// Sum of the signed timing error (90 kHz ticks) for averaging.
    pub sum_timing_err_90k: i64,
}

struct Item {
    time: i64,
    seq: u64,
    pid: u16,
    pusi: bool,
    len: u8,
    data: [u8; 184],
}

impl PartialEq for Item {
    fn eq(&self, o: &Self) -> bool {
        self.time == o.time && self.seq == o.seq
    }
}
impl Eq for Item {}
impl PartialOrd for Item {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Item {
    // BinaryHeap is a max-heap: reverse so the earliest item is on top.
    fn cmp(&self, o: &Self) -> Ordering {
        (o.time, o.seq).cmp(&(self.time, self.seq))
    }
}

/// Transport stream multiplexer. Feed [`Hd2Event`]s, call [`TsMux::advance`] with the
/// demux watermark, collect bytes with [`TsMux::take_output`].
pub struct TsMux {
    cfg: TsMuxConfig,
    heap: BinaryHeap<Item>,
    seq: u64,
    out: Vec<u8>,
    cc: Vec<u8>,
    gap: i64,
    last_t: i64,
    started: bool,
    next_pcr: i64,
    next_pat: i64,
    next_pmt: i64,
    next_sit: i64,
    anchored: bool,
    offset: i64,
    disc_pending: bool,
    reanchor_pending: bool,
    pub stats: TsMuxStats,
}

fn put_psi(out: &mut Vec<u8>, pid: u16, cc: u8, section: &[u8]) {
    let start = out.len();
    out.extend_from_slice(&[0x47, 0x40 | (pid >> 8) as u8, pid as u8, 0x10 | (cc & 15), 0x00]);
    out.extend_from_slice(section);
    out.resize(start + 188, 0xFF);
}

fn wrap33(v: i64) -> i64 {
    let m = 1i64 << 33;
    let r = v.rem_euclid(m);
    if r >= m / 2 { r - m } else { r }
}

impl TsMux {
    pub fn new(cfg: TsMuxConfig) -> Self {
        let gap = (188.0 * 8.0 * 27_000_000.0 / cfg.peak_rate_bps).ceil() as i64;
        let mut cc = vec![15u8; 8192];
        cc[PID_DIT as usize] = 0;
        TsMux {
            cfg,
            heap: BinaryHeap::new(),
            seq: 0,
            out: Vec::new(),
            cc,
            gap,
            last_t: 0,
            started: false,
            next_pcr: 0,
            next_pat: 0,
            next_pmt: 0,
            next_sit: 0,
            anchored: false,
            offset: 0,
            disc_pending: true,
            reanchor_pending: false,
            stats: TsMuxStats::default(),
        }
    }

    /// Hand one demux event to the mux.
    pub fn push(&mut self, ev: &Hd2Event) {
        match ev {
            Hd2Event::Pes(u) => self.push_pes(u),
            Hd2Event::Damaged { .. } => self.stats.dropped_damaged += 1,
            Hd2Event::Discontinuity { .. } => {
                self.disc_pending = true;
                self.reanchor_pending = true;
            }
        }
    }

    fn ticks(&self, tracks: f64) -> i64 {
        (tracks * self.cfg.track_ticks).round() as i64
    }

    fn push_pes(&mut self, u: &PesUnit) {
        let t0 = self.ticks(u.t_start);
        let t1 = self.ticks(u.t_end).max(t0);
        match u.kind {
            StreamKind::PesV => {
                self.stats.video_pes += 1;
                self.time_picture(&u.data, t0);
                self.packetize(PID_VIDEO, &u.data, t0, t1);
            }
            StreamKind::PesA => {
                self.stats.audio_pes += 1;
                self.packetize(PID_AUDIO, &u.data, t0, t1);
            }
            StreamKind::AuxA | StreamKind::AuxV => {
                let mut pes = Vec::with_capacity(u.data.len() + 6);
                pes.extend_from_slice(&[0, 0, 1, 0xBF, (u.data.len() >> 8) as u8, u.data.len() as u8]);
                pes.extend_from_slice(&u.data);
                if u.kind == StreamKind::AuxA {
                    self.stats.aux_a_pes += 1;
                    self.packetize(PID_AUX_A, &pes, t0, t1);
                } else {
                    self.stats.aux_v_pes += 1;
                    self.packetize(PID_AUX_V, &pes, t0, t1);
                }
            }
        }
    }

    /// PTS/DTS and vbv_delay of a video PES: `(dts_or_pts, vbv_delay)` in 90 kHz units.
    fn picture_timing(pes: &[u8]) -> Option<(i64, i64)> {
        if pes.len() < 20 || pes[..3] != [0, 0, 1] {
            return None;
        }
        let ts = |b: &[u8]| -> i64 {
            (((b[0] >> 1) & 7) as i64) << 30
                | (b[1] as i64) << 22
                | ((b[2] >> 1) as i64) << 15
                | (b[3] as i64) << 7
                | (b[4] >> 1) as i64
        };
        let flags = pes[7];
        let hl = pes[8] as usize;
        let ts_val = if flags & 0x40 != 0 && pes.len() >= 19 {
            ts(&pes[14..19])
        } else if flags & 0x80 != 0 {
            ts(&pes[9..14])
        } else {
            return None;
        };
        let es = pes.get(9 + hl..)?;
        let lim = es.len().min(1024);
        let mut j = 0;
        while j + 8 <= lim {
            if es[j] == 0 && es[j + 1] == 0 && es[j + 2] == 1 && es[j + 3] == 0 {
                let vbv = (((es[j + 5] & 7) as i64) << 13) | ((es[j + 6] as i64) << 5) | ((es[j + 7] >> 3) as i64);
                if vbv == 0xFFFF {
                    return None;
                }
                return Some((ts_val, vbv));
            }
            j += 1;
        }
        None
    }

    fn time_picture(&mut self, pes: &[u8], t0: i64) {
        let Some((dts, vbv)) = Self::picture_timing(pes) else { return };
        let want = dts - vbv;
        if self.anchored && !self.reanchor_pending {
            let pcr90 = (self.offset + t0).div_euclid(300);
            let err = wrap33(pcr90 - want);
            if err.abs() <= self.cfg.reanchor_threshold_90k {
                self.stats.timed_pictures += 1;
                self.stats.sum_timing_err_90k += err;
                self.stats.max_timing_err_90k = self.stats.max_timing_err_90k.max(err.abs());
                return;
            }
            self.disc_pending = true;
        }
        self.offset = want.rem_euclid(1i64 << 33) * 300 - t0;
        self.anchored = true;
        self.reanchor_pending = false;
        self.stats.anchors += 1;
    }

    fn packetize(&mut self, pid: u16, data: &[u8], t0: i64, t1: i64) {
        let len = data.len();
        let n = len.div_ceil(184);
        for k in 0..n {
            let a = k * 184;
            let b = (a + 184).min(len);
            let time = t0 + ((t1 - t0) as f64 * (a as f64 / len as f64)) as i64;
            let mut it = Item { time, seq: self.seq, pid, pusi: k == 0, len: (b - a) as u8, data: [0; 184] };
            it.data[..b - a].copy_from_slice(&data[a..b]);
            self.seq += 1;
            self.heap.push(it);
        }
    }

    /// Release all packets stamped at or before tape position `tracks`. Nothing is
    /// released until the first picture has anchored the PCR clock.
    pub fn advance(&mut self, tracks: f64) {
        if !self.anchored {
            return;
        }
        let wm = self.ticks(tracks);
        while self.heap.peek().is_some_and(|i| i.time <= wm) {
            let it = self.heap.pop().unwrap();
            self.emit(it);
        }
    }

    /// Release everything that is queued.
    pub fn finish(&mut self) {
        self.anchored = true;
        while let Some(it) = self.heap.pop() {
            self.emit(it);
        }
    }

    /// Take the TS bytes produced so far.
    pub fn take_output(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.out)
    }

    fn bump(&mut self, pid: u16) -> u8 {
        let c = &mut self.cc[pid as usize];
        *c = (*c + 1) & 15;
        *c
    }

    fn special(&mut self, which: usize, t: i64) {
        self.last_t = t;
        self.stats.packets += 1;
        match which {
            0 => {
                // PCR packet: adaptation only.
                if self.disc_pending {
                    self.dit_pair();
                }
                let flags = 0x10 | if self.disc_pending { 0x80 } else { 0 };
                self.disc_pending = false;
                let v = (t + self.offset).rem_euclid(PCR_WRAP);
                let (base, ext) = (v / 300, v % 300);
                let start = self.out.len();
                self.out.extend_from_slice(&[0x47, (PID_PCR >> 8) as u8, PID_PCR as u8, 0x20, 183, flags]);
                self.out.extend_from_slice(&[
                    (base >> 25) as u8,
                    (base >> 17) as u8,
                    (base >> 9) as u8,
                    (base >> 1) as u8,
                    (((base & 1) << 7) as u8) | 0x7E | ((ext >> 8) as u8 & 1),
                    ext as u8,
                ]);
                self.out.resize(start + 188, 0xFF);
                self.stats.pcr_packets += 1;
            }
            1 => {
                let c = self.bump(PID_PAT);
                put_psi(&mut self.out, PID_PAT, c, &PAT_SECTION);
            }
            2 => {
                let c = self.bump(PID_PMT);
                put_psi(&mut self.out, PID_PMT, c, &PMT_SECTION);
            }
            _ => {
                let c = self.bump(PID_SIT);
                put_psi(&mut self.out, PID_SIT, c, &SIT_SECTION);
            }
        }
    }

    /// DIT: an adaptation-only packet with discontinuity_indicator, then the DIT section.
    fn dit_pair(&mut self) {
        let c = self.cc[PID_DIT as usize];
        let start = self.out.len();
        self.out.extend_from_slice(&[0x47, (PID_DIT >> 8) as u8, PID_DIT as u8, 0x20 | c, 183, 0x80]);
        self.out.resize(start + 188, 0xFF);
        let c = self.bump(PID_DIT);
        put_psi(&mut self.out, PID_DIT, c, &DIT_SECTION);
        self.stats.packets += 2;
        self.stats.dit_pairs += 1;
    }

    fn emit(&mut self, it: Item) {
        let mut t = it.time;
        if !self.started {
            self.started = true;
            self.last_t = t - self.gap;
            self.next_pcr = t;
            self.next_pat = t;
            self.next_pmt = t + self.cfg.psi_interval / 3;
            self.next_sit = t + 2 * self.cfg.psi_interval / 3;
        } else if t - self.last_t > 5 * 27_000_000 {
            // Long hole in the data: do not flood the gap with PCR packets.
            self.next_pcr = t;
            self.next_pat = t;
            self.next_pmt = t;
            self.next_sit = t;
            self.disc_pending = true;
            self.last_t = t - self.gap;
        }
        loop {
            t = t.max(self.last_t + self.gap);
            let due = [self.next_pcr, self.next_pat, self.next_pmt, self.next_sit];
            let (which, &d) = due.iter().enumerate().min_by_key(|&(_, d)| *d).unwrap();
            if d > t {
                break;
            }
            let at = d.max(self.last_t + self.gap);
            self.special(which, at);
            match which {
                0 => self.next_pcr += self.cfg.pcr_interval,
                1 => self.next_pat += self.cfg.psi_interval,
                2 => self.next_pmt += self.cfg.psi_interval,
                _ => self.next_sit += self.cfg.psi_interval,
            }
        }
        self.last_t = t;
        self.stats.packets += 1;
        let cc = self.bump(it.pid);
        let pid = it.pid;
        let l = it.len as usize;
        let hi = (pid >> 8) as u8 | if it.pusi { 0x40 } else { 0 };
        if l == 184 {
            self.out.extend_from_slice(&[0x47, hi, pid as u8, 0x10 | cc]);
        } else {
            self.out.extend_from_slice(&[0x47, hi, pid as u8, 0x30 | cc]);
            let al = 183 - l;
            self.out.push(al as u8);
            if al > 0 {
                self.out.push(0x00);
                self.out.resize(self.out.len() + al - 1, 0xFF);
            }
        }
        self.out.extend_from_slice(&it.data[..l]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn crc32_mpeg(d: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in d {
            crc ^= (b as u32) << 24;
            for _ in 0..8 {
                crc = if crc & 0x8000_0000 != 0 { (crc << 1) ^ 0x04C1_1DB7 } else { crc << 1 };
            }
        }
        crc
    }

    #[test]
    fn reference_tables_have_valid_crc() {
        for s in [&PAT_SECTION[..], &PMT_SECTION[..], &SIT_SECTION[..]] {
            assert_eq!(crc32_mpeg(s), 0, "section {:02x?}", &s[..3]);
            let len = ((s[1] as usize & 0xF) << 8) | s[2] as usize;
            assert_eq!(s.len(), 3 + len);
        }
    }
}
