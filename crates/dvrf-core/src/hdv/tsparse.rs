//! Minimal transport stream reader for tests and diagnostics: PES extraction per PID,
//! continuity-counter and PCR checks. Not a general-purpose demuxer.

use std::collections::BTreeMap;

/// One PES (or section) collected from a PID: from a PUSI packet up to the next PUSI.
#[derive(Clone, Debug)]
pub struct TsPes {
    pub pid: u16,
    pub data: Vec<u8>,
    /// Index of the first TS packet of this PES.
    pub first_pkt: usize,
}

/// Result of [`analyze`].
#[derive(Clone, Debug, Default)]
pub struct TsReport {
    pub packets: usize,
    pub sync_errors: usize,
    pub cc_errors: usize,
    /// `(packet index, PCR in 27 MHz ticks, discontinuity_indicator)`.
    pub pcrs: Vec<(usize, u64, bool)>,
    pub pid_counts: BTreeMap<u16, usize>,
    /// PES packets per PID in stream order (the first, possibly partial, PES is skipped when
    /// the stream does not start with a PUSI packet).
    pub pes: BTreeMap<u16, Vec<TsPes>>,
    /// Packet indices of PUSI packets for PSI PIDs (0, 0x81, 0x1F, 0x1E).
    pub psi_pkts: BTreeMap<u16, Vec<usize>>,
}

/// Parse a 33-bit PTS/DTS field.
pub fn parse_ts(b: &[u8]) -> u64 {
    (((b[0] >> 1) & 7) as u64) << 30
        | (b[1] as u64) << 22
        | ((b[2] >> 1) as u64) << 15
        | (b[3] as u64) << 7
        | (b[4] >> 1) as u64
}

/// PTS and DTS (if present) of a PES with an optional header.
pub fn pes_timestamps(pes: &[u8]) -> (Option<u64>, Option<u64>) {
    if pes.len() < 14 || pes[..3] != [0, 0, 1] || pes[3] == 0xBF {
        return (None, None);
    }
    let f = pes[7];
    let pts = (f & 0x80 != 0).then(|| parse_ts(&pes[9..14]));
    let dts = (f & 0x40 != 0 && pes.len() >= 19).then(|| parse_ts(&pes[14..19]));
    (pts, dts)
}

/// Split a transport stream and run basic checks. `data` must start on a packet boundary.
pub fn analyze(data: &[u8]) -> TsReport {
    let mut r = TsReport { packets: data.len() / 188, ..Default::default() };
    let mut last_cc: BTreeMap<u16, u8> = BTreeMap::new();
    let mut open: BTreeMap<u16, TsPes> = BTreeMap::new();
    for i in 0..r.packets {
        let p = &data[i * 188..i * 188 + 188];
        if p[0] != 0x47 {
            r.sync_errors += 1;
            continue;
        }
        let pid = ((p[1] as u16 & 0x1F) << 8) | p[2] as u16;
        let pusi = p[1] & 0x40 != 0;
        let afc = (p[3] >> 4) & 3;
        let cc = p[3] & 15;
        *r.pid_counts.entry(pid).or_default() += 1;
        let mut off = 4;
        if afc & 2 != 0 {
            let al = p[4] as usize;
            off = 5 + al;
            if al > 0 && p[5] & 0x10 != 0 && off <= 188 && al >= 7 {
                let b = &p[6..12];
                let base = (b[0] as u64) << 25 | (b[1] as u64) << 17 | (b[2] as u64) << 9 | (b[3] as u64) << 1 | (b[4] >> 7) as u64;
                let ext = ((b[4] & 1) as u64) << 8 | b[5] as u64;
                r.pcrs.push((i, base * 300 + ext, p[5] & 0x80 != 0));
            }
        }
        if pid == 0x1FFF {
            continue;
        }
        let has_payload = afc & 1 != 0;
        if let Some(&l) = last_cc.get(&pid) {
            let expect = if has_payload { (l + 1) & 15 } else { l };
            if cc != expect {
                r.cc_errors += 1;
            }
        }
        last_cc.insert(pid, cc);
        if !has_payload {
            continue;
        }
        let payload = &p[off.min(188)..];
        if pusi {
            if matches!(pid, 0 | 0x81 | 0x1E | 0x1F) {
                r.psi_pkts.entry(pid).or_default().push(i);
                continue;
            }
            if let Some(done) = open.remove(&pid) {
                r.pes.entry(pid).or_default().push(done);
            }
            open.insert(pid, TsPes { pid, data: payload.to_vec(), first_pkt: i });
        } else if let Some(o) = open.get_mut(&pid) {
            o.data.extend_from_slice(payload);
        }
    }
    for (pid, o) in open {
        r.pes.entry(pid).or_default().push(o);
    }
    r
}
