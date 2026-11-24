//! End-to-end tests of the HD2 payload pipeline on synthetic streams.

use super::pack::{AudioFramePack, VideoFramePack};
use super::tsparse::analyze;
use super::*;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Byte >= 0x10 (no start code emulation).
    fn es_byte(&mut self) -> u8 {
        0x10 + (self.next() % 0xF0) as u8
    }
}

fn put_ts(b: &mut Vec<u8>, marker: u8, v: u64) {
    b.push((marker << 4) | (((v >> 30) as u8 & 7) << 1) | 1);
    b.push((v >> 22) as u8);
    b.push((((v >> 15) as u8) << 1) | 1);
    b.push((v >> 7) as u8);
    b.push(((v as u8) << 1) | 1);
}

const VBV: i64 = 22_000;

fn video_pes(rng: &mut Rng, dts: u64, size: usize) -> Vec<u8> {
    let mut p = vec![0, 0, 1, 0xE0, 0, 0, 0x80, 0xC0, 10];
    put_ts(&mut p, 3, dts + 3003);
    put_ts(&mut p, 1, dts);
    // picture header: 00 00 01 00 | tref>>2 | tref<<6 | type<<3 | vbv>>13 | vbv>>5 | vbv<<3
    let vbv = VBV as u16;
    p.extend_from_slice(&[0, 0, 1, 0, 0, 0, (3 << 3) | (vbv >> 13) as u8, (vbv >> 5) as u8, (vbv << 3) as u8]);
    while p.len() < size {
        p.push(rng.es_byte());
    }
    p
}

fn audio_pes(rng: &mut Rng, pts: u64) -> Vec<u8> {
    let mut p = vec![0, 0, 1, 0xC0, 0x04, 0x88, 0x81, 0x80, 5];
    put_ts(&mut p, 2, pts);
    p.extend_from_slice(&[0xFF, 0xFD, 0xE8, 0x00]);
    while p.len() < 6 + 1160 {
        p.push(rng.es_byte());
    }
    p
}

struct Fake {
    units: Vec<PackUnit>,
}

/// `n` pack units of 3 pictures each; returns the units and the encoder tracks.
fn make(n: usize, pic_size: usize, seed: u64) -> (Fake, Vec<Hd2TrackIn>) {
    let mut rng = Rng(seed);
    let dts0: u64 = 1_000_000;
    let mut enc = Hd2Encoder::new(0x1230);
    let mut units = Vec::new();
    for k in 0..n {
        let dts = dts0 + 9009 * k as u64;
        let mut pu = PackUnit::default();
        for f in 0..3 {
            pu.pes_v.push(video_pes(&mut rng, dts + 3003 * f, pic_size + (f as usize) * 700));
        }
        let na = if k % 2 == 0 { 4 } else { 5 };
        for a in 0..na {
            pu.pes_a.push(audio_pes(&mut rng, dts + 3003 + 2160 * a));
        }
        pu.aux_a = AudioFramePack {
            etn: (dts as f64 / 300.3) as u32,
            mute_frames: 0,
            n_aau: na as u8,
            pts: dts + 3003,
            compensation: 0,
            mode: AudioFramePack::DEFAULT_MODE,
        }
        .to_bytes()
        .to_vec();
        pu.aux_v = VideoFramePack::new((dts as f64 / 300.3) as u32, 3, 3, VBV as u16, dts).to_bytes();
        // place the first picture at DTS - vbv
        let before = (pu.aux_a.len().div_ceil(94)
            + pu.pes_a.iter().map(|p| p.len().div_ceil(95)).sum::<usize>()
            + pu.aux_v.len().div_ceil(94)) as u64;
        let tau = 1.0 + (9009 * k) as f64 / 300.3;
        let want = encoder::time_slot(tau).saturating_sub(before);
        enc.pad_to_slot(want);
        enc.push_pack_unit(&pu);
        units.push(pu);
    }
    let mut tracks = enc.take_tracks();
    tracks.extend(enc.finish());
    (Fake { units }, tracks)
}

fn run(tracks: Vec<Hd2TrackIn>) -> (Vec<u8>, Hd2Pipeline) {
    let mut pl = Hd2Pipeline::new(TsMuxConfig::hd2_1080i60());
    let mut out = Vec::new();
    for t in tracks {
        out.extend(pl.push_track(t));
    }
    out.extend(pl.finish());
    (out, pl)
}

fn check_identical(f: &Fake, out: &[u8]) {
    let r = analyze(out);
    assert_eq!(r.sync_errors, 0);
    assert_eq!(r.cc_errors, 0, "continuity");
    let v: Vec<&Vec<u8>> = r.pes[&tsmux::PID_VIDEO].iter().map(|p| &p.data).collect();
    let a: Vec<&Vec<u8>> = r.pes[&tsmux::PID_AUDIO].iter().map(|p| &p.data).collect();
    let (mut vi, mut ai) = (0, 0);
    for (k, pu) in f.units.iter().enumerate() {
        for p in &pu.pes_v {
            assert_eq!(v[vi], p, "video PES in unit {k}");
            vi += 1;
        }
        for p in &pu.pes_a {
            assert_eq!(a[ai], p, "audio PES in unit {k}");
            ai += 1;
        }
    }
    assert_eq!((vi, ai), (v.len(), a.len()));
}

#[test]
fn roundtrip_clean() {
    let (f, tracks) = make(12, 100_000, 1);
    let (out, pl) = run(tracks);
    assert_eq!(out.len() % 188, 0);
    check_identical(&f, &out);
    let r = analyze(&out);
    assert_eq!(r.pes[&tsmux::PID_AUX_A].len(), 12);
    assert_eq!(r.pes[&tsmux::PID_AUX_V].len(), 12);
    // AUX PES carry the recorded packs behind a private_stream_2 header.
    let a0 = &r.pes[&tsmux::PID_AUX_A][0].data;
    assert_eq!(&a0[..4], &[0, 0, 1, 0xBF]);
    assert_eq!(&a0[6..], &f.units[0].aux_a[..]);
    assert_eq!(pl.demux.stats.damaged_v + pl.demux.stats.damaged_a + pl.demux.stats.damaged_aux, 0);
    // PCR monotonic and <= 40 ms apart.
    let mut prev: Option<u64> = None;
    for &(i, v, _) in &r.pcrs {
        if let Some(pv) = prev {
            assert!(v > pv, "PCR monotonic");
            assert!(v - pv <= 40 * 27_000, "PCR interval {} ms at packet {i}", (v - pv) / 27_000);
        }
        prev = Some(v);
    }
    // Pictures start within a few ms of DTS - vbv.
    assert_eq!(pl.mux.stats.anchors, 1);
    assert!(pl.mux.stats.max_timing_err_90k < 90 * 12, "{:?}", pl.mux.stats);
    // PAT/PMT cadence in PCR time.
    for pid in [0u16, 0x81] {
        let idx = &r.psi_pkts[&pid];
        let t = |i: usize| -> u64 {
            let k = r.pcrs.partition_point(|&(pi, _, _)| pi <= i).max(1) - 1;
            r.pcrs[k].1
        };
        for w in idx.windows(2) {
            assert!(t(w[1]) - t(w[0]) <= 100 * 27_000 + 27_000, "PSI {pid:#x} gap");
        }
    }
}

#[test]
fn roundtrip_with_erased_rows_and_tracks() {
    let (f, mut tracks) = make(8, 100_000, 2);
    let mut rng = Rng(77);
    // Per unit: drop one whole track (8-9 erasures per codeword) and erase 2 more rows
    // in every other track.
    let mut kept = Vec::new();
    for (i, mut t) in tracks.drain(..).enumerate() {
        let unit = i / 16;
        let tn = i % 16;
        if tn == (3 + unit) % 16 {
            continue;
        }
        for _ in 0..2 {
            let s = (rng.next() % 139) as usize;
            t.good[s] = false;
            t.rows[s] = [0xAA; 111];
        }
        kept.push(t);
    }
    let (out, pl) = run(kept);
    check_identical(&f, &out);
    assert!(pl.units.iter().all(|u| u.cw_failed == 0), "{:?}", pl.units);
    assert!(pl.units.iter().map(|u| u.rows_recovered).sum::<u32>() > 500);
}

#[test]
fn two_missing_tracks_are_exactly_recoverable() {
    let (f, tracks) = make(8, 100_000, 4);
    let kept: Vec<Hd2TrackIn> = tracks
        .into_iter()
        .enumerate()
        .filter(|(i, _)| ![(i / 16) % 16, 15 - (i / 16) % 8].contains(&(i % 16)))
        .map(|(_, t)| t)
        .collect();
    let (out, pl) = run(kept);
    check_identical(&f, &out);
    assert!(pl.units.iter().all(|u| u.cw_failed == 0));
}

#[test]
fn unrecoverable_unit_drops_pes_but_keeps_stream_sane() {
    let (f, tracks) = make(10, 100_000, 3);
    // Keep only 6 tracks of unit 4 (10 missing tracks exceed 18 erasures per codeword).
    let mut kept = Vec::new();
    for (i, t) in tracks.into_iter().enumerate() {
        if i / 16 == 4 && i % 16 >= 6 {
            continue;
        }
        kept.push(t);
    }
    let (out, pl) = run(kept);
    assert!(pl.units[4].cw_failed > 0);
    eprintln!("{:?}
{:?}", pl.demux.stats, pl.mux.stats);
    assert!(pl.demux.stats.damaged_v + pl.demux.stats.damaged_a > 0);
    assert!(pl.mux.stats.dropped_damaged > 0);
    let r = analyze(&out);
    assert_eq!(r.cc_errors, 0);
    // Everything that did come out is bit-exact one of the recorded PES.
    let all_v: Vec<&Vec<u8>> = f.units.iter().flat_map(|u| u.pes_v.iter()).collect();
    let all_a: Vec<&Vec<u8>> = f.units.iter().flat_map(|u| u.pes_a.iter()).collect();
    for p in &r.pes[&tsmux::PID_VIDEO] {
        assert!(all_v.contains(&&p.data), "garbage video PES emitted");
    }
    for p in &r.pes[&tsmux::PID_AUDIO] {
        assert!(all_a.contains(&&p.data), "garbage audio PES emitted");
    }
    // Units before and after are intact.
    assert!(r.pes[&tsmux::PID_VIDEO].len() >= 3 * 7);
    assert_eq!(&r.pes[&tsmux::PID_VIDEO][0].data, &f.units[0].pes_v[0]);
    assert_eq!(&r.pes[&tsmux::PID_VIDEO].last().unwrap().data, f.units[9].pes_v.last().unwrap());
}

#[test]
fn dcf_inserts_dit_and_reanchors() {
    // Two recordings glued together: the second starts with DCF and a different time base.
    let (_, tracks_a) = make(4, 60_000, 5);
    let mut rng = Rng(9);
    let mut enc = Hd2Encoder::new(0x2000);
    enc.set_discontinuity();
    let dts: u64 = 77_000_000;
    let mut pu = PackUnit::default();
    for f in 0..3 {
        pu.pes_v.push(video_pes(&mut rng, dts + 3003 * f, 40_000));
    }
    pu.aux_v = VideoFramePack::new(1, 3, 3, VBV as u16, dts).to_bytes();
    enc.push_pack_unit(&pu);
    let mut tracks = tracks_a;
    tracks.extend(enc.finish());
    let (out, pl) = run(tracks);
    let r = analyze(&out);
    assert_eq!(r.cc_errors, 0);
    assert_eq!(pl.mux.stats.dit_pairs, 2, "start + one discontinuity");
    assert_eq!(pl.mux.stats.anchors, 2);
    assert!(r.pcrs.iter().skip(1).any(|&(_, _, d)| d), "PCR discontinuity flagged");
    assert_eq!(r.pes[&tsmux::PID_VIDEO].len(), 12 + 3);
}
