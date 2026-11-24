//! Integration test against a reference HDV recording (FireWire capture from a deck).
//!
//! The test demuxes a chunk of the reference `.m2t` into PES, re-packs it into Pack-Units
//! with the synthetic encoder (placed on the tape at `DTS - vbv_delay`), interleaves it into
//! ECC units, optionally knocks out rows/tracks, decodes + re-muxes it with
//! [`dvrf_io::ts::M2tWriter`] and checks the result (bit-exact PES, CC/PCR/PSI sanity and
//! `ffmpeg -v error`).
//!
//! The reference file is large and not part of the repository: set `DVRF_HDV_REF` to its path
//! (default: the author's copy). The test is skipped when the file does not exist. `FFMPEG`
//! overrides the ffmpeg executable. Output files go to the system temp directory.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::Command;

use dvrf_core::hdv::encoder::time_slot;
use dvrf_core::hdv::pack::{AudioFramePack, VideoFramePack};
use dvrf_core::hdv::tsmux::{PID_AUDIO, PID_AUX_A, PID_AUX_V, PID_VIDEO};
use dvrf_core::hdv::tsparse::{TsReport, analyze, pes_timestamps};
use dvrf_core::hdv::{Hd2Encoder, Hd2TrackIn, PackUnit, TsMuxConfig};
use dvrf_io::ts::M2tWriter;

const DEFAULT_REF: &str = "Z:/media/2011-12-31,UH,TNH,EN,new year eve DT,,,PE230306120006/2011-12-31,,2OF2,HDV_1080i60,,,CM990000000837/2011-12-31_CM990000000837_0001_raw.m2t";

fn ref_path() -> Option<PathBuf> {
    let p = PathBuf::from(std::env::var("DVRF_HDV_REF").unwrap_or_else(|_| DEFAULT_REF.to_string()));
    p.exists().then_some(p)
}

fn read_chunk(path: &Path, first_packet: u64, bytes: usize) -> Vec<u8> {
    let mut f = File::open(path).unwrap();
    f.seek(SeekFrom::Start(first_packet * 188)).unwrap();
    let mut v = vec![0u8; bytes / 188 * 188];
    let n = f.read(&mut v).unwrap();
    v.truncate(n / 188 * 188);
    v
}

struct RefPic {
    pes: Vec<u8>,
    pts: u64,
    dts: u64,
    typ: u8,
    vbv: i64,
}

fn picture_info(pes: &[u8]) -> Option<(u8, i64)> {
    let hl = *pes.get(8)? as usize;
    let es = pes.get(9 + hl..)?;
    let j = es.windows(4).take(600).position(|w| w == [0, 0, 1, 0])?;
    let typ = (es[j + 5] >> 3) & 7;
    let vbv = (((es[j + 5] & 7) as i64) << 13) | ((es[j + 6] as i64) << 5) | ((es[j + 7] >> 3) as i64);
    Some((typ, vbv))
}

struct Extracted {
    pics: Vec<RefPic>,
    audio: Vec<(u64, Vec<u8>)>,
    aux_a: HashMap<u64, Vec<u8>>,
    aux_v: HashMap<u64, Vec<u8>>,
}

fn extract(rep: &TsReport) -> Extracted {
    let mut pics = Vec::new();
    let v = &rep.pes[&PID_VIDEO];
    for p in &v[..v.len() - 1] {
        let (pts, dts) = pes_timestamps(&p.data);
        let (typ, vbv) = picture_info(&p.data).expect("picture header");
        pics.push(RefPic { pes: p.data.clone(), pts: pts.unwrap(), dts: dts.or(pts).unwrap(), typ, vbv });
    }
    let a = &rep.pes[&PID_AUDIO];
    let audio = a[..a.len() - 1].iter().map(|p| (pes_timestamps(&p.data).0.unwrap(), p.data.clone())).collect();
    let mut aux_a = HashMap::new();
    for p in &rep.pes[&PID_AUX_A] {
        let d = &p.data[6..];
        if let Some(af) = AudioFramePack::parse(d) {
            aux_a.insert(af.pts, d.to_vec());
        }
    }
    let mut aux_v = HashMap::new();
    for p in &rep.pes[&PID_AUX_V] {
        let d = &p.data[6..];
        if let Some(vf) = VideoFramePack::parse(d) {
            aux_v.insert(vf.dts, d.to_vec());
        }
    }
    Extracted { pics, audio, aux_a, aux_v }
}

/// Group pictures into Pack-Units: a pack starts at every I/P picture and holds at most 3
/// pictures. The first pack starts at the first I picture.
fn build_packs(ex: &Extracted) -> Vec<PackUnit> {
    let first_i = ex.pics.iter().position(|p| p.typ == 1).expect("an I picture in the chunk");
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for i in first_i..ex.pics.len() {
        let t = ex.pics[i].typ;
        match groups.last_mut() {
            Some(g) if t == 3 && g.len() < 3 => g.push(i),
            _ => groups.push(vec![i]),
        }
    }
    let mut packs = Vec::new();
    for g in groups {
        let pts1 = g.iter().map(|&i| ex.pics[i].pts).min().unwrap();
        let pts2 = g.iter().map(|&i| ex.pics[i].pts).max().unwrap() + 3003;
        let mut pu = PackUnit::default();
        for &i in &g {
            pu.pes_v.push(ex.pics[i].pes.clone());
        }
        let first = &ex.pics[g[0]];
        pu.aux_v = ex.aux_v.get(&first.dts).cloned().unwrap_or_else(|| {
            VideoFramePack::new((first.dts as f64 / 300.3) as u32, g.len() as u8, first.typ, first.vbv as u16, first.dts).to_bytes()
        });
        let mut first_pts = None;
        for (pts, pes) in &ex.audio {
            if (pts1..pts2).contains(pts) {
                first_pts.get_or_insert(*pts);
                pu.pes_a.push(pes.clone());
            }
        }
        if let Some(fp) = first_pts {
            pu.aux_a = ex.aux_a.get(&fp).cloned().unwrap_or_else(|| {
                AudioFramePack {
                    etn: (first.dts as f64 / 300.3) as u32,
                    mute_frames: 0,
                    n_aau: pu.pes_a.len() as u8,
                    pts: fp,
                    compensation: 0,
                    mode: AudioFramePack::DEFAULT_MODE,
                }
                .to_bytes()
                .to_vec()
            });
        }
        packs.push(pu);
    }
    packs
}

/// Record the Pack-Units on a synthetic tape, each placed at its `DTS - vbv_delay` position.
fn record(ex: &Extracted, packs: &[PackUnit]) -> (Vec<Hd2TrackIn>, i64) {
    let mut enc = Hd2Encoder::new(0x4000);
    let first = ex.pics.iter().find(|p| p.typ == 1).unwrap();
    let base = first.dts as i64 - first.vbv;
    let mut late_max = 0i64;
    for pu in packs {
        let h = VideoFramePack::parse(&pu.aux_v).unwrap();
        let sbs_before = (pu.aux_a.len().div_ceil(94)
            + pu.pes_a.iter().map(|p| p.len().div_ceil(95)).sum::<usize>()
            + pu.aux_v.len().div_ceil(94)) as u64;
        let want_ticks = (h.dts as i64 - h.vbv_delay as i64 - base) as f64;
        let want = time_slot(2.0 + want_ticks / 300.3).saturating_sub(sbs_before);
        let before = enc.slot();
        enc.pad_to_slot(want);
        late_max = late_max.max(before as i64 - want as i64);
        enc.push_pack_unit(pu);
    }
    let mut tracks = enc.take_tracks();
    tracks.extend(enc.finish());
    (tracks, late_max)
}

fn tool(env: &str, name: &str, win: &str) -> Option<String> {
    if let Ok(p) = std::env::var(env) {
        return Some(p);
    }
    for cand in [name.to_string(), win.to_string()] {
        if Command::new(&cand).arg("-version").output().map(|o| o.status.success()).unwrap_or(false) {
            return Some(cand);
        }
    }
    None
}

fn ffmpeg_errors(path: &Path) -> Option<String> {
    let ff = tool("FFMPEG", "ffmpeg", "C:/Users/Jonas/Desktop/ffmpeg/ffmpeg.exe")?;
    let o = Command::new(ff).args(["-v", "error", "-i"]).arg(path).args(["-f", "null", "-"]).output().ok()?;
    Some(String::from_utf8_lossy(&o.stderr).trim().to_string())
}

fn scenario(label: &str, packs: &[PackUnit], tracks: Vec<Hd2TrackIn>, dir: &Path, damage: bool) {
    let mut kept = Vec::new();
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    for (i, mut t) in tracks.into_iter().enumerate() {
        if damage {
            if i % 16 == (i / 16 * 5 + 3) % 16 {
                continue; // one whole track per unit
            }
            for _ in 0..2 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let s = (rng % 139) as usize;
                t.good[s] = false;
                t.rows[s] = [0x55; 111];
            }
        }
        kept.push(t);
    }
    let out_path = dir.join(format!("{label}.m2t"));
    let mut w = M2tWriter::create(&out_path, TsMuxConfig::hd2_1080i60()).unwrap();
    for t in kept {
        w.push_track(t).unwrap();
    }
    let pipe = w.finish().unwrap();
    let units_failed: u32 = pipe.units.iter().map(|u| u.cw_failed).sum();
    let recovered: u32 = pipe.units.iter().map(|u| u.rows_recovered).sum();
    println!(
        "[{label}] units={} cw_failed={units_failed} rows_recovered={recovered} demux={:?}\n[{label}] mux={:?}",
        pipe.units.len(),
        pipe.demux.stats,
        pipe.mux.stats
    );
    assert_eq!(units_failed, 0);

    let data = std::fs::read(&out_path).unwrap();
    let rep = analyze(&data);
    assert_eq!(rep.sync_errors, 0);
    assert_eq!(rep.cc_errors, 0, "continuity counter errors");

    // Bit-exact elementary streams.
    let exp_v: Vec<&Vec<u8>> = packs.iter().flat_map(|p| p.pes_v.iter()).collect();
    let exp_a: Vec<&Vec<u8>> = packs.iter().flat_map(|p| p.pes_a.iter()).collect();
    let got_v: Vec<&Vec<u8>> = rep.pes[&PID_VIDEO].iter().map(|p| &p.data).collect();
    let got_a: Vec<&Vec<u8>> = rep.pes[&PID_AUDIO].iter().map(|p| &p.data).collect();
    assert_eq!(got_v.len(), exp_v.len(), "video PES count");
    assert_eq!(got_a.len(), exp_a.len(), "audio PES count");
    assert!(got_v == exp_v, "video PES differ");
    assert!(got_a == exp_a, "audio PES differ");
    let es_v: usize = got_v.iter().map(|p| p.len()).sum();
    println!("[{label}] {} pictures ({} bytes), {} audio frames bit-exact", got_v.len(), es_v, got_a.len());
    // AUX PES = recorded packs behind a BF header.
    let exp_av: Vec<&Vec<u8>> = packs.iter().map(|p| &p.aux_v).collect();
    let got_av: Vec<&[u8]> = rep.pes[&PID_AUX_V].iter().map(|p| &p.data[6..]).collect();
    assert_eq!(got_av.len(), exp_av.len());
    assert!(got_av.iter().zip(&exp_av).all(|(g, e)| g == &e.as_slice()), "AUX-V differ");
    let exp_aa: Vec<&Vec<u8>> = packs.iter().filter(|p| !p.aux_a.is_empty()).map(|p| &p.aux_a).collect();
    let got_aa: Vec<&[u8]> = rep.pes[&PID_AUX_A].iter().map(|p| &p.data[6..]).collect();
    assert!(got_aa.len() == exp_aa.len() && got_aa.iter().zip(&exp_aa).all(|(g, e)| g == &e.as_slice()), "AUX-A differ");

    // PCR: monotonic, <= 40 ms; PAT/PMT/SIT cadence.
    let mut worst = 0u64;
    for w in rep.pcrs.windows(2) {
        assert!(w[1].1 > w[0].1, "PCR must increase");
        worst = worst.max(w[1].1 - w[0].1);
    }
    assert!(worst <= 40 * 27_000, "PCR interval {} ms", worst / 27_000);
    let pcr_at = |i: usize| -> u64 {
        let k = rep.pcrs.partition_point(|&(pi, _, _)| pi <= i).max(1) - 1;
        rep.pcrs[k].1
    };
    for pid in [0u16, 0x81, 0x1F] {
        let idx = &rep.psi_pkts[&pid];
        let gap = idx.windows(2).map(|w| pcr_at(w[1]) - pcr_at(w[0])).max().unwrap_or(0);
        println!("[{label}] PID {pid:#x}: {} sections, max gap {} ms", idx.len(), gap / 27_000);
        assert!(gap <= 100 * 27_000 + 27_000);
    }
    let avg_err = pipe.mux.stats.sum_timing_err_90k as f64 / pipe.mux.stats.timed_pictures.max(1) as f64 / 90.0;
    println!(
        "[{label}] picture start vs DTS-vbv: mean {avg_err:.2} ms, max |err| {:.2} ms over {} pictures; PCR max interval {:.2} ms",
        pipe.mux.stats.max_timing_err_90k as f64 / 90.0,
        pipe.mux.stats.timed_pictures,
        worst as f64 / 27_000.0
    );
    assert_eq!(pipe.mux.stats.anchors, 1);
    assert!(pipe.mux.stats.max_timing_err_90k < 90 * 100, "tape timing wanders more than 100 ms");

    match ffmpeg_errors(&out_path) {
        Some(e) => {
            println!("[{label}] ffmpeg -v error: {:?}", e);
            assert!(e.is_empty(), "ffmpeg reported errors:\n{e}");
        }
        None => println!("[{label}] ffmpeg not found, skipped"),
    }
}

fn run_chunk(name: &str, first_packet: u64, bytes: usize) {
    let Some(path) = ref_path() else {
        eprintln!("reference recording not found, skipping {name}");
        return;
    };
    let dir = std::env::temp_dir().join(format!("dvrf-hdv-test-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let chunk = read_chunk(&path, first_packet, bytes);
    let rep = analyze(&chunk);
    let ex = extract(&rep);
    let packs = build_packs(&ex);
    let (tracks, late) = record(&ex, &packs);
    println!(
        "[{name}] {} pictures -> {} pack units -> {} tracks ({} ECC units); worst placement lateness {} SBs",
        ex.pics.len(),
        packs.len(),
        tracks.len(),
        tracks.len() / 16,
        late
    );
    // Keep the matching reference slice for comparison with ffmpeg tools.
    std::fs::write(dir.join("ref_chunk.m2t"), &chunk).unwrap();
    if let Some(e) = ffmpeg_errors(&dir.join("ref_chunk.m2t")) {
        println!("[{name}] (reference chunk itself: ffmpeg -v error -> {} bytes of messages)", e.len());
    }
    scenario(&format!("{name}-clean"), &packs, tracks.clone(), &dir, false);
    scenario(&format!("{name}-damaged"), &packs, tracks, &dir, true);
    println!("[{name}] outputs in {}", dir.display());
}

#[test]
fn reference_start_of_capture() {
    run_chunk("head", 0, 8_000_000);
}

#[test]
fn reference_mid_capture() {
    run_chunk("mid", 26_595_745, 8_000_000);
}
