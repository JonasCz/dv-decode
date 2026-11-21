use std::path::PathBuf;
use std::time::Instant;

use dvrf_core::format::{DvSd, System, TrackFormat};
use dvrf_core::phy::hpf::Biquad;
use dvrf_core::phy::{ReadChannel, ReadConfig, TrackSegmenter, TrackSpan};
use dvrf_core::track::{DecodeOptions, DecodedTrack, RowStatus};
use dvrf_io::source::{RawFileSource, SampleFormat};

struct Args {
    input: PathBuf,
    fs: f64,
    fmt: SampleFormat,
    system: System,
    max_tracks: usize,
    skip_s: f64,
    verbose: bool,
}

fn usage() -> ! {
    eprintln!(
        "usage: dvrf analyze <input> [--fs HZ] [--format s16|u8|s8|f32] [--pal] [--tracks N] [--skip SEC] [-v]"
    );
    std::process::exit(2)
}

fn parse() -> (String, Args) {
    let mut it = std::env::args().skip(1);
    let cmd = it.next().unwrap_or_else(|| usage());
    let mut input = None;
    let mut fs = 80e6;
    let mut fmt = None;
    let mut system = System::Sd525_60;
    let mut max_tracks = usize::MAX;
    let mut skip_s = 0.0;
    let mut verbose = false;
    while let Some(a) = it.next() {
        match a.as_str() {
            "--fs" => fs = it.next().and_then(|v| v.parse().ok()).unwrap_or_else(|| usage()),
            "--format" => fmt = Some(it.next().and_then(|v| SampleFormat::parse(&v)).unwrap_or_else(|| usage())),
            "--pal" => system = System::Sd625_50,
            "--tracks" => max_tracks = it.next().and_then(|v| v.parse().ok()).unwrap_or_else(|| usage()),
            "--skip" => skip_s = it.next().and_then(|v| v.parse().ok()).unwrap_or_else(|| usage()),
            "-v" => verbose = true,
            _ if input.is_none() => input = Some(PathBuf::from(a)),
            _ => usage(),
        }
    }
    let input = input.unwrap_or_else(|| usage());
    let fmt = fmt.or_else(|| SampleFormat::from_path(&input)).unwrap_or(SampleFormat::S16);
    (cmd, Args { input, fs, fmt, system, max_tracks, skip_s, verbose })
}

fn main() {
    let (cmd, args) = parse();
    match cmd.as_str() {
        "analyze" => analyze(&args),
        _ => usage(),
    }
}

fn analyze(a: &Args) {
    let fmt = DvSd { system: a.system };
    let cfg = ReadConfig::new(a.fs);
    let sps = cfg.sps;
    let mut seg = TrackSegmenter::new(sps, fmt.track_bits());
    let mut rc = ReadChannel::new(cfg, Box::new(fmt));
    let mut src = RawFileSource::open(&a.input, a.fmt).expect("open input");
    let skip = (a.skip_s * a.fs) as u64;
    src.seek_sample(skip).unwrap();
    let mut hpf = Biquad::highpass(150e3, a.fs);
    // ring of filtered samples: keep everything from `base` on
    let mut hist: Vec<f32> = Vec::new();
    let mut base: u64 = 0;
    let mut chunk = vec![0f32; 1 << 20];
    let mut spans: Vec<TrackSpan> = Vec::new();
    let mut ntracks = 0usize;
    let mut blocks = Vec::new();
    let t0 = Instant::now();
    let mut samples_done = 0u64;
    let mut tot = [0usize; 4];
    let opts = DecodeOptions::default();
    let mut vt = [0usize; 6]; // rows, clean, inner-corr, outer-corr, failed, tracks fully ok
    let mut at = [0usize; 3];
    'outer: loop {
        let n = src.read(&mut chunk).unwrap();
        if n == 0 {
            seg.finish(&mut spans);
        }
        let c = &mut chunk[..n];
        hpf.process(c);
        hist.extend_from_slice(c);
        samples_done += n as u64;
        seg.push(c, &mut spans);
        for sp in spans.drain(..) {
            if sp.start < base {
                continue;
            }
            let s = (sp.start - base) as usize;
            let e = ((sp.end - base) as usize).min(hist.len());
            blocks.clear();
            let rep = rc.read_track(&hist[s..e], &mut blocks);
            ntracks += 1;
            let mut dt = DecodedTrack::from_blocks(&blocks);
            let before = dt.video.data.clone();
            dt.decode(&opts);
            if std::env::var("DVRF_ERRMAP").is_ok() {
                for (i, st) in dt.video.status.iter().enumerate() {
                    if *st != RowStatus::OuterCorrected { continue; }
                    let diffs: Vec<usize> = (0..85).filter(|&c| before[i][c] != dt.video.data[i][c]).collect();
                    let rel: Vec<String> = diffs.iter().map(|&c| format!("{:.1}", dt.video.rel[i][c].min(99.0))).collect();
                    let srel: f32 = { let mut v = blocks.iter().find(|b| b.kind == dvrf_core::format::SectorKind::Video && b.syb == 19 + i as u8).map(|b| b.rel[5..90].to_vec()).unwrap_or_default(); v.sort_by(|a,b| a.total_cmp(b)); v.get(v.len()/2).copied().unwrap_or(0.0) };
                    println!("   outer-fixed syb {:3}: {} byte errs at {:?} (median row rel {:.2})", 19 + i, diffs.len(), diffs, srel);
                    let _ = rel;
                }
            }
            let mut fails = 0;
            for st in dt.video.status.iter() {
                vt[0] += 1;
                match st {
                    RowStatus::Clean => vt[1] += 1,
                    RowStatus::InnerCorrected(_) => vt[2] += 1,
                    RowStatus::OuterCorrected => vt[3] += 1,
                    _ => { vt[4] += 1; fails += 1; }
                }
            }
            if fails == 0 { vt[5] += 1; }
            if std::env::var("DVRF_DEBUG").is_ok() && fails > 0 && rc.is_trained() {
                for (i, st) in dt.video.status.iter().enumerate() {
                    if st.good() { continue; }
                    let syb = 19 + i as u8;
                    if let Some(b) = blocks.iter().find(|b| b.kind == dvrf_core::format::SectorKind::Video && b.syb == syb) {
                        let low = b.rel[5..90].iter().filter(|r| **r < 1.0).count();
                        let mut fl = String::new();
                        for c in 0..17 { let m = b.rel[5+c*5..10+c*5].iter().cloned().fold(f32::INFINITY, f32::min); fl.push(if m < 0.5 {'X'} else if m < 2.0 {'x'} else {'.'}); }
                        println!("   bad syb {syb:3} {:?} pos {:.1} score {:.2} id {:?} low-rel bytes {low:2} map {fl}", st, b.pos, b.sync_score, b.id_status);
                    } else { println!("   bad syb {syb:3} no block"); }
                }
            }
            at[0] += dt.audio.rows; at[1] += dt.audio.good_rows();
            if dt.audio.good_rows() == dt.audio.rows { at[2] += 1; }
            tot[0] += rep.video.expected;
            tot[1] += rep.video.clean;
            tot[2] += rep.audio.clean + rep.subcode.clean;
            tot[3] += rep.audio.expected + rep.subcode.expected;
            if a.verbose || ntracks <= 20 || ntracks % 100 == 0 {
                println!(
                    "track {:5} @{:.4}s len {:6} trp {:?} seq {:?} Vgood {:3} Agood {:2} outerfix {:4}: hits {:3} | A {:2}/{:2} id{:2} | V {:3}/{:3} id{:3} found{:3} | S {:2}/{:2} | mse {:.4} sps {:.5} {}",
                    ntracks,
                    (sp.start + skip) as f64 / a.fs,
                    e - s,
                    dt.track_pair, dt.seq, dt.video.good_rows(), dt.audio.good_rows(), dt.video.outer_fixes,
                    rep.sync_hits,
                    rep.audio.clean,
                    rep.audio.expected,
                    rep.audio.id_ok,
                    rep.video.clean,
                    rep.video.expected,
                    rep.video.id_ok,
                    rep.video.found,
                    rep.subcode.clean,
                    rep.subcode.expected,
                    rep.eq_mse,
                    rep.video_sps,
                    if rc.is_trained() { "" } else { "(bootstrap)" }
                );
            }
            if ntracks >= a.max_tracks {
                break 'outer;
            }
        }
        // drop consumed history, keep last ~2 track lengths
        let keep = (2.5 * fmt.track_bits() as f64 * sps) as usize;
        if hist.len() > 2 * keep {
            let drop = hist.len() - keep;
            hist.drain(..drop);
            base += drop as u64;
        }
        if n == 0 {
            break;
        }
    }
    let el = t0.elapsed().as_secs_f64();
    println!(
        "tracks {ntracks}, video clean {}/{} ({:.1}%), audio+subcode clean {}/{}; {:.2}s for {:.2}s of signal ({:.2}x realtime)",
        tot[1],
        tot[0],
        100.0 * tot[1] as f64 / tot[0].max(1) as f64,
        tot[2],
        tot[3],
        el,
        samples_done as f64 / a.fs,
        samples_done as f64 / a.fs / el
    );
    println!(
        "video rows {}: clean {} inner-corrected {} outer-corrected {} FAILED {} | tracks with complete video {}/{} | audio rows ok {}/{} complete {}",
        vt[0], vt[1], vt[2], vt[3], vt[4], vt[5], ntracks, at[1], at[0], at[2]
    );
    let d = rc.design();
    println!("target {:?}", d.target);
}
