use std::path::PathBuf;
use std::time::Instant;

use dvrf_core::format::{DvSd, SectorKind, System};
use dvrf_core::pipeline::{Decoder, DecoderConfig, TrackOutput};
use dvrf_core::track::RowStatus;
use dvrf_io::source::{RawFileSource, SampleFormat};

struct Args {
    input: PathBuf,
    fs: f64,
    fmt: SampleFormat,
    system: System,
    max_tracks: usize,
    skip_s: f64,
    verbose: bool,
    threads: usize,
}

fn usage() -> ! {
    eprintln!("usage: dvrf analyze <input> [--fs HZ] [--format s16|u8|s8|f32] [--pal] [--tracks N] [--skip SEC] [-j THREADS] [-v]");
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
    let mut threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(16);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--fs" => fs = it.next().and_then(|v| v.parse().ok()).unwrap_or_else(|| usage()),
            "--format" => fmt = Some(it.next().and_then(|v| SampleFormat::parse(&v)).unwrap_or_else(|| usage())),
            "--pal" => system = System::Sd625_50,
            "--tracks" => max_tracks = it.next().and_then(|v| v.parse().ok()).unwrap_or_else(|| usage()),
            "--skip" => skip_s = it.next().and_then(|v| v.parse().ok()).unwrap_or_else(|| usage()),
            "-v" => verbose = true,
            "-j" | "--threads" => threads = it.next().and_then(|v| v.parse().ok()).unwrap_or_else(|| usage()),
            _ if input.is_none() => input = Some(PathBuf::from(a)),
            _ => usage(),
        }
    }
    let input = input.unwrap_or_else(|| usage());
    let fmt = fmt.or_else(|| SampleFormat::from_path(&input)).unwrap_or(SampleFormat::S16);
    (cmd, Args { input, fs, fmt, system, max_tracks, skip_s, verbose, threads })
}

fn main() {
    let (cmd, args) = parse();
    match cmd.as_str() {
        "analyze" => analyze(&args),
        _ => usage(),
    }
}

#[derive(Default)]
struct Totals {
    tracks: usize,
    rows: usize,
    clean: usize,
    inner: usize,
    outer: usize,
    failed: usize,
    complete: usize,
    arows: usize,
    agood: usize,
    acomplete: usize,
    raw_clean: usize,
    raw_rows: usize,
    tm: [u64; 4],
}

fn account(t: &mut Totals, o: &TrackOutput, a: &Args) {
    t.tracks += 1;
    let mut fails = 0;
    for st in o.track.video.status.iter() {
        t.rows += 1;
        match st {
            RowStatus::Clean => t.clean += 1,
            RowStatus::InnerCorrected(_) => t.inner += 1,
            RowStatus::OuterCorrected => t.outer += 1,
            _ => {
                t.failed += 1;
                fails += 1
            }
        }
    }
    if fails == 0 {
        t.complete += 1;
    }
    t.arows += o.track.audio.rows;
    t.agood += o.track.audio.good_rows();
    if o.track.audio.good_rows() == o.track.audio.rows {
        t.acomplete += 1;
    }
    t.raw_clean += o.report.video.clean;
    t.raw_rows += o.report.video.expected;
    for q in 0..3 {
        t.tm[q] += o.report.timing_us[q] as u64;
    }
    if a.verbose || t.tracks <= 12 || t.tracks % 200 == 0 || fails > 0 {
        let r = &o.report;
        println!(
            "track {:5} @{:.4}s trp {:?} seq {:?} | V good {:3}/149 fail {:3} (raw clean {:3}/{:3}, syncs {:3}) | A good {:2}/14 | S {:2}/{:2} | sps {:.5}",
            o.index,
            o.span.start as f64 / a.fs + a.skip_s,
            o.track.track_pair,
            o.track.seq,
            o.track.video.good_rows(),
            fails,
            r.video.clean,
            r.video.expected,
            r.video.found,
            o.track.audio.good_rows(),
            r.subcode.clean,
            r.subcode.expected,
            r.video_sps
        );
        if std::env::var("DVRF_DEBUG").is_ok() && fails > 0 {
            for (i, st) in o.track.video.status.iter().enumerate() {
                if st.good() {
                    continue;
                }
                let syb = 19 + i as u8;
                if let Some(b) = o.blocks.iter().find(|b| b.kind == SectorKind::Video && b.syb == syb) {
                    println!("   bad syb {syb:3} {:?} pos {:.1} score {:.2} id {:?}", st, b.pos, b.sync_score, b.id_status);
                } else {
                    println!("   bad syb {syb:3} no block");
                }
            }
        }
    }
}

fn analyze(a: &Args) {
    let fmt = DvSd { system: a.system };
    let mut cfg = DecoderConfig::new(a.fs, fmt);
    cfg.threads = a.threads;
    let mut dec = Decoder::new(cfg);
    let mut src = RawFileSource::open(&a.input, a.fmt).expect("open input");
    src.seek_sample((a.skip_s * a.fs) as u64).unwrap();
    let mut chunk = vec![0f32; 1 << 20];
    let mut outs = Vec::new();
    let mut t = Totals::default();
    let t0 = Instant::now();
    let mut samples = 0u64;
    let mut t_read = 0u128;
    'outer: loop {
        let tr = Instant::now();
        let n = src.read(&mut chunk).unwrap();
        t_read += tr.elapsed().as_nanos();
        if n == 0 {
            dec.finish(&mut outs);
        } else {
            dec.push(&chunk[..n], &mut outs);
        }
        samples += n as u64;
        for o in outs.drain(..) {
            let te = Instant::now();
            account(&mut t, &o, a);
            t.tm[3] += te.elapsed().as_micros() as u64;
            if t.tracks >= a.max_tracks {
                break 'outer;
            }
        }
        if n == 0 {
            break;
        }
    }
    let el = t0.elapsed().as_secs_f64();
    let sig = samples as f64 / a.fs;
    println!(
        "tracks {}: video rows {} clean {} inner-corr {} outer-corr {} FAILED {} | complete video {}/{} | audio rows {}/{} complete {} | raw clean {:.1}%",
        t.tracks,
        t.rows,
        t.clean,
        t.inner,
        t.outer,
        t.failed,
        t.complete,
        t.tracks,
        t.agood,
        t.arows,
        t.acomplete,
        100.0 * t.raw_clean as f64 / t.raw_rows.max(1) as f64
    );
    let nt = t.tracks.max(1) as u64;
    let pf = dec.read_channel().prof;
    println!(
        "time {:.2}s for {:.2}s of signal ({:.2}x realtime) | per track: scan {} id {} decode {} us | blocks/track {} interp {} eq {} viterbi {} post {} us",
        el,
        sig,
        sig / el,
        t.tm[0] / nt,
        t.tm[1] / nt,
        t.tm[2] / nt,
        pf[4] / nt,
        pf[0] / nt / 1000,
        pf[1] / nt / 1000,
        pf[2] / nt / 1000,
        pf[3] / nt / 1000
    );
    println!("front end: read+convert {:.0} ms, hpf {} ms, segment {} ms, dispatch/inline {} ms", t_read as f64 / 1e6, dec.prof[0] / 1_000_000, dec.prof[1] / 1_000_000, dec.prof[2] / 1_000_000);
    println!("target {:?}", dec.read_channel().design().target);
}
