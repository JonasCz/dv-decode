use std::path::PathBuf;
use std::time::Instant;

use dvrf_core::format::{DvSd, System, TrackFormat};
use dvrf_core::phy::hpf::Biquad;
use dvrf_core::phy::{ReadChannel, ReadConfig, TrackSegmenter, TrackSpan};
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
            tot[0] += rep.video.expected;
            tot[1] += rep.video.clean;
            tot[2] += rep.audio.clean + rep.subcode.clean;
            tot[3] += rep.audio.expected + rep.subcode.expected;
            if a.verbose || ntracks <= 20 || ntracks % 100 == 0 {
                println!(
                    "track {:5} @{:.4}s len {:6}: hits {:3} | A {:2}/{:2} id{:2} | V {:3}/{:3} id{:3} found{:3} | S {:2}/{:2} | mse {:.4} sps {:.5} {}",
                    ntracks,
                    (sp.start + skip) as f64 / a.fs,
                    e - s,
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
    let d = rc.design();
    println!("target {:?}", d.target);
}
