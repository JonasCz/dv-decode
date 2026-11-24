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
    output: Option<PathBuf>,
    snr_db: Option<f64>,
    no_chase: bool,
    no_soft_outer: bool,
    eq_init: Option<PathBuf>,
    eq_save: Option<PathBuf>,
}

fn usage() -> ! {
    eprintln!("usage: dvrf analyze|decode <input> [-o out.dv] [--fs HZ] [--format s16|u8|s8|f32] [--pal] [--tracks N] [--skip SEC] [--eq-init F] [--eq-save F] [-j THREADS] [-v]");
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
    let mut output = None;
    let mut snr_db = None;
    let mut no_chase = false;
    let mut no_soft_outer = false;
    let mut eq_init = None;
    let mut eq_save = None;
    let mut threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(16);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--fs" => fs = it.next().and_then(|v| v.parse().ok()).unwrap_or_else(|| usage()),
            "--format" => fmt = Some(it.next().and_then(|v| SampleFormat::parse(&v)).unwrap_or_else(|| usage())),
            "--pal" => system = System::Sd625_50,
            "--tracks" => max_tracks = it.next().and_then(|v| v.parse().ok()).unwrap_or_else(|| usage()),
            "--skip" => skip_s = it.next().and_then(|v| v.parse().ok()).unwrap_or_else(|| usage()),
            "-v" => verbose = true,
            "--snr" => snr_db = it.next().and_then(|v| v.parse().ok()),
            "--no-chase" => no_chase = true,
            "--eq-init" => eq_init = it.next().map(PathBuf::from),
            "--eq-save" => eq_save = it.next().map(PathBuf::from),
            "--no-soft-outer" => no_soft_outer = true,
            "-o" => output = Some(PathBuf::from(it.next().unwrap_or_else(|| usage()))),
            "-j" | "--threads" => threads = it.next().and_then(|v| v.parse().ok()).unwrap_or_else(|| usage()),
            _ if input.is_none() => input = Some(PathBuf::from(a)),
            _ => usage(),
        }
    }
    let input = input.unwrap_or_else(|| usage());
    let fmt = fmt.or_else(|| SampleFormat::from_path(&input)).unwrap_or(SampleFormat::S16);
    (cmd, Args { input, fs, fmt, system, max_tracks, skip_s, verbose, threads, output, snr_db, no_chase, no_soft_outer, eq_init, eq_save })
}

fn main() {
    let (cmd, args) = parse();
    match cmd.as_str() {
        "analyze" => analyze(&args, None),
        "decode" => {
            let out = args.output.clone().unwrap_or_else(|| args.input.with_extension("dv"));
            analyze(&args, Some(out))
        }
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

/// Append per-block waveform records (analysis dump, env DVRF_DUMP=file).
fn dump_track(w: &mut impl std::io::Write, o: &TrackOutput) {
    for b in o.blocks.iter() {
        let Some(wv) = b.wave.as_ref() else { continue };
        let kind = match b.kind {
            SectorKind::Audio => 0u8,
            SectorKind::Video => 1,
            SectorKind::Subcode => 2,
            SectorKind::Iti => 3,
        };
        let good = match b.kind {
            SectorKind::Video if (19..=167).contains(&b.syb) => o.track.video.status[(b.syb - 19) as usize].good(),
            SectorKind::Audio if (2..=15).contains(&b.syb) => o.track.audio.status[(b.syb - 2) as usize].good(),
            _ => b.inner_clean,
        };
        let mut h = Vec::new();
        h.extend_from_slice(&0xB10Cu32.to_le_bytes());
        h.extend_from_slice(&o.index.to_le_bytes());
        h.extend_from_slice(&o.track.abs_track.map(|v| v as i64).unwrap_or(-1).to_le_bytes());
        h.extend_from_slice(&[kind, b.syb, b.inner_clean as u8, good as u8]);
        h.extend_from_slice(&b.pos.to_le_bytes());
        h.extend_from_slice(&wv.r.to_le_bytes());
        h.extend_from_slice(&wv.k0.to_le_bytes());
        h.extend_from_slice(&(wv.y.len() as u32).to_le_bytes());
        h.extend_from_slice(&wv.a0.to_le_bytes());
        h.extend_from_slice(&(wv.a.len() as u32).to_le_bytes());
        h.extend_from_slice(&(wv.target.len() as u32).to_le_bytes());
        for v in wv.y.iter() {
            h.extend_from_slice(&v.to_le_bytes());
        }
        h.extend_from_slice(&wv.a);
        for v in wv.target.iter() {
            h.extend_from_slice(&v.to_le_bytes());
        }
        w.write_all(&h).unwrap();
    }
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
            "track {:5} @{:.4}s abst {:?} trp {:?} seq {:?} | V good {:3}/149 fail {:3} (raw clean {:3}/{:3}, syncs {:3}) | A good {:2}/14 | S {:2}/{:2} | sps {:.5}",
            o.index,
            o.span.start as f64 / a.fs + a.skip_s,
            o.track.abs_track,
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

fn analyze(a: &Args, dv_out: Option<PathBuf>) {
    let fmt = DvSd { system: a.system };
    let mut cfg = DecoderConfig::new(a.fs, fmt);
    cfg.threads = a.threads;
    cfg.ecc.inner_erasure_trials = !a.no_chase;
    cfg.ecc.soft_outer = !a.no_soft_outer;
    let mut dec = Decoder::new(cfg);
    if let Some(p) = &a.eq_init {
        let txt = std::fs::read_to_string(p).expect("read --eq-init");
        let d = dvrf_core::phy::eq::EqDesign::from_text(&txt).expect("parse --eq-init");
        dec.for_each_read_channel(|rc| rc.load_design(d.clone()));
    }
    let mut src = RawFileSource::open(&a.input, a.fmt).expect("open input");
    src.seek_sample((a.skip_s * a.fs) as u64).unwrap();
    let mut chunk = vec![0f32; 1 << 20];
    let mut outs = Vec::new();
    let mut t = Totals::default();
    let mut dump = std::env::var("DVRF_DUMP").ok().map(|p| std::io::BufWriter::new(std::fs::File::create(p).expect("create dump")));
    let mut asm = dvrf_core::assemble::TapeAssembler::new(a.system, dvrf_core::track::DecodeOptions::default());
    let mut writer = dv_out.as_ref().map(|p| dvrf_io::dv::DvWriter::create(p).expect("create output"));
    let mut frame_buf = vec![0u8; dvrf_core::dif::frame_bytes(a.system)];
    let mut frame_bad = [0usize; 4]; // frames, frames with any bad block, bad video blocks, missing tracks
    let mut write_frame = |f: Vec<Option<dvrf_core::track::DecodedTrack>>, frame_bad: &mut [usize; 4], first: bool| {
        if let Some(w) = writer.as_mut() {
            let present = f.iter().filter(|s| s.is_some()).count();
            if first && present < f.len() / 2 {
                return; // partial frame at stream start
            }
            let refs: Vec<Option<&dvrf_core::track::DecodedTrack>> = f.iter().map(|s| s.as_ref()).collect();
            let rep = dvrf_core::dif::build_frame(&refs, a.system, &mut frame_buf);
            frame_bad[0] += 1;
            if rep.total_bad() > 0 {
                frame_bad[1] += 1;
            }
            frame_bad[2] += rep.bad_video;
            if std::env::var("DVRF_FRAMEREP").is_ok() && rep.total_bad() > 0 {
                println!("frame {}: {:?}", frame_bad[0] - 1, rep);
            }
            frame_bad[3] += rep.missing_tracks;
            w.write_frame(&frame_buf).expect("write");
        }
    };
    let t0 = Instant::now();
    let mut samples = 0u64;
    let mut t_read = 0u128;
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    'outer: loop {
        let tr = Instant::now();
        let n = src.read(&mut chunk).unwrap();
        t_read += tr.elapsed().as_nanos();
        if let Some(snr) = a.snr_db {
            // white Gaussian noise relative to the chunk's AC RMS (simulates a worse tape)
            let c = &mut chunk[..n];
            let mean = c.iter().map(|v| *v as f64).sum::<f64>() / n.max(1) as f64;
            let rms = (c.iter().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>() / n.max(1) as f64).sqrt();
            let sigma = (rms * 10f64.powf(-snr / 20.0)) as f32;
            for v in c.iter_mut() {
                *v += sigma * gauss(&mut rng);
            }
        }
        if n == 0 {
            dec.finish(&mut outs);
        } else {
            dec.push(&chunk[..n], &mut outs);
        }
        samples += n as u64;
        for o in outs.drain(..) {
            let te = Instant::now();
            account(&mut t, &o, a);
            if let Some(w) = dump.as_mut() {
                dump_track(w, &o);
            }
            let mut fr = Vec::new();
            asm.push_pass(o.blocks, &o.track, &mut fr);
            for f in fr {
                let first = frame_bad[0] == 0;
                write_frame(f.tracks, &mut frame_bad, first);
            }
            t.tm[3] += te.elapsed().as_micros() as u64;
            if t.tracks >= a.max_tracks {
                break 'outer;
            }
        }
        if n == 0 {
            break;
        }
    }
    let mut fr = Vec::new();
    asm.finish(&mut fr);
    for f in fr {
        write_frame(f.tracks, &mut frame_bad, false);
    }
    drop(write_frame);
    if let Some(w) = writer.take() {
        w.finish().expect("flush");
        println!("wrote {} frames to {} ({} with errors, {} bad video blocks, {} missing tracks, {} passes placed by prediction)", frame_bad[0], dv_out.as_ref().unwrap().display(), frame_bad[1], frame_bad[2], frame_bad[3], asm.predicted_passes);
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
    for (h, rc) in dec.read_channels().iter().enumerate() {
        println!("head {h} target {:?} | blocks trained after correction: {}", rc.design().target, rc.corrected_trained);
    }
    if let Some(p) = &a.eq_save {
        std::fs::write(p, dec.read_channel().design().to_text()).expect("write --eq-save");
    }
}

fn gauss(s: &mut u64) -> f32 {
    let mut u = || {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let (u1, u2) = (u(), u());
    ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
}
