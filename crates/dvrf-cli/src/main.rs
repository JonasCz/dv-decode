use std::path::PathBuf;
use std::time::Instant;

use dvrf_core::format::{DvSd, Hdv2, SectorKind, System};
use dvrf_core::detect::DetectedFormat;
use dvrf_core::pipeline::{Decoder, DecoderConfig, TrackOutput};
use dvrf_core::track::RowStatus;
use dvrf_io::source::{RawFileSource, SampleFormat};

struct Args {
    input: PathBuf,
    fs: f64,
    fmt: SampleFormat,
    system: System,
    /// HDV HD2 (1080i): Some(frame-rate family)
    hdv: Option<System>,
    /// --pal/--hdv/--hdv50 given: force that format instead of auto-detecting
    force: bool,
    hysteresis: usize,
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
    eprintln!("usage: dvrf analyze|decode <input> [-o out.dv] [--fs HZ] [--format s16|u8|s8|f32] [--pal] [--hdv|--hdv50] [--hysteresis N] [--tracks N] [--skip SEC] [--eq-init F] [--eq-save F] [-j THREADS] [-v]");
    std::process::exit(2)
}

fn parse() -> (String, Args) {
    let mut it = std::env::args().skip(1);
    let cmd = it.next().unwrap_or_else(|| usage());
    let mut input = None;
    let mut fs = 80e6;
    let mut fmt = None;
    let mut system = System::Sd525_60;
    let mut hdv = None;
    let mut force = false;
    let mut hysteresis = 20usize;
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
            "--pal" => {
                system = System::Sd625_50;
                force = true
            }
            "--ntsc" => force = true,
            "--hdv" => {
                hdv = Some(System::Sd525_60);
                force = true
            }
            "--hdv50" => {
                hdv = Some(System::Sd625_50);
                force = true
            }
            "--hysteresis" => hysteresis = it.next().and_then(|v| v.parse().ok()).unwrap_or_else(|| usage()),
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
    (cmd, Args { input, fs, fmt, system, hdv, force, hysteresis, max_tracks, skip_s, verbose, threads, output, snr_db, no_chase, no_soft_outer, eq_init, eq_save })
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
            SectorKind::Main => 4,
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
            "track {:5} [{}] @{:.6}s abst {:?} trp {:?} seq {:?} | V good {:3}/149 fail {:3} (raw clean {:3}/{:3}, syncs {:3}) | A good {:2}/14 | S {:2}/{:2} | sps {:.5}",
            o.index,
            o.detected_format.name(),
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

#[derive(Default)]
struct Hd2Totals {
    tracks: usize,
    rows: usize,
    clean: usize,
    inner: usize,
    failed: usize,
    missing: usize,
    complete: usize,
    with_abst: usize,
    with_trp: usize,
    raw_clean: usize,
    raw_expected: usize,
    id_mismatch: usize,
    sub_ok: usize,
    sub_rows: usize,
    trp_seq: Vec<Option<u8>>,
    owp: std::collections::BTreeMap<u8, usize>,
    ftyp: std::collections::BTreeMap<u8, usize>,
}

fn account_hd2(t: &mut Hd2Totals, o: &TrackOutput, a: &Args) {
    let h = o.hd2.as_ref().expect("hd2 track");
    t.tracks += 1;
    let (mut c, mut i, mut f, mut m) = (0, 0, 0, 0);
    for st in h.status.iter() {
        match st {
            RowStatus::Clean => c += 1,
            RowStatus::InnerCorrected(_) => i += 1,
            RowStatus::Missing => m += 1,
            _ => f += 1,
        }
    }
    t.rows += h.status.len();
    t.clean += c;
    t.inner += i;
    t.failed += f;
    t.missing += m;
    if f + m == 0 {
        t.complete += 1;
    }
    t.with_abst += h.abst.is_some() as usize;
    t.with_trp += h.trp.is_some() as usize;
    t.raw_clean += o.report.main.clean;
    t.raw_expected += o.report.main.expected;
    t.id_mismatch += h.id_mismatch;
    t.sub_ok += h.subcode.iter().filter(|s| s.is_some()).count();
    t.sub_rows += 12;
    t.trp_seq.push(h.trp);
    if let Some(v) = h.owp {
        *t.owp.entry(v).or_default() += 1;
    }
    if let Some(v) = h.ftyp {
        *t.ftyp.entry(v).or_default() += 1;
    }
    if a.verbose || t.tracks <= 12 || t.tracks % 100 == 0 {
        let r = &o.report;
        println!(
            "track {:5} [{}] @{:.6}s abst {:?} trp {:?} ftyp {:?} owp {:?} | M good {:3}/139 clean {:3} corr {:3} fail {:3} miss {:3} (raw clean {:3}/{:3}, syncs {:3}, idmis {}) | S {:2}/12 | sps {:.5}",
            o.index,
            o.detected_format.name(),
            o.span.start as f64 / a.fs + a.skip_s,
            h.abst,
            h.trp,
            h.ftyp,
            h.owp,
            h.good_rows(),
            c,
            i,
            f,
            m,
            r.main.clean,
            r.main.expected,
            r.main.found,
            h.id_mismatch,
            h.subcode.iter().filter(|s| s.is_some()).count(),
            r.video_sps
        );
    }
}

fn print_hd2_totals(t: &Hd2Totals) {
    let pct = |v: usize| 100.0 * v as f64 / t.rows.max(1) as f64;
    println!(
        "HD2 tracks {}: main rows {} | clean {} ({:.1}%) inner-corrected {} ({:.1}%) FAILED {} ({:.1}%) missing {} ({:.1}%) | complete tracks {}/{} | raw clean (pre-ECC) {:.1}% | ID1 mismatches {}",
        t.tracks,
        t.rows,
        t.clean,
        pct(t.clean),
        t.inner,
        pct(t.inner),
        t.failed,
        pct(t.failed),
        t.missing,
        pct(t.missing),
        t.complete,
        t.tracks,
        100.0 * t.raw_clean as f64 / t.raw_expected.max(1) as f64,
        t.id_mismatch
    );
    println!(
        "tracks with ABST {}/{} | with trp {}/{} | subcode blocks ok {}/{} | OWP {:?} | Ftyp {:?}",
        t.with_abst, t.tracks, t.with_trp, t.tracks, t.sub_ok, t.sub_rows, t.owp, t.ftyp
    );
    let seq: Vec<String> = t.trp_seq.iter().take(40).map(|v| v.map(|x| x.to_string()).unwrap_or("-".into())).collect();
    println!("trp sequence (first 40): {}", seq.join(" "));
}


/// Per-segment SD output: assembler + optional .dv writer.
struct SdOut {
    asm: dvrf_core::assemble::TapeAssembler,
    writer: Option<dvrf_io::dv::DvWriter>,
    path: Option<PathBuf>,
    system: System,
    frame_buf: Vec<u8>,
    frame_bad: [usize; 4], // frames, frames with any bad block, bad video blocks, missing tracks
}

impl SdOut {
    fn new(system: System, path: Option<PathBuf>) -> Self {
        let writer = path.as_ref().map(|p| dvrf_io::dv::DvWriter::create(p).expect("create output"));
        SdOut {
            asm: dvrf_core::assemble::TapeAssembler::new(system, dvrf_core::track::DecodeOptions::default()),
            writer,
            path,
            system,
            frame_buf: vec![0u8; dvrf_core::dif::frame_bytes(system)],
            frame_bad: [0; 4],
        }
    }

    fn write_frame(&mut self, f: Vec<Option<dvrf_core::track::DecodedTrack>>, first: bool) {
        if let Some(w) = self.writer.as_mut() {
            let present = f.iter().filter(|s| s.is_some()).count();
            if first && present < f.len() / 2 {
                return; // partial frame at stream start
            }
            let refs: Vec<Option<&dvrf_core::track::DecodedTrack>> = f.iter().map(|s| s.as_ref()).collect();
            let rep = dvrf_core::dif::build_frame(&refs, self.system, &mut self.frame_buf);
            self.frame_bad[0] += 1;
            if rep.total_bad() > 0 {
                self.frame_bad[1] += 1;
            }
            self.frame_bad[2] += rep.bad_video;
            if std::env::var("DVRF_FRAMEREP").is_ok() && rep.total_bad() > 0 {
                println!("frame {}: {:?}", self.frame_bad[0] - 1, rep);
            }
            self.frame_bad[3] += rep.missing_tracks;
            w.write_frame(&self.frame_buf).expect("write");
        }
    }

    fn push(&mut self, o: TrackOutput) {
        let mut fr = Vec::new();
        self.asm.push_pass(o.blocks, &o.track, &mut fr);
        for f in fr {
            let first = self.frame_bad[0] == 0;
            self.write_frame(f.tracks, first);
        }
    }

    fn finish(mut self) {
        let mut fr = Vec::new();
        self.asm.finish(&mut fr);
        for f in fr {
            self.write_frame(f.tracks, false);
        }
        if let Some(w) = self.writer.take() {
            w.finish().expect("flush");
            println!(
                "wrote {} frames to {} ({} with errors, {} bad video blocks, {} missing tracks, {} passes placed by prediction)",
                self.frame_bad[0],
                self.path.as_ref().unwrap().display(),
                self.frame_bad[1],
                self.frame_bad[2],
                self.frame_bad[3],
                self.asm.predicted_passes
            );
        }
    }
}

/// Output path of segment `seg`: the given path for segment 0, `<stem>_NNNN.<ext>` after.
fn segment_path(base: &std::path::Path, seg: u32) -> PathBuf {
    if seg == 0 {
        return base.to_path_buf();
    }
    let stem = base.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let ext = base.extension().map(|s| format!(".{}", s.to_string_lossy())).unwrap_or_default();
    base.with_file_name(format!("{stem}_{seg:04}{ext}"))
}

struct SegInfo {
    segment: u32,
    fmt: DetectedFormat,
    first: u64,
    last: u64,
    t0: f64,
    t1: f64,
    tracks: usize,
    junk: usize,
}

fn analyze(a: &Args, dv_out: Option<PathBuf>) {
    if a.hdv.is_some() && dv_out.is_some() {
        eprintln!("decode output (.m2t) is not implemented for HDV yet; use `analyze --hdv`");
        std::process::exit(2);
    }
    let mut cfg = if a.force {
        let fmt: std::sync::Arc<dyn dvrf_core::format::TrackFormat> = match a.hdv {
            Some(system) => std::sync::Arc::new(Hdv2 { system }),
            None => std::sync::Arc::new(DvSd { system: a.system }),
        };
        DecoderConfig::with_format(a.fs, fmt)
    } else {
        DecoderConfig::auto(a.fs)
    };
    cfg.detect.hysteresis = a.hysteresis;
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
    let mut t2 = Hd2Totals::default();
    let mut dump = std::env::var("DVRF_DUMP").ok().map(|p| std::io::BufWriter::new(std::fs::File::create(p).expect("create dump")));
    let mut sdout: Option<SdOut> = None;
    let mut segs: Vec<SegInfo> = Vec::new();
    let t0 = Instant::now();
    let mut samples = 0u64;
    let mut t_read = 0u64 as u128;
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
            let tsec = |s: u64| s as f64 / a.fs + a.skip_s;
            if let Some((from, to)) = o.format_change {
                println!("== segment {} starts at track {} @{:.4}s: {} -> {}", o.segment, o.index, tsec(o.span.start), from.name(), to.name());
                if let Some(s) = segs.last_mut() {
                    let _ = s;
                }
            }
            if segs.last().is_none_or(|s| s.segment != o.segment) {
                segs.push(SegInfo { segment: o.segment, fmt: o.active_format, first: o.index, last: o.index, t0: tsec(o.span.start), t1: tsec(o.span.end), tracks: 0, junk: 0 });
            }
            {
                let s = segs.last_mut().unwrap();
                s.last = o.index;
                s.t1 = tsec(o.span.end);
                s.tracks += 1;
                if o.detected_format == DetectedFormat::Unknown {
                    s.junk += 1;
                }
            }
            if o.hd2.is_some() {
                account_hd2(&mut t2, &o, a);
            } else {
                account(&mut t, &o, a);
            }
            if let Some(w) = dump.as_mut() {
                dump_track(w, &o);
            }
            if o.hd2.is_none() {
                let system = o.active_format.sd_system().unwrap_or(a.system);
                if o.format_change.is_some() || sdout.is_none() {
                    if let Some(prev) = sdout.take() {
                        prev.finish();
                    }
                    sdout = Some(SdOut::new(system, dv_out.as_ref().map(|p| segment_path(p, o.segment))));
                }
                sdout.as_mut().unwrap().push(o);
            } else if o.format_change.is_some() {
                if let Some(prev) = sdout.take() {
                    prev.finish();
                }
            }
            t.tm[3] += te.elapsed().as_micros() as u64;
            if t.tracks + t2.tracks >= a.max_tracks {
                break 'outer;
            }
        }
        if n == 0 {
            break;
        }
    }
    if let Some(s) = sdout.take() {
        s.finish();
    }
    let el = t0.elapsed().as_secs_f64();
    let sig = samples as f64 / a.fs;
    println!("segments: {}", segs.len());
    for s in &segs {
        println!(
            "  segment {}: tracks {}..{} ({} tracks, {} junk) {:.3}s..{:.3}s  {}",
            s.segment,
            s.first,
            s.last,
            s.tracks,
            s.junk,
            s.t0,
            s.t1,
            s.fmt.name()
        );
    }
    if t2.tracks > 0 {
        print_hd2_totals(&t2);
    }
    if t2.tracks > 0 && t.tracks == 0 {
        println!("time {:.2}s for {:.2}s of signal ({:.2}x realtime)", el, sig, sig / el);
        for (h, rc) in dec.read_channels().iter().enumerate() {
            println!("head {h} target {:?} | blocks trained after correction: {}", rc.design().target, rc.corrected_trained);
        }
        if let Some(p) = &a.eq_save {
            std::fs::write(p, dec.read_channel().design().to_text()).expect("write --eq-save");
        }
        return;
    }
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
