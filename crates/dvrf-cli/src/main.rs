use std::cell::RefCell;
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::rc::Rc;
use std::time::Instant;

use dvrf_core::format::{DvSd, Hdv2, SectorKind, System};
use dvrf_core::detect::DetectedFormat;
use dvrf_core::pipeline::{Decoder, DecoderConfig, TrackOutput};
use dvrf_core::hdv::{EccStats, TsMuxConfig};
use dvrf_core::phy::input::{Differentiator, InputDomain};
use dvrf_core::track::RowStatus;
use dvrf_core::track::hd2::Hd2Track;
use dvrf_io::source::{RawFileSource, SampleFormat};

mod sa;
mod trick;
mod viz;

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
    /// --input head|nrz; None = auto-detect from the signal statistics
    input_domain: Option<InputDomain>,
    /// --trickplay FILE: decode every sync block of each scan on its own, write them to FILE
    trickplay: Option<PathBuf>,
    /// --merge-trick FILE: blocks of a --trickplay run, placed per absolute track, merged in
    merge: Option<std::collections::BTreeMap<u32, Vec<dvrf_core::phy::reader::RawSyncBlock>>>,
    /// --scan-agnostic: place every sync block by its own ID (any tape speed or direction:
    /// trick play, slow, reverse) instead of decoding scan = track
    scan_agnostic: bool,
    /// --run-file FILE (scan-agnostic): keep all reads per track in FILE and assemble the
    /// output from it in tape order at the end (any direction of play, block-level merge of
    /// all reads); without it frames are written directly (forward play at the start)
    run_file: Option<PathBuf>,
}

impl Args {
    /// ECC options (shared by the decoder and the DV assembler).
    fn ecc(&self) -> dvrf_core::track::DecodeOptions {
        dvrf_core::track::DecodeOptions { inner_erasure_trials: !self.no_chase, soft_outer: !self.no_soft_outer, ..Default::default() }
    }
}

fn usage() -> ! {
    eprintln!("usage: dvrf analyze|decode <input> [-o base] [--fs HZ] [--format s16|u8|s8|f32] [--pal] [--hdv|--hdv50] [--hysteresis N] [--tracks N] [--skip SEC] [--input head|nrz|auto] [--eq-init F] [--eq-save F] [--trickplay F] [--merge-trick F] [--scan-agnostic [--run-file F]] [-j THREADS] [-v]");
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
    let mut input_domain = None;
    let mut trickplay = None;
    let mut merge_file: Option<PathBuf> = None;
    let mut scan_agnostic = false;
    let mut run_file = None;
    let mut threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(24);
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
            "--trickplay" => trickplay = it.next().map(PathBuf::from),
            "--merge-trick" => merge_file = it.next().map(PathBuf::from),
            "--scan-agnostic" => scan_agnostic = true,
            "--run-file" => run_file = Some(it.next().map(PathBuf::from).unwrap_or_else(|| usage())),
            "--input" => {
                input_domain = match it.next().as_deref() {
                    Some("head") => Some(InputDomain::Head),
                    Some("nrz") => Some(InputDomain::Nrz),
                    Some("auto") => None,
                    _ => usage(),
                }
            }
            "-o" => output = Some(PathBuf::from(it.next().unwrap_or_else(|| usage()))),
            "-j" | "--threads" => threads = it.next().and_then(|v| v.parse().ok()).unwrap_or_else(|| usage()),
            _ if input.is_none() => input = Some(PathBuf::from(a)),
            _ => usage(),
        }
    }
    let input = input.unwrap_or_else(|| usage());
    let fmt = fmt.or_else(|| SampleFormat::from_path(&input)).unwrap_or(SampleFormat::S16);
    let merge = merge_file.map(|p| {
        let recs = trick::read_file(&p);
        let n = recs.len();
        let tpf = if system == System::Sd625_50 { 12 } else { 10 };
        let (m, st, ss) = trick::place(recs, tpf, fs);
        println!("merge-trick {}: {} records, {:?}, {:?}, {} tracks get blocks", p.display(), n, st, ss, m.len());
        m
    });
    (cmd, Args { input, fs, fmt, system, hdv, force, hysteresis, max_tracks, skip_s, verbose, threads, output, snr_db, no_chase, no_soft_outer, eq_init, eq_save, input_domain, trickplay, merge, scan_agnostic, run_file })
}

fn main() {
    let argv: Vec<String> = std::env::args().collect();
    if argv.get(1).map(String::as_str) == Some("viz") {
        return viz::main(&argv[2..]);
    }
    let (cmd, args) = parse();
    match cmd.as_str() {
        "analyze" => analyze(&args, None),
        "decode" => {
            // `-o` may carry an extension; the base gets `_NNNN.<ext>` appended per segment.
            let base = args.output.clone().unwrap_or_else(|| args.input.clone()).with_extension("");
            analyze(&args, Some(OutPlan { base, next: std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0)) }))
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

/// Append the raw SD sync blocks (bytes + reliabilities) of a track (env DVRF_BLKDUMP=file),
/// input for offline product-decoder experiments: record = u32 magic 0xB1CC, u64 track
/// index, kind, syb, id[3], id_status, nbytes, inner_clean, bytes[90], rel[90] (f32 LE).
fn dump_blocks(w: &mut impl std::io::Write, o: &TrackOutput) {
    if o.hd2.is_some() {
        return;
    }
    for b in o.blocks.iter().filter(|b| b.nbytes == 90) {
        let mut h = Vec::with_capacity(480);
        h.extend_from_slice(&0xB1CCu32.to_le_bytes());
        h.extend_from_slice(&o.index.to_le_bytes());
        let kind = match b.kind {
            SectorKind::Audio => 0u8,
            SectorKind::Video => 1,
            SectorKind::Subcode => 2,
            SectorKind::Iti => 3,
            SectorKind::Main => 4,
        };
        h.extend_from_slice(&[kind, b.syb]);
        h.extend_from_slice(&b.id);
        h.extend_from_slice(&[b.id_status as u8, b.nbytes, b.inner_clean as u8]);
        h.extend_from_slice(&b.bytes[..90]);
        for v in b.rel[..90].iter() {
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
    /// options the decoder's tracks were decoded with (lets the assembler reuse them)
    ecc: dvrf_core::track::DecodeOptions,
    writer: Option<dvrf_io::dv::DvWriter<LazyFile>>,
    path: Option<Rc<RefCell<Option<PathBuf>>>>,
    seg: u32,
    system: System,
    frame_buf: Vec<u8>,
    /// AAUX packs carried across frames so lost audio blocks become silence + valid AAUX
    audio_carry: dvrf_core::dif::AudioCarry,
    /// frames held back until the first AAUX SOURCE pack is known (see `write_frame`)
    held: Vec<Vec<u8>>,
    frame_bad: [usize; 4], // frames, frames with any bad block, bad video blocks, missing tracks
    /// --scan-agnostic: the streaming placement and output (owns the output file)
    sa: Option<sa::Stream>,
}

impl SdOut {
    fn new(system: System, plan: Option<&OutPlan>, seg: u32, ecc: dvrf_core::track::DecodeOptions) -> Self {
        let (writer, path) = match plan {
            Some(_) => {
                let (lf, path) = LazyFile::new(plan, "dv");
                (Some(dvrf_io::dv::DvWriter::new(lf)), Some(path))
            }
            None => (None, None),
        };
        SdOut {
            seg,
            asm: dvrf_core::assemble::TapeAssembler::new(system, ecc.clone()),
            ecc,
            writer,
            path,
            system,
            frame_buf: vec![0u8; dvrf_core::dif::frame_bytes(system)],
            audio_carry: Default::default(),
            held: Vec::new(),
            frame_bad: [0; 4],
            sa: None,
        }
    }

    /// Scan-agnostic output: the stream writes the .dv file itself (random access).
    fn scan_agnostic(system: System, plan: Option<&OutPlan>, seg: u32, ecc: dvrf_core::track::DecodeOptions, a: &Args) -> Self {
        let mut s = SdOut::new(system, None, seg, ecc.clone());
        let file: Option<Box<dyn sa::FrameFile>> = plan.map(|p| Box::new(LazyFile::new(Some(p), "dv").0) as Box<dyn sa::FrameFile>);
        let auto = plan.map(|p| {
            let mut n = p.base.clone().into_os_string();
            n.push(format!("_seg{seg}.runs.tmp"));
            PathBuf::from(n)
        });
        s.sa = Some(sa::Stream::new(system, ecc, a.fs, file, a.run_file.clone(), auto, a.threads));
        s
    }

    fn write_frame(&mut self, f: Vec<Option<dvrf_core::track::DecodedTrack>>, first: bool) {
        if self.writer.is_some() {
            let present = f.iter().filter(|s| s.is_some()).count();
            if first && present < f.len() / 2 {
                return; // partial frame at stream start
            }
            let refs: Vec<Option<&dvrf_core::track::DecodedTrack>> = f.iter().map(|s| s.as_ref()).collect();
            let rep = dvrf_core::dif::build_frame_carry(
                &refs,
                self.system,
                &dvrf_core::dif::FrameOptions::default(),
                &mut self.audio_carry,
                &mut self.frame_buf,
            );
            self.frame_bad[0] += 1;
            if rep.total_bad() > 0 {
                self.frame_bad[1] += 1;
            }
            self.frame_bad[2] += rep.bad_video;
            if std::env::var("DVRF_FRAMEREP").is_ok() && rep.total_bad() > 0 {
                println!("frame {}: {:?}", self.frame_bad[0] - 1, rep);
            }
            self.frame_bad[3] += rep.missing_tracks;
            // Hold frames back until the first AAUX SOURCE pack shows up (or ~10 s pass), then
            // back-fill their lost audio blocks: demuxers decide on "has audio" from the
            // first frames, so a damaged stream start would otherwise hide the whole track.
            if self.audio_carry.has_source() || self.held.len() >= 250 {
                self.flush_held();
                let w = self.writer.as_mut().unwrap();
                w.write_frame(&self.frame_buf).expect("write");
            } else {
                self.held.push(self.frame_buf.clone());
            }
        }
    }

    fn flush_held(&mut self) {
        if let Some(w) = self.writer.as_mut() {
            for mut fb in self.held.drain(..) {
                self.audio_carry.patch_frame(self.system, &mut fb);
                w.write_frame(&fb).expect("write");
            }
        }
    }

    fn push(&mut self, o: TrackOutput) {
        let mut fr = Vec::new();
        self.asm.push_decoded_pass(o.blocks, o.track, &self.ecc, &mut fr);
        for f in fr {
            let first = self.frame_bad[0] == 0;
            self.write_frame(f.tracks, first);
        }
    }

    fn finish(mut self) {
        if let Some(s) = self.sa.take() {
            s.finish();
            return;
        }
        let mut fr = Vec::new();
        self.asm.finish(&mut fr);
        let n = fr.len();
        for (i, f) in fr.into_iter().enumerate() {
            // partial frame at stream end (like the one at the start)
            if i + 1 == n && f.tracks.iter().filter(|s| s.is_some()).count() < f.tracks.len() / 2 {
                continue;
            }
            self.write_frame(f.tracks, false);
        }
        self.flush_held();
        if self.asm.merge.tracks > 0 {
            println!("merge: {:?}", self.asm.merge);
        }
        if let Some(w) = self.writer.take() {
            w.finish().expect("flush");
            match self.path.as_ref().and_then(|p| p.borrow().clone()) {
                Some(p) => println!(
                    "wrote {} frames to {} ({} with errors, {} bad video blocks, {} missing tracks, {} passes placed by prediction)",
                    self.frame_bad[0],
                    p.display(),
                    self.frame_bad[1],
                    self.frame_bad[2],
                    self.frame_bad[3],
                    self.asm.predicted_passes
                ),
                None => println!("segment {}: no DV frames produced, nothing written", self.seg),
            }
        }
    }
}

/// Output naming: `<base>_NNNN.<ext>`, numbered in the order files are actually written.
#[derive(Clone)]
struct OutPlan {
    base: PathBuf,
    next: std::sync::Arc<std::sync::atomic::AtomicU32>,
}

/// File that is only created (and numbered) when the first byte is written.
struct LazyFile {
    plan: Option<OutPlan>,
    ext: &'static str,
    file: Option<BufWriter<std::fs::File>>,
    path: Rc<RefCell<Option<PathBuf>>>,
}

impl LazyFile {
    fn new(plan: Option<&OutPlan>, ext: &'static str) -> (Self, Rc<RefCell<Option<PathBuf>>>) {
        let path = Rc::new(RefCell::new(None));
        (LazyFile { plan: plan.cloned(), ext, file: None, path: path.clone() }, path)
    }
}

impl LazyFile {
    /// The file, created (and numbered) on first use; None without an output plan.
    fn open(&mut self) -> io::Result<Option<&mut BufWriter<std::fs::File>>> {
        if let Some(plan) = &self.plan {
            if self.file.is_none() {
                let n = plan.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                let mut name = plan.base.clone().into_os_string();
                name.push(format!("_{n:04}.{}", self.ext));
                let p = PathBuf::from(name);
                // (read access: the scan-agnostic output merges later reads into written frames)
                let f = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&p)?;
                self.file = Some(BufWriter::with_capacity(1 << 20, f));
                *self.path.borrow_mut() = Some(p);
            }
        }
        Ok(self.file.as_mut())
    }
}

impl sa::FrameFile for LazyFile {
    fn write_at(&mut self, off: u64, b: &[u8]) -> io::Result<()> {
        if let Some(f) = self.open()? {
            if f.stream_position()? != off {
                f.seek(SeekFrom::Start(off))?;
            }
            f.write_all(b)?;
        }
        Ok(())
    }
    fn read_at(&mut self, off: u64, b: &mut [u8]) -> io::Result<()> {
        let f = self.file.as_mut().ok_or(io::ErrorKind::NotFound)?;
        f.flush()?;
        let inner = f.get_mut();
        inner.seek(SeekFrom::Start(off))?;
        inner.read_exact(b)
    }
    fn set_len(&mut self, n: u64) -> io::Result<()> {
        if let Some(f) = self.file.as_mut() {
            f.flush()?;
            f.get_mut().set_len(n)?;
        }
        Ok(())
    }
    fn path(&self) -> Option<PathBuf> {
        self.path.borrow().clone()
    }
}

impl Write for LazyFile {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if let Some(f) = self.open()? {
            f.write_all(buf)?;
        }
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        match self.file.as_mut() {
            Some(f) => f.flush(),
            None => Ok(()),
        }
    }
}

/// HD2 payload sink of one segment: tracks -> ECC units -> demux -> .m2t.
struct Hd2Out {
    writer: dvrf_io::ts::M2tWriter<LazyFile>,
    path: Rc<RefCell<Option<PathBuf>>>,
    reported: Option<System>,
}

fn hd2_in(h: &Hd2Track) -> dvrf_core::hdv::Hd2TrackIn {
    dvrf_core::hdv::Hd2TrackIn {
        rows: h.rows.clone(),
        good: h.status.iter().map(|s| s.good()).collect(),
        trp: h.trp,
        second_of_pair: h.abst.map(|a| a & 1 == 1),
        abst: h.abst,
        owp: h.owp,
    }
}

impl Hd2Out {
    fn new(fmt: DetectedFormat, plan: Option<&OutPlan>) -> Self {
        let cfg = if fmt == DetectedFormat::Hdv2_1080i50 { TsMuxConfig::hd2_1080i50() } else { TsMuxConfig::hd2_1080i60() };
        let (lf, path) = LazyFile::new(plan, "m2t");
        Hd2Out { writer: dvrf_io::ts::M2tWriter::new(lf, cfg), path, reported: None }
    }

    /// Feed a track; returns a newly seen frame-rate family to report to the decoder.
    fn push(&mut self, h: &Hd2Track) -> Option<System> {
        if h.good_rows() == 0 {
            return None;
        }
        self.writer.push_track(hd2_in(h)).expect("write m2t");
        let r = self.writer.pipeline().rate_system()?;
        (self.reported != Some(r)).then(|| {
            self.reported = Some(r);
            r
        })
    }

    fn finish(self, seg: u32, agg: &mut Hd2Agg) {
        let path = self.path.clone();
        let pipe = self.writer.finish().expect("flush m2t");
        let st = &pipe.demux.stats;
        let ms = &pipe.mux.stats;
        match path.borrow().as_ref() {
            Some(p) => println!(
                "wrote {} ({} TS packets: {} video PES, {} audio PES, {} AUX | demux: damaged V {} A {} AUX {}, CC jumps {}, orphan SBs {}, DCF {} | mux: dropped {} PCR {} anchors {} max timing err {:.2} ms)",
                p.display(),
                ms.packets,
                ms.video_pes,
                ms.audio_pes,
                ms.aux_a_pes + ms.aux_v_pes,
                st.damaged_v,
                st.damaged_a,
                st.damaged_aux,
                st.cc_jumps,
                st.orphan_sbs,
                st.discontinuities,
                ms.dropped_damaged,
                ms.pcr_packets,
                ms.anchors,
                ms.max_timing_err_90k as f64 / 90.0
            ),
            None => println!("segment {seg}: HD2 produced no data, nothing written"),
        }
        agg.add_pipeline(&pipe);
    }
}

/// Outer-decode statistics summed over all ECC units of the run.
#[derive(Default)]
struct Hd2Agg {
    units: usize,
    complete: usize,
    full_clean: usize,
    st: EccStats,
    tracks_missing: usize,
    cw_total: u64,
    cc_jumps: u64,
    pes_v: u64,
    pes_a: u64,
    damaged: u64,
    sbs: u64,
    sbs_invalid: u64,
}

impl Hd2Agg {
    fn add_pipeline(&mut self, p: &dvrf_core::hdv::Hd2Pipeline) {
        for u in &p.units {
            self.units += 1;
            let present = u.tracks_present.count_ones() as usize;
            self.tracks_missing += 16 - present;
            if present == 16 {
                self.complete += 1;
            }
            if u.rows_bad_in == 0 {
                self.full_clean += 1;
            }
            self.cw_total += 1536;
            self.st.rows_bad_in += u.rows_bad_in;
            self.st.rows_recovered += u.rows_recovered;
            self.st.rows_lost += u.rows_lost;
            self.st.cw_clean += u.cw_clean;
            self.st.cw_corrected += u.cw_corrected;
            self.st.cw_failed += u.cw_failed;
            self.st.good_row_bytes_changed += u.good_row_bytes_changed;
        }
        let d = &p.demux.stats;
        self.cc_jumps += d.cc_jumps;
        self.pes_v += d.pes_v;
        self.pes_a += d.pes_a;
        self.damaged += d.damaged_v + d.damaged_a + d.damaged_aux;
        self.sbs += d.sbs;
        self.sbs_invalid += d.sbs_invalid;
    }

    fn print(&self) {
        if self.units == 0 {
            return;
        }
        println!(
            "HD2 outer decode: ECC units {} (16/16 tracks present {}, no bad input rows {}), missing tracks {} | rows bad in {}, recovered {}, LOST {} | codewords {}: clean {}, corrected {}, FAILED {} | bytes changed in good rows {} (must be 0 on clean data)",
            self.units,
            self.complete,
            self.full_clean,
            self.tracks_missing,
            self.st.rows_bad_in,
            self.st.rows_recovered,
            self.st.rows_lost,
            self.cw_total,
            self.st.cw_clean,
            self.st.cw_corrected,
            self.st.cw_failed,
            self.st.good_row_bytes_changed
        );
        println!(
            "HD2 demux: PES-V {} PES-A {} damaged {} | CC jumps {} | SBs {} invalid {}",
            self.pes_v, self.pes_a, self.damaged, self.cc_jumps, self.sbs, self.sbs_invalid
        );
    }
}

/// First / last decoded time code, record date and record time from the subcode packs.
#[derive(Default)]
struct TcInfo {
    first_tc: Option<(u64, String)>,
    last_tc: Option<(u64, String)>,
    date: Option<(u64, String)>,
    time: Option<(u64, String)>,
}

fn bcd(v: u8) -> u32 {
    (v >> 4) as u32 * 10 + (v & 15) as u32
}

impl TcInfo {
    /// `drop_frame_bit`: PC1 bit 6 is the drop-frame flag (525/60); in 625/50 it is the
    /// colour-frame flag instead.
    fn scan(&mut self, idx: u64, sub: &[Option<[u8; 7]>; 12], drop_frame_bit: bool) {
        for p in sub.iter().flatten() {
            let d = &p[2..7]; // PC0..PC4
            match d[0] {
                0x13 if d[1] != 0xFF && d[2] != 0xFF => {
                    let s = format!(
                        "{:02}:{:02}:{:02}{}{:02}",
                        bcd(d[4] & 0x3F),
                        bcd(d[3] & 0x7F),
                        bcd(d[2] & 0x7F),
                        if drop_frame_bit && d[1] & 0x40 != 0 { ';' } else { ':' },
                        bcd(d[1] & 0x3F)
                    );
                    if self.first_tc.is_none() {
                        self.first_tc = Some((idx, s.clone()));
                    }
                    self.last_tc = Some((idx, s));
                }
                0x62 if self.date.is_none() && d[2] != 0xFF => {
                    // PC2 day, PC3 week/month, PC4 year (BCD)
                    let yy = bcd(d[4]);
                    let y = if yy < 70 { 2000 + yy } else { 1900 + yy };
                    self.date = Some((idx, format!("{y:04}-{:02}-{:02}", bcd(d[3] & 0x1F), bcd(d[2] & 0x3F))));
                }
                0x63 if self.time.is_none() && d[2] != 0xFF => {
                    self.time = Some((idx, format!("{:02}:{:02}:{:02}", bcd(d[4] & 0x3F), bcd(d[3] & 0x7F), bcd(d[2] & 0x7F))));
                }
                _ => {}
            }
        }
    }

    fn print(&self) {
        let f = |o: &Option<(u64, String)>| o.as_ref().map(|(i, s)| format!("{s} (track {i})")).unwrap_or("none".into());
        println!(
            "subcode: first time code {} | last {} | rec date {} | rec time {}",
            f(&self.first_tc),
            f(&self.last_tc),
            f(&self.date),
            f(&self.time)
        );
    }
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

/// Output of the segment currently being decoded.
enum SegOut {
    /// Unknown format or no payload decoder (HD1): tracks are dropped.
    Skip,
    Sd(SdOut),
    Hd2(Hd2Out),
}

impl SegOut {
    /// Hook: a new output segment starts with track `o` (format change; later also timecode
    /// scene splits). The previous segment must have been finished by the caller.
    fn start(o: &TrackOutput, plan: Option<&OutPlan>, a: &Args) -> SegOut {
        let fmt = o.active_format;
        match fmt.kind() {
            Some(dvrf_core::detect::Kind::Sd) if a.scan_agnostic => SegOut::Sd(SdOut::scan_agnostic(fmt.sd_system().unwrap_or(a.system), plan, o.segment, a.ecc(), a)),
            Some(dvrf_core::detect::Kind::Sd) => {
                let mut s = SdOut::new(fmt.sd_system().unwrap_or(a.system), plan, o.segment, a.ecc());
                if let Some(m) = &a.merge {
                    for (k, v) in m {
                        s.asm.inject(*k, v.clone());
                    }
                }
                SegOut::Sd(s)
            }
            Some(dvrf_core::detect::Kind::Hd2) => SegOut::Hd2(Hd2Out::new(fmt, plan)),
            Some(dvrf_core::detect::Kind::Hd1) => {
                eprintln!("warning: segment {} is {}: no payload decoder yet, skipping (nothing written)", o.segment, fmt.name());
                SegOut::Skip
            }
            None => SegOut::Skip,
        }
    }

    fn finish(self, seg: u32, agg: &mut Hd2Agg) {
        match self {
            SegOut::Skip => {}
            SegOut::Sd(s) => s.finish(),
            SegOut::Hd2(h) => h.finish(seg, agg),
        }
    }
}

/// Input domain: `--input` if given, else detected from the kurtosis of the high-passed
/// signal on ~2 M samples after `--skip` (blocks that are near silent are skipped, looking
/// up to ~4 s further). Prints the decision once.
fn input_domain(a: &Args) -> InputDomain {
    if let Some(d) = a.input_domain {
        eprintln!("input: {} (forced)", d.name());
        return d;
    }
    let mut src = RawFileSource::open(&a.input, a.fmt).expect("open input");
    let n = (a.fs * 0.025).round() as usize; // 2 M samples at 80 MSPS
    let step = (a.fs * 0.25) as u64;
    let mut buf = vec![0i16; n];
    let mut pos = (a.skip_s * a.fs) as u64;
    for _ in 0..16 {
        if src.seek_sample(pos).is_err() {
            break;
        }
        let got = src.read_i16(&mut buf).expect("read input");
        if let Some(k) = dvrf_core::phy::input::input_kurtosis(&buf[..got], a.fs, 4.0) {
            let d = InputDomain::from_kurtosis(k);
            eprintln!("input: {} (auto: kurtosis {:.2} @{:.2}s, nrz below {})", d.name(), k, pos as f64 / a.fs, dvrf_core::phy::input::NRZ_KURTOSIS_THRESHOLD);
            return d;
        }
        if got < n {
            break;
        }
        pos += step;
    }
    eprintln!("input: head (auto: no usable signal to measure, default)");
    InputDomain::Head
}

fn analyze(a: &Args, plan: Option<OutPlan>) {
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
    cfg.ecc = a.ecc();
    cfg.read.trickplay = a.trickplay.is_some() || a.scan_agnostic;
    let mut dec = Decoder::new(cfg);
    if let Some(p) = &a.eq_init {
        let txt = std::fs::read_to_string(p).expect("read --eq-init");
        let d = dvrf_core::phy::eq::EqDesign::from_text(&txt).expect("parse --eq-init");
        dec.for_each_read_channel(|rc| rc.load_design(d.clone()));
    }
    let domain = input_domain(a);
    let mut diff = (domain == InputDomain::Nrz).then(|| Differentiator::new(a.fs));
    let mut src = RawFileSource::open(&a.input, a.fmt).expect("open input");
    src.seek_sample((a.skip_s * a.fs) as u64).unwrap();
    // file reading + sample conversion (+ NRZ differentiation) on its own thread
    // (prefetching a few chunks)
    let (ctx, crx) = std::sync::mpsc::sync_channel::<(Vec<i16>, u128)>(4);
    // used buffers coming back from the decoder
    let (btx, brx) = std::sync::mpsc::channel::<Vec<i16>>();
    let reader = std::thread::spawn(move || {
        loop {
            let tr = Instant::now();
            let mut chunk = brx.try_recv().unwrap_or_default();
            chunk.resize(1 << 20, 0);
            let n = src.read_i16(&mut chunk).expect("read input");
            chunk.truncate(n);
            if let Some(d) = diff.as_mut() {
                // NRZ-domain input (post-EQ testpoint): back to the head (transition) domain
                d.process(&mut chunk[..n]);
            }
            let t = tr.elapsed().as_nanos();
            if ctx.send((chunk, t)).is_err() || n == 0 {
                break;
            }
        }
    });
    let mut outs = Vec::new();
    let t0 = Instant::now();
    let mut samples = 0u64;
    let mut t_read = 0u64 as u128;
    // main loop (ns): waiting for input, waiting for the output thread (rate-report
    // barrier), decoder push, output send
    let mut t_main = [0u128; 4];
    // --snr noise generator; `DVRF_SNR_SEED` picks another noise realization (A/B tests)
    let mut rng = 0x9E37_79B9_7F4A_7C15u64 ^ std::env::var("DVRF_SNR_SEED").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0).wrapping_mul(0x2545_F491_4F6C_DD1D);
    // The per-track output work (DV assembly, HDV outer decode + TS mux, file writing,
    // statistics) runs on its own thread. HDV rate reports flow back with a fixed lag: the
    // reports caused by the outputs of push k are applied before push k + 2, independent of
    // timing, so results stay deterministic. Only outputs with HD2 data cause reports, so
    // only pushes that emitted such outputs are followed by a barrier (the decoder waits for
    // the output thread only then); otherwise the bounded channel decouples the threads.
    enum OutMsg {
        Track(Box<TrackOutput>),
        Barrier,
    }
    let (otx, orx) = std::sync::mpsc::sync_channel::<OutMsg>(64);
    let (rtx, rrx) = std::sync::mpsc::channel::<Vec<System>>();
    let (t, t2, agg, tcs, segs) = std::thread::scope(|scope| {
        let worker = scope.spawn(move || {
            let mut t = Totals::default();
            let mut t2 = Hd2Totals::default();
            let mut dump = std::env::var("DVRF_DUMP").ok().map(|p| std::io::BufWriter::new(std::fs::File::create(p).expect("create dump")));
            let mut bdump = std::env::var("DVRF_BLKDUMP").ok().map(|p| std::io::BufWriter::new(std::fs::File::create(p).expect("create block dump")));
            let mut tdump = a.trickplay.as_ref().map(|p| std::io::BufWriter::new(std::fs::File::create(p).expect("create --trickplay file")));
            let mut tstat = [0usize; 6];
            let mut cur: Option<(u32, SegOut)> = None;
            let mut agg = Hd2Agg::default();
            let mut tcs = TcInfo::default();
            let mut segs: Vec<SegInfo> = Vec::new();
            let mut rates = Vec::new();
            while let Ok(m) = orx.recv() {
                let o = match m {
                    OutMsg::Barrier => {
                        if rtx.send(std::mem::take(&mut rates)).is_err() {
                            break;
                        }
                        continue;
                    }
                    OutMsg::Track(o) => *o,
                };
                let te = Instant::now();
                let tsec = |s: u64| s as f64 / a.fs + a.skip_s;
                if let Some((from, to)) = o.format_change {
                    println!("== segment {} starts at track {} @{:.4}s: {} -> {}", o.segment, o.index, tsec(o.span.start), from.name(), to.name());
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
                if let Some(w) = bdump.as_mut() {
                    dump_blocks(w, &o);
                }
                if let Some(w) = tdump.as_mut() {
                    trick::write_scan(w, o.index, tsec(o.span.start), o.track.abs_track, &o.extra);
                    for b in o.extra.iter().filter(|b| b.nbytes == 90) {
                        let k = if b.kind == SectorKind::Audio { 0 } else { 1 };
                        tstat[k] += 1;
                        tstat[k + 2] += b.inner_clean as usize;
                    }
                    for b in o.blocks.iter().filter(|b| b.nbytes == 90 && b.inner_clean) {
                        tstat[if b.kind == SectorKind::Audio { 4 } else { 5 }] += 1;
                    }
                    if a.verbose {
                        let c = |k| o.extra.iter().filter(|b| b.kind == k && b.inner_clean).count();
                        println!("  scan {} @{:.4}s: trick clean A {} V {} S {}", o.index, tsec(o.span.start), c(SectorKind::Audio), c(SectorKind::Video), c(SectorKind::Subcode));
                    }
                }
                if o.format_change.is_some() || cur.is_none() {
                    if let Some((seg, prev)) = cur.take() {
                        prev.finish(seg, &mut agg);
                    }
                    cur = Some((o.segment, SegOut::start(&o, plan.as_ref(), a)));
                }
                if o.detected_format != DetectedFormat::Unknown {
                    let df = o.detected_format.system() != Some(dvrf_core::format::System::Sd625_50);
                    tcs.scan(o.index, o.hd2.as_ref().map(|h| &h.subcode).unwrap_or(&o.track.subcode), df);
                }
                match &mut cur.as_mut().unwrap().1 {
                    SegOut::Skip => {}
                    SegOut::Sd(s) if s.sa.is_some() => {
                        // every scan's blocks: the normal read's, plus those of the independent
                        // per-block read that the normal read does not have clean (at normal
                        // speed it finds most of them again)
                        let t = tsec(o.span.start);
                        let have: std::collections::HashSet<(u8, u8, [u8; 3])> = o.blocks.iter().filter(|b| b.inner_clean).map(|b| (b.kind as u8, b.syb, b.id)).collect();
                        let mut blocks = o.blocks;
                        blocks.extend(o.extra.into_iter().filter(|e| !have.contains(&(e.kind as u8, e.syb, e.id))));
                        s.sa.as_mut().unwrap().push_scan(o.index, t, o.track.abs_track, blocks);
                    }
                    SegOut::Sd(s) => s.push(o),
                    SegOut::Hd2(h) => {
                        if let Some(hd) = o.hd2.as_ref() {
                            if let Some(r) = h.push(hd) {
                                rates.push(r);
                            }
                        }
                    }
                }
                t.tm[3] += te.elapsed().as_micros() as u64;
            }
            if let Some((seg, s)) = cur.take() {
                s.finish(seg, &mut agg);
            }
            if tdump.is_some() {
                println!("trickplay blocks: audio {} (clean {}), video {} (clean {}) | normal read clean: audio {} video {}", tstat[0], tstat[2], tstat[1], tstat[3], tstat[4], tstat[5]);
            }
            (t, t2, agg, tcs, segs)
        });
        let mut sent = 0usize;
        // pushes followed by a barrier whose reports are not applied yet
        let mut barriers: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
        let mut npush = 0usize;
        loop {
            let tm0 = Instant::now();
            let (mut chunk, tr) = crx.recv().unwrap_or_default();
            let tm1 = Instant::now();
            t_read += tr;
            let n = chunk.len();
            if let Some(snr) = a.snr_db {
                // white Gaussian noise relative to the chunk's AC RMS (simulates a worse tape)
                let c = &mut chunk[..n];
                let mean = c.iter().map(|v| *v as f64).sum::<f64>() / n.max(1) as f64;
                let rms = (c.iter().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>() / n.max(1) as f64).sqrt();
                let sigma = (rms * 10f64.powf(-snr / 20.0)) as f32;
                for v in c.iter_mut() {
                    *v = (*v as f32 + sigma * gauss(&mut rng)).round().clamp(-32768.0, 32767.0) as i16;
                }
            }
            let tm2 = Instant::now();
            // apply the rate reports of all pushes but the latest one
            while barriers.front().is_some_and(|&k| k + 2 <= npush) {
                for r in rrx.recv().expect("output thread died") {
                    dec.report_hd2_rate(r);
                }
                barriers.pop_front();
            }
            let tm2b = Instant::now();
            if n == 0 {
                dec.finish(&mut outs);
            } else {
                dec.push_owned(chunk, &mut outs);
            }
            let tm3 = Instant::now();
            samples += n as u64;
            while let Some(b) = dec.take_spare() {
                let _ = btx.send(b);
            }
            let mut stop = n == 0;
            let mut hd2 = false;
            for o in outs.drain(..) {
                if sent >= a.max_tracks {
                    stop = true;
                    break;
                }
                hd2 |= o.hd2.is_some();
                otx.send(OutMsg::Track(Box::new(o))).expect("output thread died");
                sent += 1;
            }
            if hd2 {
                otx.send(OutMsg::Barrier).expect("output thread died");
                barriers.push_back(npush);
            }
            npush += 1;
            for (a, d) in t_main.iter_mut().zip([tm1 - tm0, tm2b - tm2, tm3 - tm2b, tm3.elapsed()]) {
                *a += d.as_nanos();
            }
            if stop || sent >= a.max_tracks {
                break;
            }
        }
        drop(otx);
        worker.join().expect("output thread panicked")
    });

    drop(crx);
    let _ = reader.join();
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
        agg.print();
    }
    tcs.print();
    if t2.tracks > 0 && t.tracks == 0 {
        println!("time {:.2}s for {:.2}s of signal ({:.2}x realtime)", el, sig, sig / el);
        if dvrf_core::prof::enabled() {
            print!("profile (summed over threads):
{}", dvrf_core::prof::report());
            println!("output stage (main thread) {} ms, read+convert {:.0} ms, push {} ms", t.tm[3] / 1000, t_read as f64 / 1e6, (dec.prof[0] + dec.prof[1] + dec.prof[2]) / 1_000_000);
        }
        for (h, rc) in dec.read_channels().iter().enumerate() {
            println!("head {h} target {:?} | blocks trained after correction: {} | drift reverts {}", rc.design().target, rc.corrected_trained, rc.guard_reverts());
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
    if dvrf_core::prof::enabled() {
        print!("profile (summed over threads):
{}", dvrf_core::prof::report());
        println!("output stage (output thread) {} ms | main loop: input wait {} ms, output wait {} ms, push {} ms, send {} ms", t.tm[3] / 1000, t_main[0] / 1_000_000, t_main[1] / 1_000_000, t_main[2] / 1_000_000, t_main[3] / 1_000_000);
    }
    println!("front end: read+convert {:.0} ms, hpf {} ms, segment {} ms, dispatch/inline {} ms", t_read as f64 / 1e6, dec.prof[0] / 1_000_000, dec.prof[1] / 1_000_000, dec.prof[2] / 1_000_000);
    for (h, rc) in dec.read_channels().iter().enumerate() {
        println!("head {h} target {:?} | blocks trained after correction: {} | drift reverts {}", rc.design().target, rc.corrected_trained, rc.guard_reverts());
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
