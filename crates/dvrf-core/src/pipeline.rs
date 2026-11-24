//! Streaming decoder: push normalized samples in, get decoded tracks out.
//!
//! Sample-rate and bit-depth agnostic: the caller supplies `f32` samples (any scale —
//! the read channel has AGC) and the sample rate.
//!
//! Formats: the decoder either runs with a forced format or detects it automatically per
//! track (DV SD 525/625 vs HDV HD2, see [`crate::detect`]); a [`FormatTracker`] applies
//! hysteresis and numbers the segments.
//!
//! Bootstrap: until the equalizer/target have been trained, track spans are buffered and
//! decoded inline (in auto mode with both families); once training converges they are
//! decoded again with the trained channel, so no track is lost to the start-up phase. The
//! trained equalizer is shared with the other family (same deck, same channel).
//!
//! Determinism and parallelism: after bootstrap, tracks are decoded in fixed batches of
//! [`BATCH`] tracks (by index). Every track decodes on a private clone of a *frozen*
//! read-channel snapshot and only reports what it learned (a [`TrackDelta`]: training
//! statistics, timing observations). The main thread merges the deltas strictly in track
//! order into the master channels; batch `b` uses the master state after all tracks of
//! batches `< b-1` were merged (one batch of pipelining lag). The result therefore
//! depends only on the input, never on the thread count or scheduling.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, SyncSender, channel, sync_channel};
use std::thread::JoinHandle;

use crate::detect::{self, DetectConfig, DetectedFormat, FormatTracker};
use crate::format::{DvSd, Hdv2, SectorKind, System, TrackFormat};
use crate::phy::hpf::Biquad;
use crate::phy::reader::{RawSyncBlock, ReadChannel, ReadConfig, TrackDelta, TrackReport};
use crate::phy::segment::{TrackSegmenter, TrackSpan};
use crate::track::hd2::Hd2Track;
use crate::track::{DecodeOptions, DecodedTrack};

/// Tracks per deterministic batch.
pub const BATCH: u64 = 32;

/// Physical-layer family of the read channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Family {
    /// DV SD track layout (F/G sync, 750-bit blocks).
    Sd = 0,
    /// HDV HD2 main sector (M0/M1 sync, 925-bit blocks).
    Hd2 = 1,
}

impl Family {
    pub fn other(self) -> Family {
        match self {
            Family::Sd => Family::Hd2,
            Family::Hd2 => Family::Sd,
        }
    }
}

/// One decoded head pass.
pub struct TrackOutput {
    /// Sequential index of this span in the input.
    pub index: u64,
    pub span: TrackSpan,
    pub report: TrackReport,
    pub blocks: Vec<RawSyncBlock>,
    /// SD view: audio/video sectors (empty for HDV) and the subcode info (ABST etc.) for all formats.
    pub track: DecodedTrack,
    /// HDV HD2 main-sector rows after inner decoding. `Some` iff `active_format` is `Hd2`
    /// (an empty track for junk inside an HD2 segment), `None` for SD segments.
    pub hd2: Option<Hd2Track>,
    /// Physical family this track was decoded with (before segment normalization).
    pub family: Family,
    /// Validated-ID scores of the SD / HD2 read attempts (0 = not attempted / nothing found).
    pub sd_score: u32,
    pub hd2_score: u32,
    /// SD only: 525/625 evidence from the 50/60 flag of the source packs (or track pair numbers).
    pub sd_system_hint: Option<System>,
    /// SD layout only: number of video-sector TS-packet-like units (HD1 evidence, see [`detect::hd1_packet_count`]).
    pub hd1_packets: u32,
    /// What this track alone looks like (`Unknown` = junk / no signal). For HD2 the rate is
    /// the one reported by the payload layer (assumed 60 before that).
    pub detected_format: DetectedFormat,
    /// Format of the segment this track belongs to (after hysteresis).
    pub active_format: DetectedFormat,
    /// Segment counter; increments at every accepted format switch (0 = first segment).
    pub segment: u32,
    /// Set on the first track of each segment: (previous, new) format. The very first
    /// segment reports `(Unknown, format)`.
    pub format_change: Option<(DetectedFormat, DetectedFormat)>,
}

#[derive(Clone)]
pub struct DecoderConfig {
    pub sample_rate: f64,
    /// Forced format, or (with `detect.auto`) the initial/assumed one.
    pub format: Arc<dyn TrackFormat>,
    pub read: ReadConfig,
    pub ecc: DecodeOptions,
    /// High-pass cutoff (Hz) applied before everything else.
    pub hpf_hz: f64,
    /// Max tracks to hold back while bootstrapping.
    pub bootstrap_tracks: usize,
    /// Worker threads for track decoding (1 = decode inline). Does not influence results.
    pub threads: usize,
    /// Automatic format detection (default off for `new`/`with_format`; see [`DecoderConfig::auto`]).
    pub detect: DetectConfig,
}

impl DecoderConfig {
    pub fn new(sample_rate: f64, format: impl TrackFormat + 'static) -> Self {
        Self::with_format(sample_rate, Arc::new(format))
    }

    pub fn with_format(sample_rate: f64, format: Arc<dyn TrackFormat>) -> Self {
        DecoderConfig {
            sample_rate,
            format,
            read: ReadConfig::new(sample_rate),
            ecc: DecodeOptions::default(),
            hpf_hz: 150e3,
            bootstrap_tracks: 16,
            threads: 1,
            detect: DetectConfig::default(),
        }
    }

    /// Automatic per-track format detection with hysteresis.
    pub fn auto(sample_rate: f64) -> Self {
        let mut c = Self::new(sample_rate, DvSd { system: System::Sd525_60 });
        c.detect.auto = true;
        c
    }
}

struct Job {
    index: u64,
    span: TrackSpan,
    /// raw samples including `pre` samples of high-pass pre-roll
    samples: Vec<f32>,
    pre: usize,
    snap: Arc<Snap>,
}

/// Frozen read-channel state a batch decodes against.
struct Snap {
    ch: [[ReadChannel; 2]; 2],
    hint: Family,
}

struct Done {
    out: TrackOutput,
    delta: Option<TrackDelta>,
    head: usize,
}

/// High-pass a span (with `pre` samples of pre-roll that are dropped afterwards).
fn filtered(raw: &[f32], pre: usize, hpf_hz: f64, fs: f64) -> Vec<f32> {
    let mut v = raw.to_vec();
    let mut f = Biquad::highpass(hpf_hz, fs);
    // start the filter at the first sample's level to avoid a step transient
    if let Some(&x0) = v.first() {
        for x in v.iter_mut() {
            *x -= x0;
        }
    }
    f.process(&mut v);
    v.drain(..pre);
    v
}

struct Pool {
    tx: Option<SyncSender<Job>>,
    rx: Receiver<Done>,
    handles: Vec<JoinHandle<()>>,
    in_flight: usize,
}

pub struct Decoder {
    cfg: DecoderConfig,
    seg: TrackSegmenter,
    /// Master read channels `[family][head]` (heads alternate; their responses differ,
    /// especially on worn decks). Head = span index parity.
    ch: [[ReadChannel; 2]; 2],
    /// Family tried first (follows the latest confident track).
    hint: Family,
    auto: bool,
    hist: Vec<f32>,
    base: u64,
    spans: Vec<TrackSpan>,
    pending: Vec<(u64, TrackSpan, Vec<f32>, Option<Family>)>,
    next_index: u64,
    keep: usize,
    preroll: usize,
    pool: Option<Pool>,
    /// finished tracks awaiting in-order merge
    reorder: BTreeMap<u64, Done>,
    next_merge: u64,
    steady_start: Option<u64>,
    snaps: BTreeMap<u64, Arc<Snap>>,
    emitq: VecDeque<TrackOutput>,
    tracker: FormatTracker,
    /// Front-end profiling (ns): hpf, segmentation, dispatch.
    pub prof: [u64; 3],
}

fn family_of(f: &dyn TrackFormat) -> Family {
    if f.sector(SectorKind::Main).is_some() { Family::Hd2 } else { Family::Sd }
}

fn score_of(f: Family, r: &TrackReport) -> u32 {
    match f {
        Family::Sd => (r.video.id_match + r.audio.id_match) as u32,
        Family::Hd2 => r.main.id_match as u32,
    }
}

fn finish_track(ecc: &DecodeOptions, fam: Family, index: u64, span: TrackSpan, report: TrackReport, blocks: Vec<RawSyncBlock>) -> TrackOutput {
    let mut track = DecodedTrack::from_blocks(&blocks);
    let (hd2, hint, hd1) = if fam == Family::Hd2 {
        (Some(Hd2Track::from_blocks(&blocks, &track, ecc)), None, 0)
    } else {
        track.decode(ecc);
        let h = detect::sd_system_hint(&track);
        let n = detect::hd1_packet_count(&track);
        (None, h, n)
    };
    let score = score_of(fam, &report);
    TrackOutput {
        index,
        span,
        report,
        blocks,
        track,
        hd2,
        family: fam,
        sd_score: if fam == Family::Sd { score } else { 0 },
        hd2_score: if fam == Family::Hd2 { score } else { 0 },
        sd_system_hint: hint,
        hd1_packets: hd1,
        detected_format: DetectedFormat::Unknown,
        active_format: DetectedFormat::Unknown,
        segment: 0,
        format_change: None,
    }
}

/// Decode on a frozen snapshot (primary family first, the other one only if the primary
/// found (almost) nothing). Never touches shared state.
fn process_job(snap: &Snap, auto: bool, valid: u32, ecc: &DecodeOptions, hpf_hz: f64, fs: f64, job: Job) -> Done {
    let v = filtered(&job.samples, job.pre, hpf_hz, fs);
    let head = (job.index & 1) as usize;
    let seq = (job.index >> 1) as usize;
    let attempt = |fam: Family| {
        let mut rc = snap.ch[fam as usize][head].clone();
        let mut blocks = Vec::new();
        let (rep, delta) = rc.read_track_isolated(&v, &mut blocks, seq);
        (rep, blocks, delta)
    };
    let prim = snap.hint;
    let (rep, blocks, delta) = attempt(prim);
    let sc = score_of(prim, &rep);
    let mut best = (prim, rep, blocks, delta, sc);
    let mut other_score = 0;
    if auto && sc < valid {
        let alt = prim.other();
        let (rep2, blocks2, delta2) = attempt(alt);
        let sc2 = score_of(alt, &rep2);
        other_score = sc2;
        if sc2 > sc {
            best = (alt, rep2, blocks2, delta2, sc2);
            other_score = sc;
        }
    }
    let (fam, rep, blocks, delta, sc) = best;
    let mut out = finish_track(ecc, fam, job.index, job.span, rep, blocks);
    // record both attempts' scores
    match fam {
        Family::Sd => out.hd2_score = other_score,
        Family::Hd2 => out.sd_score = other_score,
    }
    let _ = sc;
    Done { out, delta: Some(delta), head }
}

impl Decoder {
    pub fn new(cfg: DecoderConfig) -> Self {
        let sps = cfg.read.sps;
        let seg = TrackSegmenter::new(sps, cfg.format.track_period_s() * cfg.sample_rate);
        let fam0 = family_of(cfg.format.as_ref());
        let (sd_fmt, hd_fmt): (Arc<dyn TrackFormat>, Arc<dyn TrackFormat>) = match fam0 {
            Family::Sd => (cfg.format.clone(), Arc::new(Hdv2 { system: System::Sd525_60 })),
            Family::Hd2 => (Arc::new(DvSd { system: System::Sd525_60 }), cfg.format.clone()),
        };
        let rsd = ReadChannel::new(cfg.read.clone(), sd_fmt);
        let rhd = ReadChannel::new(cfg.read.clone(), hd_fmt);
        let ch = [[rsd.clone(), rsd], [rhd.clone(), rhd]];
        let keep = (2.5 * cfg.format.track_bits() as f64 * sps) as usize;
        let preroll = (40e-6 * cfg.sample_rate) as usize;
        let auto = cfg.detect.auto;
        let forced = (!auto).then(|| match fam0 {
            Family::Hd2 => DetectedFormat::new(detect::Kind::Hd2, cfg.format.system()),
            Family::Sd => DetectedFormat::new(detect::Kind::Sd, cfg.format.system()),
        });
        let tracker = FormatTracker::new(cfg.detect, forced);
        Decoder {
            cfg,
            seg,
            ch,
            hint: fam0,
            auto,
            hist: Vec::new(),
            base: 0,
            spans: Vec::new(),
            pending: Vec::new(),
            next_index: 0,
            keep,
            preroll,
            pool: None,
            reorder: BTreeMap::new(),
            next_merge: 0,
            steady_start: None,
            snaps: BTreeMap::new(),
            emitq: VecDeque::new(),
            tracker,
            prof: [0; 3],
        }
    }

    /// The payload layer reports the HDV HD2 frame rate it sees (`Sd525_60` = 1080i/59.94,
    /// `Sd625_50` = 1080i/50); the physical layer cannot tell. Until the first report the rate
    /// is assumed 60. It applies to tracks leaving the decoder from now on (so the split point
    /// of a rate change is accurate to the payload layer's latency); a confirmed change of
    /// the reported rate starts a new segment like any other format change.
    pub fn report_hd2_rate(&mut self, s: System) {
        self.tracker.report_rate(s);
    }

    /// Format of the segment currently being output.
    pub fn active_format(&self) -> DetectedFormat {
        self.tracker.active()
    }

    /// The master read channel of the family currently in use (bootstrap / single-threaded decoding).
    pub fn read_channel_mut(&mut self) -> &mut ReadChannel {
        &mut self.ch[self.hint as usize][0]
    }

    pub fn read_channel(&self) -> &ReadChannel {
        &self.ch[self.hint as usize][0]
    }

    /// Per-head master read channels of the family currently in use.
    pub fn read_channels(&self) -> &[ReadChannel; 2] {
        &self.ch[self.hint as usize]
    }

    /// Apply `f` to all read channels (e.g. loading a saved equalizer).
    pub fn for_each_read_channel(&mut self, mut f: impl FnMut(&mut ReadChannel)) {
        for fam in self.ch.iter_mut() {
            for rc in fam.iter_mut() {
                f(rc);
            }
        }
    }

    fn fam_trained(&self, f: Family) -> bool {
        self.ch[f as usize][0].is_trained() && self.ch[f as usize][1].is_trained()
    }

    fn trained(&self) -> bool {
        if self.auto { self.fam_trained(Family::Sd) || self.fam_trained(Family::Hd2) } else { self.fam_trained(self.hint) }
    }

    /// Feed samples. Decoded tracks are appended to `out` in input order.
    pub fn push(&mut self, x: &[f32], out: &mut Vec<TrackOutput>) {
        let t0 = std::time::Instant::now();
        self.hist.extend_from_slice(x);
        let t1 = std::time::Instant::now();
        self.seg.push(x, &mut self.spans);
        let t2 = std::time::Instant::now();
        self.drain();
        self.prof[0] += (t1 - t0).as_nanos() as u64;
        self.prof[1] += (t2 - t1).as_nanos() as u64;
        self.prof[2] += t2.elapsed().as_nanos() as u64;
        self.collect(false);
        self.advance();
        self.emit(out);
        if self.hist.len() > 2 * self.keep {
            let drop = self.hist.len() - self.keep;
            self.hist.drain(..drop);
            self.base += drop as u64;
        }
    }

    /// Flush at end of input (waits for all workers).
    pub fn finish(&mut self, out: &mut Vec<TrackOutput>) {
        self.seg.finish(&mut self.spans);
        self.drain_inner(true);
        if !self.pending.is_empty() {
            self.flush_pending();
        }
        if let Some(p) = self.pool.as_mut() {
            p.tx.take();
        }
        self.collect(true);
        if let Some(p) = self.pool.take() {
            for h in p.handles {
                let _ = h.join();
            }
        }
        self.advance();
        self.emit(out);
        self.tracker.finish(out);
    }

    fn emit(&mut self, out: &mut Vec<TrackOutput>) {
        while let Some(o) = self.emitq.pop_front() {
            self.tracker.push(o, out);
        }
    }

    /// Merge finished tracks in index order into the master channels, take batch snapshots
    /// and queue the outputs.
    fn advance(&mut self) {
        while let Some(d) = self.reorder.remove(&self.next_merge) {
            if let Some(delta) = &d.delta {
                self.ch[d.out.family as usize][d.head].apply_delta(delta);
            }
            if self.auto {
                if let Some(f) = detect::evidence_family(&d.out, &self.cfg.detect) {
                    self.hint = f;
                }
            }
            self.share_designs();
            self.next_merge += 1;
            if let Some(s0) = self.steady_start {
                if self.next_merge > s0 && (self.next_merge - s0) % BATCH == 0 {
                    let k = (self.next_merge - s0) / BATCH;
                    self.snaps.insert(k, Arc::new(self.snapshot()));
                }
            }
            self.emitq.push_back(d.out);
        }
    }

    fn snapshot(&self) -> Snap {
        Snap { ch: self.ch.clone(), hint: self.hint }
    }

    /// A family whose equalizer is untrained inherits the other family's (same deck/tape).
    fn share_designs(&mut self) {
        if !self.auto {
            return;
        }
        for head in 0..2 {
            for f in 0..2 {
                if !self.ch[f][head].is_trained() && self.ch[1 - f][head].is_trained() {
                    let d = self.ch[1 - f][head].design().clone();
                    self.ch[f][head].load_design(d);
                }
            }
        }
    }

    fn collect(&mut self, all: bool) {
        let Some(p) = self.pool.as_mut() else { return };
        loop {
            let r = if all && p.in_flight > 0 { p.rx.recv().ok() } else { p.rx.try_recv().ok() };
            match r {
                Some(d) => {
                    p.in_flight -= 1;
                    self.reorder.insert(d.out.index, d);
                }
                None => break,
            }
        }
    }

    fn start_pool(&mut self) {
        if self.cfg.threads <= 1 || self.pool.is_some() {
            return;
        }
        let n = self.cfg.threads;
        let (jtx, jrx) = sync_channel::<Job>(2 * n);
        let (rtx, rrx) = channel::<Done>();
        let jrx = Arc::new(std::sync::Mutex::new(jrx));
        let mut handles = Vec::new();
        for _ in 0..n {
            let jrx = jrx.clone();
            let rtx = rtx.clone();
            let ecc = self.cfg.ecc.clone();
            let (auto, valid) = (self.auto, self.cfg.detect.valid_score);
            let (hpf_hz, fs) = (self.cfg.hpf_hz, self.cfg.sample_rate);
            handles.push(std::thread::spawn(move || {
                loop {
                    let job = { jrx.lock().unwrap().recv() };
                    let Ok(job) = job else { break };
                    let snap = job.snap.clone();
                    let d = process_job(&snap, auto, valid, &ecc, hpf_hz, fs, job);
                    if rtx.send(d).is_err() {
                        break;
                    }
                }
            }));
        }
        self.pool = Some(Pool { tx: Some(jtx), rx: rrx, handles, in_flight: 0 });
    }

    fn drain(&mut self) {
        self.drain_inner(false)
    }

    fn drain_inner(&mut self, eof: bool) {
        let spans = std::mem::take(&mut self.spans);
        let mut spans = spans.into_iter().peekable();
        while let Some(sp) = spans.next() {
            if sp.start < self.base {
                continue;
            }
            // wait until the whole span (incl. trailing margin) has arrived
            if !eof && sp.end > self.base + self.hist.len() as u64 {
                self.spans.push(sp);
                self.spans.extend(spans);
                return;
            }
            if sp.start >= self.base + self.hist.len() as u64 {
                continue;
            }
            let s0 = (sp.start - self.base) as usize;
            let e = ((sp.end - self.base) as usize).min(self.hist.len());
            // high-pass pre-roll so the filter has settled at the span start
            let s = s0.saturating_sub(self.preroll);
            let pre = s0 - s;
            let idx = self.next_index;
            self.next_index += 1;
            if self.steady_start.is_none() && !self.trained() {
                // bootstrap: decode (this trains), and keep the samples for a second pass
                let v = filtered(&self.hist[s..e], pre, self.cfg.hpf_hz, self.cfg.sample_rate);
                let head = (idx & 1) as usize;
                let mut sc = [0u32; 2];
                let fams: &[Family] = if self.auto { &[Family::Sd, Family::Hd2] } else { &[self.hint] };
                for &f in fams {
                    let mut blocks = Vec::new();
                    let rep = self.ch[f as usize][head].read_track(&v, &mut blocks);
                    sc[f as usize] = score_of(f, &rep);
                }
                let guess = if self.auto {
                    let f = if sc[1] > sc[0] { Family::Hd2 } else { Family::Sd };
                    (sc[f as usize] >= 4).then_some(f)
                } else {
                    Some(self.hint)
                };
                self.pending.push((idx, sp, v, guess));
                if self.trained() || self.pending.len() >= 2 * self.cfg.bootstrap_tracks {
                    self.flush_pending();
                }
                continue;
            }
            // steady state: batched, snapshot-based decoding
            if self.steady_start.is_none() {
                self.advance();
                self.steady_start = Some(idx);
                self.snaps.insert(0, Arc::new(self.snapshot()));
            }
            let s0i = self.steady_start.unwrap();
            let b = (idx - s0i) / BATCH;
            let key = b.saturating_sub(1);
            self.wait_snapshot(key);
            let snap = self.snaps.get(&key).unwrap().clone();
            self.snaps.retain(|&k, _| k >= key);
            if self.pool.is_none() && self.cfg.threads > 1 {
                self.start_pool();
            }
            let job = Job { index: idx, span: sp, samples: self.hist[s..e].to_vec(), pre, snap };
            if self.pool.is_some() {
                let p = self.pool.as_mut().unwrap();
                p.in_flight += 1;
                p.tx.as_ref().unwrap().send(job).expect("worker pool died");
            } else {
                let d = process_job(&job.snap.clone(), self.auto, self.cfg.detect.valid_score, &self.cfg.ecc, self.cfg.hpf_hz, self.cfg.sample_rate, job);
                self.reorder.insert(idx, d);
                self.advance();
            }
        }
    }

    /// Block until the batch snapshot `key` exists (i.e. enough earlier tracks were merged).
    fn wait_snapshot(&mut self, key: u64) {
        loop {
            self.collect(false);
            self.advance();
            if self.snaps.contains_key(&key) {
                return;
            }
            let Some(p) = self.pool.as_mut() else { panic!("snapshot {key} missing without workers") };
            if p.in_flight == 0 {
                panic!("snapshot {key} missing");
            }
            if let Ok(d) = p.rx.recv() {
                p.in_flight -= 1;
                self.reorder.insert(d.out.index, d);
            }
        }
    }

    fn flush_pending(&mut self) {
        let pend = std::mem::take(&mut self.pending);
        let fams: &[Family] = if self.auto { &[Family::Sd, Family::Hd2] } else { &[self.hint] };
        let n_guess = |f: Family| pend.iter().filter(|p| p.3 == Some(f)).count();
        for &fam in fams {
            for head in 0..2usize {
                let mine: Vec<&Vec<f32>> = pend.iter().filter(|p| (p.0 & 1) as usize == head && p.3 == Some(fam)).map(|p| &p.2).collect();
                if mine.is_empty() {
                    continue;
                }
                let rc = &mut self.ch[fam as usize][head];
                if !rc.is_trained() {
                    // Low SNR: hardly any block is error-free, so verified-data training starves.
                    // Fall back to decision-directed training on every block with a valid ID;
                    // least squares still converges to the right channel at moderate bit error rates.
                    let dd = rc.cfg.train_dd_all;
                    rc.cfg.train_dd_all = true;
                    for _ in 0..2 {
                        rc.force_train = true;
                        let mut blocks = Vec::new();
                        for samples in mine.iter().take(4) {
                            blocks.clear();
                            rc.read_track(samples, &mut blocks);
                        }
                        rc.force_train = false;
                        rc.retrain_now();
                    }
                    rc.cfg.train_dd_all = dd;
                }
                // extra training passes over the buffered tracks: each pass decodes more blocks
                // cleanly with the improved channel, giving more (and better) training data
                for _ in 0..2 {
                    rc.force_train = true;
                    let mut blocks = Vec::new();
                    for samples in mine.iter() {
                        blocks.clear();
                        rc.read_track(samples, &mut blocks);
                    }
                    rc.force_train = false;
                    rc.retrain_now();
                }
            }
        }
        if self.auto {
            if n_guess(Family::Hd2) > n_guess(Family::Sd) {
                self.hint = Family::Hd2;
            } else if n_guess(Family::Sd) > 0 {
                self.hint = Family::Sd;
            }
            self.share_designs();
        }
        for (idx, sp, samples, guess) in pend {
            let fam = guess.unwrap_or(self.hint);
            let head = (idx & 1) as usize;
            let mut blocks = Vec::new();
            let rep = self.ch[fam as usize][head].read_track(&samples, &mut blocks);
            let sc = score_of(fam, &rep);
            let mut o = finish_track(&self.cfg.ecc, fam, idx, sp, rep, blocks);
            if self.auto && sc < self.cfg.detect.valid_score {
                let alt = fam.other();
                let mut b2 = Vec::new();
                let rep2 = self.ch[alt as usize][head].read_track(&samples, &mut b2);
                let sc2 = score_of(alt, &rep2);
                if sc2 > sc {
                    o = finish_track(&self.cfg.ecc, alt, idx, sp, rep2, b2);
                    match alt {
                        Family::Sd => o.hd2_score = sc,
                        Family::Hd2 => o.sd_score = sc,
                    }
                } else {
                    match fam {
                        Family::Sd => o.hd2_score = sc2,
                        Family::Hd2 => o.sd_score = sc2,
                    }
                }
            }
            self.reorder.insert(idx, Done { out: o, delta: None, head });
        }
        self.advance();
    }
}
