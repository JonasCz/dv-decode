//! Streaming decoder: push normalized samples in, get decoded tracks out.
//!
//! Sample-rate and bit-depth agnostic: the caller supplies `f32` samples (any scale —
//! the read channel has AGC) and the sample rate.
//!
//! Bootstrap: until the equalizer/target have been trained, track spans are buffered;
//! once training converges they are decoded again with the trained channel, so no
//! track is lost to the start-up phase.
//!
//! Parallelism: after bootstrap, head passes are independent, so they are decoded by a
//! pool of worker threads, each with its own clone of the trained read channel (which
//! keeps adapting independently). Output order is restored before returning.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::JoinHandle;

use crate::format::{DvSd, TrackFormat};
use crate::phy::hpf::Biquad;
use crate::phy::reader::{RawSyncBlock, ReadChannel, ReadConfig, TrackReport};
use crate::phy::segment::{TrackSegmenter, TrackSpan};
use crate::track::{DecodeOptions, DecodedTrack};

/// One decoded head pass.
pub struct TrackOutput {
    /// Sequential index of this span in the input.
    pub index: u64,
    pub span: TrackSpan,
    pub report: TrackReport,
    pub blocks: Vec<RawSyncBlock>,
    pub track: DecodedTrack,
}

#[derive(Clone)]
pub struct DecoderConfig {
    pub sample_rate: f64,
    pub format: DvSd,
    pub read: ReadConfig,
    pub ecc: DecodeOptions,
    /// High-pass cutoff (Hz) applied before everything else.
    pub hpf_hz: f64,
    /// Max tracks to hold back while bootstrapping.
    pub bootstrap_tracks: usize,
    /// Worker threads for track decoding (1 = decode inline).
    pub threads: usize,
}

impl DecoderConfig {
    pub fn new(sample_rate: f64, format: DvSd) -> Self {
        DecoderConfig {
            sample_rate,
            format,
            read: ReadConfig::new(sample_rate),
            ecc: DecodeOptions::default(),
            hpf_hz: 150e3,
            bootstrap_tracks: 16,
            threads: 1,
        }
    }
}

struct Job {
    index: u64,
    span: TrackSpan,
    /// raw samples including `pre` samples of high-pass pre-roll
    samples: Vec<f32>,
    pre: usize,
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
    rx: Receiver<TrackOutput>,
    handles: Vec<JoinHandle<()>>,
    in_flight: usize,
}

pub struct Decoder {
    cfg: DecoderConfig,
    seg: TrackSegmenter,
    /// One read channel per head (heads alternate; their responses differ, especially on
    /// worn decks). Head = span index parity.
    rcs: [ReadChannel; 2],
    hist: Vec<f32>,
    base: u64,
    spans: Vec<TrackSpan>,
    pending: Vec<(u64, TrackSpan, Vec<f32>)>,
    next_index: u64,
    keep: usize,
    preroll: usize,
    pool: Option<Pool>,
    reorder: BTreeMap<u64, TrackOutput>,
    next_out: u64,
    /// Front-end profiling (ns): hpf, segmentation, dispatch.
    pub prof: [u64; 3],
}

fn finish_track(ecc: &DecodeOptions, index: u64, span: TrackSpan, report: TrackReport, blocks: Vec<RawSyncBlock>) -> TrackOutput {
    let mut track = DecodedTrack::from_blocks(&blocks);
    track.decode(ecc);
    TrackOutput { index, span, report, blocks, track }
}

impl Decoder {
    pub fn new(cfg: DecoderConfig) -> Self {
        let sps = cfg.read.sps;
        let seg = TrackSegmenter::new(sps, cfg.format.track_period_s() * cfg.sample_rate);
        let rc = ReadChannel::new(cfg.read.clone(), Arc::new(cfg.format));
        let rcs = [rc.clone(), rc];
        let keep = (2.5 * cfg.format.track_bits() as f64 * sps) as usize;
        let preroll = (40e-6 * cfg.sample_rate) as usize;
        Decoder {
            cfg,
            seg,
            rcs,
            hist: Vec::new(),
            base: 0,
            spans: Vec::new(),
            pending: Vec::new(),
            next_index: 0,
            keep,
            preroll,
            pool: None,
            reorder: BTreeMap::new(),
            next_out: 0,
            prof: [0; 3],
        }
    }

    /// The master read channel (bootstrap / single-threaded decoding).
    pub fn read_channel_mut(&mut self) -> &mut ReadChannel {
        &mut self.rcs[0]
    }

    pub fn read_channel(&self) -> &ReadChannel {
        &self.rcs[0]
    }

    /// Per-head read channels.
    pub fn read_channels(&self) -> &[ReadChannel; 2] {
        &self.rcs
    }

    /// Apply `f` to both heads' read channels (e.g. loading a saved equalizer).
    pub fn for_each_read_channel(&mut self, mut f: impl FnMut(&mut ReadChannel)) {
        for rc in self.rcs.iter_mut() {
            f(rc);
        }
    }

    fn trained(&self) -> bool {
        self.rcs[0].is_trained() && self.rcs[1].is_trained()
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
        self.emit(out);
    }

    fn emit(&mut self, out: &mut Vec<TrackOutput>) {
        while let Some(o) = self.reorder.remove(&self.next_out) {
            self.next_out += 1;
            out.push(o);
        }
    }

    fn collect(&mut self, all: bool) {
        let Some(p) = self.pool.as_mut() else { return };
        loop {
            let r = if all && p.in_flight > 0 { p.rx.recv().ok() } else { p.rx.try_recv().ok() };
            match r {
                Some(o) => {
                    p.in_flight -= 1;
                    self.reorder.insert(o.index, o);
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
        let (rtx, rrx) = sync_channel::<TrackOutput>(4 * n);
        let jrx = Arc::new(std::sync::Mutex::new(jrx));
        let mut handles = Vec::new();
        for _ in 0..n {
            let mut rcs = self.rcs.clone();
            let jrx = jrx.clone();
            let rtx = rtx.clone();
            let ecc = self.cfg.ecc.clone();
            let (hpf_hz, fs) = (self.cfg.hpf_hz, self.cfg.sample_rate);
            handles.push(std::thread::spawn(move || {
                loop {
                    let job = { jrx.lock().unwrap().recv() };
                    let Ok(job) = job else { break };
                    let mut blocks = Vec::new();
                    let v = filtered(&job.samples, job.pre, hpf_hz, fs);
                    let report = rcs[(job.index & 1) as usize].read_track(&v, &mut blocks);
                    let o = finish_track(&ecc, job.index, job.span, report, blocks);
                    if rtx.send(o).is_err() {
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
            if !self.trained() {
                // decode (this trains), and keep the samples for a second pass
                let mut blocks = Vec::new();
                let v = filtered(&self.hist[s..e], pre, self.cfg.hpf_hz, self.cfg.sample_rate);
                self.rcs[(idx & 1) as usize].read_track(&v, &mut blocks);
                self.pending.push((idx, sp, v));
                if self.trained() || self.pending.len() >= 2 * self.cfg.bootstrap_tracks {
                    self.flush_pending();
                }
                continue;
            }
            if self.pool.is_none() && self.cfg.threads > 1 {
                self.start_pool();
            }
            if self.pool.is_some() {
                // keep the result queue drained so workers never block on send
                self.collect(false);
                let p = self.pool.as_mut().unwrap();
                let job = Job { index: idx, span: sp, samples: self.hist[s..e].to_vec(), pre };
                p.in_flight += 1;
                // blocks when the job queue is full (backpressure); results are drained
                // concurrently by the bounded result channel being large enough
                while p.in_flight > 6 * self.cfg.threads {
                    if let Ok(o) = p.rx.recv() {
                        p.in_flight -= 1;
                        self.reorder.insert(o.index, o);
                    }
                }
                p.tx.as_ref().unwrap().send(job).expect("worker pool died");
            } else {
                let mut blocks = Vec::new();
                let v = filtered(&self.hist[s..e], pre, self.cfg.hpf_hz, self.cfg.sample_rate);
                let report = self.rcs[(idx & 1) as usize].read_track(&v, &mut blocks);
                let o = finish_track(&self.cfg.ecc, idx, sp, report, blocks);
                self.reorder.insert(idx, o);
            }
        }
    }

    fn flush_pending(&mut self) {
        let pend = std::mem::take(&mut self.pending);
        for head in 0..2usize {
            let mine: Vec<&Vec<f32>> = pend.iter().filter(|p| (p.0 & 1) as usize == head).map(|p| &p.2).collect();
            let rc = &mut self.rcs[head];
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
        for (idx, sp, samples) in pend {
            let mut blocks = Vec::new();
            let report = self.rcs[(idx & 1) as usize].read_track(&samples, &mut blocks);
            let o = finish_track(&self.cfg.ecc, idx, sp, report, blocks);
            self.reorder.insert(idx, o);
        }
    }
}
