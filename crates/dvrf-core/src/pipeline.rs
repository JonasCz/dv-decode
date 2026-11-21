//! Streaming decoder: push normalized samples in, get decoded tracks out.
//!
//! Sample-rate and bit-depth agnostic: the caller supplies `f32` samples (any scale —
//! the read channel has AGC) and the sample rate.
//!
//! Bootstrap: until the equalizer/target have been trained, track spans are buffered;
//! once training converges they are decoded again with the trained channel, so no
//! track is lost to the start-up phase.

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

pub struct DecoderConfig {
    pub sample_rate: f64,
    pub format: DvSd,
    pub read: ReadConfig,
    pub ecc: DecodeOptions,
    /// High-pass cutoff (Hz) applied before everything else.
    pub hpf_hz: f64,
    /// Max tracks to hold back while bootstrapping.
    pub bootstrap_tracks: usize,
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
        }
    }
}

pub struct Decoder {
    cfg: DecoderConfig,
    hpf: Biquad,
    seg: TrackSegmenter,
    rc: ReadChannel,
    hist: Vec<f32>,
    base: u64,
    spans: Vec<TrackSpan>,
    pending: Vec<(u64, TrackSpan, Vec<f32>)>,
    next_index: u64,
    keep: usize,
}

impl Decoder {
    pub fn new(cfg: DecoderConfig) -> Self {
        let sps = cfg.read.sps;
        let seg = TrackSegmenter::new(sps, cfg.format.track_bits());
        let rc = ReadChannel::new(cfg.read.clone(), Box::new(cfg.format));
        let hpf = Biquad::highpass(cfg.hpf_hz, cfg.sample_rate);
        let keep = (2.5 * cfg.format.track_bits() as f64 * sps) as usize;
        Decoder { cfg, hpf, seg, rc, hist: Vec::new(), base: 0, spans: Vec::new(), pending: Vec::new(), next_index: 0, keep }
    }

    pub fn read_channel(&self) -> &ReadChannel {
        &self.rc
    }

    /// Feed samples. Decoded tracks are appended to `out` in input order.
    pub fn push(&mut self, x: &[f32], out: &mut Vec<TrackOutput>) {
        let start = self.hist.len();
        self.hist.extend_from_slice(x);
        self.hpf.process(&mut self.hist[start..]);
        self.seg.push(&self.hist[start..], &mut self.spans);
        self.drain(out);
        if self.hist.len() > 2 * self.keep {
            let drop = self.hist.len() - self.keep;
            self.hist.drain(..drop);
            self.base += drop as u64;
        }
    }

    /// Flush at end of input.
    pub fn finish(&mut self, out: &mut Vec<TrackOutput>) {
        self.seg.finish(&mut self.spans);
        self.drain(out);
        if !self.pending.is_empty() {
            self.flush_pending(out);
        }
    }

    fn drain(&mut self, out: &mut Vec<TrackOutput>) {
        let spans = std::mem::take(&mut self.spans);
        for sp in spans {
            if sp.start < self.base {
                continue;
            }
            let s = (sp.start - self.base) as usize;
            let e = ((sp.end - self.base) as usize).min(self.hist.len());
            let idx = self.next_index;
            self.next_index += 1;
            if !self.rc.is_trained() {
                // decode (this trains), and keep the samples for a second pass
                let mut blocks = Vec::new();
                self.rc.read_track(&self.hist[s..e], &mut blocks);
                self.pending.push((idx, sp, self.hist[s..e].to_vec()));
                if self.rc.is_trained() || self.pending.len() >= self.cfg.bootstrap_tracks {
                    self.flush_pending(out);
                }
                continue;
            }
            let o = self.decode_span(idx, sp, s, e);
            out.push(o);
        }
    }

    fn flush_pending(&mut self, out: &mut Vec<TrackOutput>) {
        let pend = std::mem::take(&mut self.pending);
        for (idx, sp, samples) in pend {
            let mut blocks = Vec::new();
            let report = self.rc.read_track(&samples, &mut blocks);
            out.push(self.finish_track(idx, sp, report, blocks));
        }
    }

    fn decode_span(&mut self, idx: u64, sp: TrackSpan, s: usize, e: usize) -> TrackOutput {
        let mut blocks = Vec::new();
        let report = self.rc.read_track(&self.hist[s..e], &mut blocks);
        self.finish_track(idx, sp, report, blocks)
    }

    fn finish_track(&self, index: u64, span: TrackSpan, report: TrackReport, blocks: Vec<RawSyncBlock>) -> TrackOutput {
        let mut track = DecodedTrack::from_blocks(&blocks);
        track.decode(&self.cfg.ecc);
        TrackOutput { index, span, report, blocks, track }
    }
}
