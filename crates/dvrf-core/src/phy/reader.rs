//! Per-track read channel: sync acquisition, ID-anchored timing, equalization,
//! Viterbi detection and deframing into [`RawSyncBlock`]s.
//!
//! Strategy (robust to dropouts and damaged syncs):
//! 1. Matched-filter scan for sync patterns over the track span.
//! 2. Decode each hit; blocks whose ID parity checks give (sync block number, position)
//!    anchor points.
//! 3. Per sector, fit a straight line bit-position → sample-position (local bit rate).
//! 4. Every expected sync block is (re)decoded at its fitted position — so blocks with a
//!    destroyed sync pattern are still recovered.
//! 5. Inner-RS-clean blocks train the joint equalizer / GPR target (least squares).

use crate::ecc::{self, IdCheck};
use crate::format::{SYNC_D, SYNC_F, SectorKind, SyncPattern, TrackFormat};

use super::deframe::deframe;
use super::eq::{EqDesign, LsTrainer};
use super::interp::Interpolator;
use super::sync::{SyncDetector, SyncHit, lorentzian};
use super::viterbi::{Viterbi, transition_to_nrz};

#[derive(Clone, Debug)]
pub struct ReadConfig {
    /// Samples per channel bit (fs / 41.85 MHz).
    pub sps: f64,
    /// Equalizer half-length in T/2 taps (total taps = 2·half+1).
    pub eq_half: usize,
    /// GPR target length (odd, transition domain); Viterbi has 2^len states.
    pub target_len: usize,
    /// Learn the target jointly with the equalizer (otherwise EPR4-like fixed target).
    pub learn_target: bool,
    /// Produce SOVA reliabilities.
    pub soft: bool,
    /// Sync matched-filter threshold (normalized correlation).
    pub sync_thr: f32,
    /// Initial Lorentzian PW50 (bits) for sync templates and the bootstrap channel.
    pub pw50: f64,
    /// Also train the equalizer on blocks the inner code can correct (≤3 symbols).
    pub train_corrected: bool,
    /// Decision-directed training on every block with a valid ID (low-SNR bootstrap).
    pub train_dd_all: bool,
    /// Attach equalized samples / decisions to every block (analysis, crosstalk work).
    pub keep_wave: bool,
}

impl ReadConfig {
    pub fn new(sample_rate: f64) -> Self {
        ReadConfig {
            sps: sample_rate / crate::format::CHANNEL_BIT_RATE,
            eq_half: 12,
            target_len: 5,
            learn_target: true,
            soft: true,
            sync_thr: 0.5,
            pw50: 1.8,
            train_corrected: true,
            train_dd_all: false,
            keep_wave: std::env::var("DVRF_DUMP").is_ok(),
        }
    }
}

/// One detected sync block (bytes de-randomized, not yet error corrected).
#[derive(Clone, Debug)]
pub struct RawSyncBlock {
    pub kind: SectorKind,
    /// Sync block number (from ID if valid, else from position).
    pub syb: u8,
    /// ID0, ID1, IDP as read (after BCH correction if correctable).
    pub id: [u8; 3],
    pub id_status: IdStatus,
    pub nbytes: u8,
    pub bytes: [u8; 111],
    /// Per-byte reliability (min SOVA reliability of the byte's bits; larger = better).
    pub rel: [f32; 111],
    /// Inner code syndromes are zero (or, for pre/post-sync blocks, ID is clean).
    pub inner_clean: bool,
    /// Fractional sample position of the sync (relative to the track span start).
    pub pos: f64,
    /// Sync correlation at `pos` (0 if decoded blind from a predicted position).
    pub sync_score: f32,
    /// Equalized samples and NRZ decisions (only with `ReadConfig::keep_wave`).
    pub wave: Option<Box<BlockWave>>,
}

/// Per-block waveform data for analysis and cross-track processing.
#[derive(Clone, Debug)]
pub struct BlockWave {
    /// Samples per bit used for this block.
    pub r: f64,
    /// Equalized values; `y[i]` belongs to bit `i + k0` (bit 0 = first sync bit).
    pub y: Vec<f32>,
    pub k0: i32,
    /// NRZ decisions; `a[i]` = a_{i + a0}.
    pub a: Vec<u8>,
    pub a0: i32,
    /// Target (transition domain, centered) the equalizer was trained to.
    pub target: Vec<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdStatus {
    Ok,
    Corrected,
    /// ID unusable; `syb` was inferred from position.
    Inferred,
}

#[derive(Clone, Debug, Default)]
pub struct TrackReport {
    pub sync_hits: usize,
    pub audio: SectorStats,
    pub video: SectorStats,
    /// HDV HD2 main sector (139 blocks).
    pub main: SectorStats,
    pub subcode: SectorStats,
    /// Mean squared equalizer error on clean blocks (target units).
    pub eq_mse: f32,
    /// Fitted samples per bit in the video sector.
    pub video_sps: f64,
    /// Time spent (µs) in: sync scan, ID decode of hits, block decode.
    pub timing_us: [u32; 3],
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SectorStats {
    pub expected: usize,
    pub found: usize,
    pub id_ok: usize,
    pub clean: usize,
    /// Blocks whose validated ID carries exactly the expected sync block number (strong
    /// evidence that this sector layout is really on tape).
    pub id_match: usize,
}

/// State changes caused by decoding one track, to be merged into the master channel in track
/// order (see `ReadChannel::read_track_isolated`).
#[derive(Clone)]
pub struct TrackDelta {
    trainer: Option<LsTrainer>,
    training: bool,
    rate_obs: f64,
    /// per sector: (offset, rate) measured in this track
    off_obs: [Option<(f64, f64)>; 3],
    offs_reset: bool,
    corrected_trained: u64,
}

const LEAD: isize = 12;

#[derive(Clone)]
pub struct ReadChannel {
    pub cfg: ReadConfig,
    fmt: std::sync::Arc<dyn TrackFormat>,
    /// HDV HD2 mode (main sector instead of audio/video).
    hd2: bool,
    /// Sync pattern of the primary (video / main) sector.
    pat_primary: SyncPattern,
    ip: Interpolator,
    det_f: SyncDetector,
    det_d: SyncDetector,
    design: EqDesign,
    vit: Viterbi,
    trainer: LsTrainer,
    trained: bool,
    tracks_seen: usize,
    rate: f64,
    // scratch
    x2: Vec<f32>,
    y: Vec<f32>,
    bits: Vec<u8>,
    relb: Vec<f32>,
    mse_acc: (f64, usize),
    last_mse: f32,
    soft_now: bool,
    sector_off: [Option<f64>; 3],
    /// Train on every track (used for extra bootstrap passes).
    pub force_train: bool,
    /// Blocks trained after inner-RS correction (diagnostic).
    pub corrected_trained: u64,
    /// Isolated mode: no retraining / rate update at the end of a track; the deltas are
    /// recorded instead.
    defer: bool,
    last_training: bool,
    obs_off: [Option<(f64, f64)>; 3],
    obs_reset: bool,
    /// Profiling accumulators (ns): interp, eq, viterbi, post (deframe+checks), calls.
    pub prof: [u64; 5],
}

fn bitpos(kind: SectorKind, syb: u8) -> Option<u32> {
    let s = syb as u32;
    match kind {
        SectorKind::Audio => match s {
            0 | 1 => Some(50 * s),
            2..=15 => Some(100 + 750 * (s - 2)),
            16 => Some(100 + 750 * 14),
            _ => None,
        },
        SectorKind::Video => match s {
            17 | 18 => Some(50 * (s - 17)),
            19..=167 => Some(100 + 750 * (s - 19)),
            168 => Some(100 + 750 * 149),
            _ => None,
        },
        SectorKind::Subcode => (s < 12).then_some(100 * s),
        SectorKind::Main => (s < 139).then_some(925 * s),
        SectorKind::Iti => None,
    }
}

fn nbytes_of(kind: SectorKind, syb: u8) -> usize {
    match (kind, syb) {
        (SectorKind::Subcode, _) => 12,
        (SectorKind::Main, _) => 111,
        (SectorKind::Audio, 0 | 1 | 16) | (SectorKind::Video, 17 | 18 | 168) => 6,
        _ => 90,
    }
}

fn syb_range(kind: SectorKind) -> std::ops::RangeInclusive<u8> {
    match kind {
        SectorKind::Audio => 0..=16,
        SectorKind::Video => 17..=168,
        SectorKind::Subcode => 0..=11,
        SectorKind::Main => 0..=138,
        SectorKind::Iti => 1..=0,
    }
}

impl ReadChannel {
    pub fn new(cfg: ReadConfig, fmt: std::sync::Arc<dyn TrackFormat>) -> Self {
        let hd2 = fmt.sector(SectorKind::Main).is_some();
        let mut pat_primary = if hd2 { fmt.sector(SectorKind::Main).unwrap().sync } else { SYNC_F };
        if hd2 {
            if let Ok(v) = std::env::var("DVRF_HDV_SYNC") {
                let bits = v.chars().filter(|c| *c == '0' || *c == '1').fold(0u32, |a, c| (a << 1) | (c == '1') as u32);
                pat_primary = SyncPattern { bits, len: 17 };
            }
        }
        let det_f = SyncDetector::new(pat_primary, cfg.sps, cfg.pw50);
        let det_d = SyncDetector::new(SYNC_D, cfg.sps, cfg.pw50);
        // bootstrap: no equalization, 7-tap Lorentzian transition response
        let boot: Vec<f32> = (-3..=3).map(|i| lorentzian(i as f64, cfg.pw50) as f32).collect();
        let design = EqDesign::identity(cfg.eq_half, boot);
        let vit = Viterbi::new(&transition_to_nrz(&design.target), cfg.soft);
        let ntaps = 2 * cfg.eq_half + 1;
        let trainer = LsTrainer::new(ntaps, cfg.target_len, cfg.learn_target, epr_target(cfg.target_len));
        let rate = cfg.sps;
        ReadChannel {
            cfg,
            fmt,
            hd2,
            pat_primary,
            ip: Interpolator::new(),
            det_f,
            det_d,
            design,
            vit,
            trainer,
            trained: false,
            tracks_seen: 0,
            rate,
            x2: Vec::new(),
            y: Vec::new(),
            bits: Vec::new(),
            relb: Vec::new(),
            mse_acc: (0.0, 0),
            last_mse: 0.0,
            soft_now: true,
            sector_off: [None; 3],
            force_train: false,
            corrected_trained: 0,
            defer: false,
            last_training: false,
            obs_off: [None; 3],
            obs_reset: false,
            prof: [0; 5],
        }
    }

    fn primary_kind(&self) -> SectorKind {
        if self.hd2 { SectorKind::Main } else { SectorKind::Video }
    }

    /// HD2 ID validation: the inner RS(109,99) covers ID0..ID2. Clean syndromes -> Ok;
    /// otherwise a decode with <= 5 symbol errors (and a plausible block number) -> Corrected
    /// with the corrected ID returned (the block bytes stay as read).
    fn hd2_id_check(&self, blk: &mut RawSyncBlock) -> IdCheck {
        let code = crate::format::hd2::inner();
        let mut synd = [0u8; 16];
        if code.syndromes(&blk.bytes[2..111], &mut synd) {
            return IdCheck::Ok;
        }
        let mut cw = [0u8; 109];
        cw.copy_from_slice(&blk.bytes[2..111]);
        match code.decode(&mut cw, &[]) {
            Ok(info) if info.corrected() <= 5 && cw[1] < 139 => IdCheck::Corrected { id0: cw[0], id1: cw[1], idp: cw[2], bits: info.corrected() as u8 },
            _ => IdCheck::Uncorrectable,
        }
    }

    pub fn format(&self) -> &dyn TrackFormat {
        self.fmt.as_ref()
    }

    pub fn design(&self) -> &EqDesign {
        &self.design
    }

    pub fn is_trained(&self) -> bool {
        self.trained
    }

    /// Decode one track span (high-passed samples). Blocks are appended to `out`.
    pub fn read_track(&mut self, x: &[f32], out: &mut Vec<RawSyncBlock>) -> TrackReport {
        let mut rep = TrackReport::default();
        self.mse_acc = (0.0, 0);
        let sps = self.rate;
        let len = x.len() as f64;
        let t_start = std::time::Instant::now();
        // 1. Video sector first: it has ~150 syncs, so a median-robust fit is reliable.
        //    Afterwards audio/subcode are located relative to it via the nominal layout.
        let min_dist = 40.0 * sps;
        let pk = self.primary_kind();
        let (win_c, win_h) = if self.hd2 { (5000.0, 5000.0) } else { (3000.0, 2500.0) };
        let max_tries = if self.hd2 { 100 } else { 300 };
        let training = self.force_train || !self.trained || self.tracks_seen % 8 == 0;
        self.last_training = training;
        self.obs_off = [None; 3];
        self.obs_reset = false;
        let mut anchors: [Vec<(u32, f64)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut hits: Vec<SyncHit> = Vec::new();
        let mut vfit = None;
        for attempt in 0..2 {
            let (vlo, vhi) = match (attempt, self.sector_off[1]) {
                (0, Some(o)) => ((o - win_h * sps).max(0.0), (o + win_h * sps).min(len)),
                _ => (0.0, len * 0.985),
            };
            hits.clear();
            anchors[1].clear();
            self.det_f.scan(x, vlo, vhi, self.cfg.sync_thr, min_dist, &mut hits);
            rep.sync_hits += hits.len();
            hits.sort_by(|a, b| b.score.abs().total_cmp(&a.score.abs()));
            let mut tries = 0;
            for h in hits.iter() {
                if anchors[1].len() >= 8 || tries >= max_tries {
                    break;
                }
                tries += 1;
                if let Some((kind, syb)) = self.probe_id(x, h.pos, sps, false) {
                    if kind == pk {
                        anchors[1].push((bitpos(kind, syb).unwrap(), h.pos));
                    }
                }
            }
            vfit = fit_line_consensus(&anchors[1], sps);
            if vfit.is_some() {
                break;
            }
            // window failed (e.g. partial first span or a timing jump): forget learned
            // positions and retry with a full scan
            if attempt == 0 && self.sector_off[1].is_none() {
                break;
            }
            self.sector_off = [None; 3];
            self.obs_reset = true;
        }
        let t_scan = t_start.elapsed();
        if let Some((p0v, rv)) = vfit {
            let vnom = self.fmt.sector(pk).unwrap().nominal_offset_bits as f64;
            let rel_sectors: &[(usize, SectorKind, bool)] = if self.hd2 {
                &[(2usize, SectorKind::Subcode, true)]
            } else {
                &[(0usize, SectorKind::Audio, false), (2usize, SectorKind::Subcode, true)]
            };
            for &(si, kind, det_d) in rel_sectors {
                let nom = self.fmt.sector(kind).unwrap().nominal_offset_bits as f64;
                let pred = p0v + (nom - vnom) * rv;
                let span_bits = if kind == SectorKind::Audio { 11_200.0 } else { 1_200.0 };
                let mut hs = Vec::new();
                let det = if det_d { &self.det_d } else { &self.det_f };
                det.scan(x, pred - 400.0 * rv, pred + (span_bits + 400.0) * rv, self.cfg.sync_thr, min_dist, &mut hs);
                rep.sync_hits += hs.len();
                hs.sort_by(|a, b| b.score.abs().total_cmp(&a.score.abs()));
                for h in hs.iter().take(24) {
                    if anchors[si].len() >= 4 {
                        break;
                    }
                    if let Some((k2, syb)) = self.probe_id(x, h.pos, rv, det_d) {
                        if k2 == kind {
                            let bp = bitpos(kind, syb).unwrap();
                            // must agree with the video-derived prediction within ±300 bits
                            if ((h.pos - pred) - bp as f64 * rv).abs() < 300.0 * rv {
                                anchors[si].push((bp, h.pos));
                            }
                        }
                    }
                }
                if anchors[si].is_empty() {
                    // nothing confirmed: fall back to the layout prediction
                    anchors[si].push((0, pred));
                }
            }
        }

        if std::env::var("DVRF_ANCH").is_ok() {
            eprintln!("off {:?} hits {:?} anchors {} {} {}", self.sector_off, rep.sync_hits, anchors[0].len(), anchors[1].len(), anchors[2].len());
        }
        let t_ids = t_start.elapsed();
        // 3./4. per sector fit and decode every expected block
        let kinds: &[SectorKind] = if self.hd2 {
            &[SectorKind::Main, SectorKind::Subcode]
        } else {
            &[SectorKind::Audio, SectorKind::Video, SectorKind::Subcode]
        };
        for &kind in kinds {
            let si = sector_index(kind);
            let Some((p0, r)) = fit_line(&anchors[si], sps) else {
                continue;
            };
            if kind == pk {
                rep.video_sps = r;
            }
            // remember where this sector's first sync sits within a span (for windowed scans);
            // the video scan window is placed near its start, where the anchors come from.
            let off = p0 + if kind == pk { win_c * r } else { 0.0 };
            self.obs_off[si] = Some((off, r));
            self.sector_off[si] = Some(match self.sector_off[si] {
                Some(o) if (o - off).abs() < 3000.0 * r => o + 0.3 * (off - o),
                _ => off,
            });
            let st = match kind {
                SectorKind::Audio => &mut rep.audio,
                SectorKind::Video => &mut rep.video,
                SectorKind::Main => &mut rep.main,
                _ => &mut rep.subcode,
            };
            let mut stats = SectorStats::default();
            // phase 1: locate every expected sync block
            let det = if kind == SectorKind::Subcode { &self.det_d } else { &self.det_f };
            let block_span = if kind == SectorKind::Main { 950.0 } else { 800.0 };
            let mut locs: Vec<(u8, f64, f64, f32)> = Vec::new(); // syb, bitpos, pos, score
            // flywheel: search around the fit plus the most recent measured residual,
            // seeded at the strongest anchor and run outward in both directions.
            let sybs: Vec<u8> = syb_range(kind).collect();
            let bps: Vec<f64> = sybs.iter().map(|&s| bitpos(kind, s).unwrap() as f64).collect();
            let mut found: Vec<Option<(f64, f32)>> = vec![None; sybs.len()];
            let valid: Vec<bool> = bps.iter().map(|&bp| {
                let pred = p0 + bp * r;
                pred >= 0.0 && pred + block_span * r <= len
            }).collect();
            // seed: block closest to the anchor median
            let seed = {
                let mut best = (0usize, f64::INFINITY);
                for &(abp, apos) in anchors[si].iter() {
                    let res = (apos - (p0 + abp as f64 * r)).abs();
                    if let Some(i) = bps.iter().position(|&b| b == abp as f64) {
                        if res < best.1 && valid[i] {
                            best = (i, res);
                        }
                    }
                }
                best.0
            };
            for dir in [1isize, -1] {
                let mut resid = 0.0f64;
                let mut i = seed as isize;
                if dir == -1 {
                    i -= 1;
                    if let Some(Some((p, _))) = found.get(seed) {
                        resid = p - (p0 + bps[seed] * r);
                    }
                }
                while i >= 0 && (i as usize) < sybs.len() {
                    let iu = i as usize;
                    if valid[iu] {
                        let pred = p0 + bps[iu] * r + resid;
                        let hit = det.best_in(x, pred - 2.5 * r, pred + 2.5 * r);
                        if let Some(SyncHit { pos, score }) = hit {
                            if score.abs() > 0.45 {
                                found[iu] = Some((pos, score.abs()));
                                resid = pos - (p0 + bps[iu] * r);
                            }
                        }
                    }
                    i += dir;
                }
            }
            for i in 0..sybs.len() {
                if !valid[i] {
                    continue;
                }
                match found[i] {
                    Some((pos, sc)) => locs.push((sybs[i], bps[i], pos, sc)),
                    None => locs.push((sybs[i], bps[i], p0 + bps[i] * r, 0.0)),
                }
            }
            // unmeasured blocks: interpolate the residual (pos - fit) of measured neighbours
            let resid: Vec<Option<f64>> = locs.iter().map(|l| (l.3 > 0.0).then(|| l.2 - (p0 + l.1 * r))).collect();
            for i in 0..locs.len() {
                if resid[i].is_some() {
                    continue;
                }
                let prev = (0..i).rev().find_map(|j| resid[j].map(|v| (j, v)));
                let next = (i + 1..locs.len()).find_map(|j| resid[j].map(|v| (j, v)));
                let rr = match (prev, next) {
                    (Some((j0, v0)), Some((j1, v1))) => {
                        let t = (locs[i].1 - locs[j0].1) / (locs[j1].1 - locs[j0].1);
                        v0 + t * (v1 - v0)
                    }
                    (Some((_, v)), None) | (None, Some((_, v))) => v,
                    _ => 0.0,
                };
                locs[i].2 = p0 + locs[i].1 * r + rr;
            }
            // phase 2: decode each block with its local rate (to the next sync)
            for i in 0..locs.len() {
                let (syb, bp, pos, score) = locs[i];
                stats.expected += 1;
                let nb = nbytes_of(kind, syb);
                let mut rl = r;
                if i + 1 < locs.len() {
                    let (_, bp1, pos1, _) = locs[i + 1];
                    let cand = (pos1 - pos) / (bp1 - bp);
                    if (cand / r - 1.0).abs() < 0.004 {
                        rl = cand;
                    }
                }
                let mut blk = self.decode_refined(x, pos, rl, nb, kind, syb, training);
                if std::env::var("DVRF_LOC").is_ok() && kind == SectorKind::Video && syb >= 150 {
                    eprintln!("  syb {syb} bp {bp} pred {:.1} pos {:.1} score {:.2} rl {:.5} id {:?} idsyb {} clean {}", p0 + bp * r, pos, score, rl, blk.id_status, blk.id[1], blk.inner_clean);
                }
                blk.sync_score = score;
                if score > 0.0 {
                    stats.found += 1;
                }
                if blk.id_status != IdStatus::Inferred {
                    stats.id_ok += 1;
                    let idm = if kind == SectorKind::Subcode { blk.id[1] & 0x0f } else { blk.id[1] };
                    if idm == syb {
                        stats.id_match += 1;
                    }
                }
                if blk.inner_clean {
                    stats.clean += 1;
                }
                out.push(blk);
            }
            *st = stats;
        }
        let t_dec = t_start.elapsed();
        rep.timing_us = [t_scan.as_micros() as u32, (t_ids - t_scan).as_micros() as u32, (t_dec - t_ids).as_micros() as u32];
        if self.mse_acc.1 > 0 {
            rep.eq_mse = (self.mse_acc.0 / self.mse_acc.1 as f64) as f32;
        }
        if self.defer {
            return rep;
        }
        if rep.video_sps > 0.0 {
            self.rate += 0.3 * (rep.video_sps - self.rate);
        }
        // 5. retrain
        self.tracks_seen += 1;
        if training && self.trainer.count > if self.trained { 30_000 } else { 12_000 } && !self.force_train {
            if let Some(d) = self.trainer.solve() {
                self.set_design(d);
                self.trained = true;
            }
            self.trainer.decay(0.3);
        }
        rep
    }

    /// Decode one track on a (cloned) channel without letting it learn: the training
    /// statistics and timing observations are returned as a [`TrackDelta`] that the owner of
    /// the master channel merges in track order with [`ReadChannel::apply_delta`]. `seq` is
    /// the per-head track sequence number (drives the periodic-training schedule).
    pub fn read_track_isolated(&mut self, x: &[f32], out: &mut Vec<RawSyncBlock>, seq: usize) -> (TrackReport, TrackDelta) {
        self.trainer.clear();
        self.corrected_trained = 0;
        self.tracks_seen = seq;
        self.defer = true;
        let rep = self.read_track(x, out);
        self.defer = false;
        let d = TrackDelta {
            trainer: (self.trainer.count > 0).then(|| self.trainer.clone()),
            training: self.last_training,
            rate_obs: rep.video_sps,
            off_obs: self.obs_off,
            offs_reset: self.obs_reset,
            corrected_trained: self.corrected_trained,
        };
        (rep, d)
    }

    /// Merge the effect of one isolated track decode (call in track order).
    pub fn apply_delta(&mut self, d: &TrackDelta) {
        if d.offs_reset {
            self.sector_off = [None; 3];
        }
        for si in 0..3 {
            if let Some((off, r)) = d.off_obs[si] {
                self.sector_off[si] = Some(match self.sector_off[si] {
                    Some(o) if (o - off).abs() < 3000.0 * r => o + 0.3 * (off - o),
                    _ => off,
                });
            }
        }
        if d.rate_obs > 0.0 {
            self.rate += 0.3 * (d.rate_obs - self.rate);
        }
        self.corrected_trained += d.corrected_trained;
        self.tracks_seen += 1;
        if let Some(t) = &d.trainer {
            self.trainer.merge(t);
        }
        if d.training && self.trainer.count > if self.trained { 30_000 } else { 12_000 } {
            if let Some(des) = self.trainer.solve() {
                self.set_design(des);
                self.trained = true;
            }
            self.trainer.decay(0.3);
        }
    }

    /// Start from a previously trained equalizer/target (e.g. from another tape on the
    /// same deck). Training continues from there.
    pub fn load_design(&mut self, d: EqDesign) {
        self.set_design(d);
        self.trained = true;
    }

    /// Solve the accumulated training statistics now (end of a forced training pass).
    pub fn retrain_now(&mut self) -> bool {
        if self.trainer.count < 5_000 {
            return false;
        }
        let ok = if let Some(d) = self.trainer.solve() {
            self.set_design(d);
            self.trained = true;
            true
        } else {
            false
        };
        self.trainer.decay(0.3);
        ok
    }

    fn set_design(&mut self, d: EqDesign) {
        let c = transition_to_nrz(&d.target);
        if c.len() - 1 != self.vit.memory() {
            self.vit = Viterbi::new(&c, self.cfg.soft);
        } else {
            self.vit.set_taps(&c);
        }
        self.design = d;
    }

    /// ID-only (two codeword) hard decode of a candidate sync; returns sector and syb if
    /// the ID parity checks.
    fn probe_id(&mut self, x: &[f32], pos: f64, r: f64, subcode: bool) -> Option<(SectorKind, u8)> {
        if self.hd2 && !subcode {
            // HD2: the ID is protected by the full inner RS code, so decode the whole block
            let soft = std::mem::replace(&mut self.soft_now, false);
            let blk = self.decode_block(x, pos, r, 111, SectorKind::Main, 255, false);
            self.soft_now = soft;
            if blk.id_status == IdStatus::Inferred || blk.id[1] >= 139 {
                return None;
            }
            return Some((SectorKind::Main, blk.id[1]));
        }
        let kind0 = if subcode { SectorKind::Subcode } else { SectorKind::Video };
        let soft = std::mem::replace(&mut self.soft_now, false);
        let blk = self.decode_block(x, pos, r, 6, kind0, 0, false);
        self.soft_now = soft;
        if blk.id_status != IdStatus::Ok {
            return None;
        }
        let (kind, syb) = if subcode {
            (SectorKind::Subcode, blk.id[1] & 0x0f)
        } else if blk.id[1] <= 16 {
            (SectorKind::Audio, blk.id[1])
        } else {
            (SectorKind::Video, blk.id[1])
        };
        bitpos(kind, syb).map(|_| (kind, syb))
    }

    /// Decode with decision-directed timing refinement: estimate phase offset and drift
    /// from the equalizer residual, re-sample and re-detect while it improves.
    #[allow(clippy::too_many_arguments)]
    fn decode_refined(&mut self, x: &[f32], pos: f64, r: f64, nbytes: usize, kind: SectorKind, syb: u8, train: bool) -> RawSyncBlock {
        let soft_saved = self.soft_now;
        self.soft_now = false;
        let (mut pos, mut r) = (pos, r);
        let mut best = self.decode_block(x, pos, r, nbytes, kind, syb, train);
        let (mut bpos, mut br) = (pos, r);
        let hard_ok = |b: &RawSyncBlock| -> bool {
            if b.inner_clean {
                return true;
            }
            if b.nbytes == 90 {
                let mut cw = [0u8; 85];
                cw.copy_from_slice(&b.bytes[5..90]);
                matches!(ecc::RsCode::dv_inner().decode(&mut cw, &[]), Ok(i) if i.corrected() <= 3)
            } else if b.nbytes == 111 {
                // HD2: Corrected means the RS decode succeeded with <= 5 symbol errors
                b.id_status == IdStatus::Corrected
            } else {
                false
            }
        };
        let mut ok = hard_ok(&best);
        if !ok && self.trained {
            let mut best_mse = self.last_mse;
            for _ in 0..3 {
                let (alpha, beta) = self.timing_estimate();
                let nbits = (nbytes / 3 * 25) as f64;
                if alpha.abs() < 0.02 && (beta * nbits).abs() < 0.02 {
                    break;
                }
                pos -= alpha * r;
                r *= 1.0 - beta;
                let b = self.decode_block(x, pos, r, nbytes, kind, syb, train);
                if b.inner_clean || self.last_mse < best_mse {
                    best_mse = self.last_mse;
                    best = b;
                    bpos = pos;
                    br = r;
                    if hard_ok(&best) {
                        ok = true;
                        break;
                    }
                } else {
                    break;
                }
            }
        }
        self.soft_now = soft_saved;
        if !ok && self.cfg.soft && self.soft_now && (nbytes == 90 || nbytes == 111 || nbytes == 12) {
            // soft output only where the ECC will need erasure information
            best = self.decode_block(x, bpos, br, nbytes, kind, syb, false);
        }
        best
    }

    /// LS fit of timing error tau(k) = alpha + beta*k (bits) from the last decoded block.
    fn timing_estimate(&self) -> (f64, f64) {
        let n = self.y.len();
        let f = &self.design.target;
        let lc = self.design.target_l() as isize;
        let l = lc;
        let kmin = -LEAD;
        let a = |k: isize| -> f32 {
            let j = k - kmin - l;
            if j < 0 || j as usize >= n {
                0.0
            } else {
                2.0 * self.bits[j as usize] as f32 - 1.0
            }
        };
        let z = |k: isize| -> f32 {
            let mut acc = 0.0;
            for (i, fi) in f.iter().enumerate() {
                let kk = k + lc - i as isize;
                acc += fi * (a(kk) - a(kk - 1)) * 0.5;
            }
            acc
        };
        let (mut s11, mut s12, mut s22, mut b1, mut b2) = (0f64, 0f64, 0f64, 0f64, 0f64);
        let lo = kmin + 2 * l + 3;
        let hi = kmin + n as isize - 2 * l - 3;
        for k in lo..hi {
            let yk = self.y[(k - kmin) as usize] as f64;
            let zk = z(k) as f64;
            let dz = 0.5 * (z(k + 1) - z(k - 1)) as f64;
            let e = yk - zk;
            let kf = k as f64;
            s11 += dz * dz;
            s12 += dz * dz * kf;
            s22 += dz * dz * kf * kf;
            b1 += e * dz;
            b2 += e * dz * kf;
        }
        let det = s11 * s22 - s12 * s12;
        if det.abs() < 1e-9 {
            return (0.0, 0.0);
        }
        let alpha = (b1 * s22 - b2 * s12) / det;
        let beta = (s11 * b2 - s12 * b1) / det;
        (alpha.clamp(-0.5, 0.5), beta.clamp(-0.002, 0.002))
    }

    /// Decode a block whose sync bit-0 instant is at sample `pos`, `r` samples/bit.
    #[allow(clippy::too_many_arguments)]
    fn decode_block(&mut self, x: &[f32], pos: f64, r: f64, nbytes: usize, kind: SectorKind, syb_hint: u8, train: bool) -> RawSyncBlock {
        let nbits = (nbytes / 3 * 25) as isize;
        let kmin = -LEAD;
        let n = (nbits + 2 * LEAD) as usize;
        let h = self.design.half();
        let m = 2 * n + 2 * h;
        let tp0 = std::time::Instant::now();
        self.x2.resize(m, 0.0);
        let start = pos + (kmin as f64 - h as f64 / 2.0) * r;
        self.ip.resample(x, start, r / 2.0, &mut self.x2);
        // AGC
        let ms = self.x2.iter().map(|v| v * v).sum::<f32>() / m as f32;
        let g = 1.0 / (ms.sqrt() + 1e-12);
        for v in self.x2.iter_mut() {
            *v *= g;
        }
        let tp1 = std::time::Instant::now();
        self.y.resize(n, 0.0);
        self.design.apply(&self.x2, h, n, &mut self.y);
        let tp2 = std::time::Instant::now();
        self.bits.resize(n, 0);
        self.relb.resize(n, 0.0);
        if self.cfg.soft && self.soft_now {
            self.vit.detect(&self.y, &mut self.bits, Some(&mut self.relb));
        } else {
            self.vit.detect(&self.y, &mut self.bits, None);
        }
        let tp3 = std::time::Instant::now();
        self.prof[0] += (tp1 - tp0).as_nanos() as u64;
        self.prof[1] += (tp2 - tp1).as_nanos() as u64;
        self.prof[2] += (tp3 - tp2).as_nanos() as u64;
        self.prof[4] += 1;
        let l = self.design.target_l() as isize;
        {
            // block residual energy vs decisions (timing/quality metric)
            let f = &self.design.target;
            let tl = f.len();
            let mut se = 0.0f32;
            let mut cnt = 0usize;
            for j in (tl + 1)..n {
                // y index i ↔ causal output at time j = i + l  =>  i = j - l
                let i = j as isize - l;
                if i < 0 || i as usize >= n {
                    continue;
                }
                let mut z = 0.0;
                for (q, fq) in f.iter().enumerate() {
                    let jj = j - q;
                    let t = (self.bits[jj] as f32 - self.bits[jj - 1] as f32) as f32;
                    z += fq * t;
                }
                let e = self.y[i as usize] - z;
                se += e * e;
                cnt += 1;
            }
            self.last_mse = se / cnt.max(1) as f32;
        }
        // bits[j] = a_{kmin + l + j}
        let j0 = (-2 - kmin - l) as usize;
        let mut blk = RawSyncBlock {
            kind,
            syb: syb_hint,
            id: [0; 3],
            id_status: IdStatus::Inferred,
            nbytes: nbytes as u8,
            bytes: [0; 111],
            rel: [0.0; 111],
            inner_clean: false,
            pos,
            sync_score: 0.0,
            wave: self.cfg.keep_wave.then(|| {
                Box::new(BlockWave {
                    r,
                    y: self.y[..n].to_vec(),
                    k0: kmin as i32,
                    a: self.bits[..n].to_vec(),
                    a0: (kmin + l) as i32,
                    target: self.design.target.clone(),
                })
            }),
        };
        let rel_opt = if self.cfg.soft && self.soft_now { Some(&self.relb[j0..]) } else { None };
        deframe(&self.bits[j0..], rel_opt, nbytes, &mut blk.bytes, Some(&mut blk.rel));
        let (id0, id1, idp) = (blk.bytes[2], blk.bytes[3], blk.bytes[4]);
        let idc = if nbytes == 111 { self.hd2_id_check(&mut blk) } else { ecc::id_check(id0, id1, idp) };
        match idc {
            IdCheck::Ok => {
                blk.id = [id0, id1, idp];
                blk.id_status = IdStatus::Ok;
            }
            IdCheck::Corrected { id0, id1, idp, .. } => {
                blk.id = [id0, id1, idp];
                blk.id_status = IdStatus::Corrected;
            }
            IdCheck::Uncorrectable => {
                blk.id = [id0, id1, idp];
            }
        }
        if blk.id_status != IdStatus::Inferred && nbytes == 111 {
            // the HD2 ID is RS-protected: trust it over the expected position
            blk.syb = blk.id[1];
        } else if blk.id_status != IdStatus::Inferred {
            let s = if kind == SectorKind::Subcode { blk.id[1] & 0x0f } else { blk.id[1] };
            if syb_hint == 0 && kind != SectorKind::Subcode || s == syb_hint {
                blk.syb = s;
            } else if blk.id_status == IdStatus::Corrected {
                blk.id_status = IdStatus::Inferred;
            }
        }
        let mut synd = [0u8; 16];
        blk.inner_clean = match nbytes {
            90 => ecc::RsCode::dv_inner().syndromes(&blk.bytes[5..90], &mut synd),
            111 => blk.id_status == IdStatus::Ok,
            12 => {
                let mut b = [0u8; 7];
                b.copy_from_slice(&blk.bytes[5..12]);
                ecc::rs::subcode_check(&b)
            }
            _ => blk.id_status == IdStatus::Ok,
        };
        self.prof[3] += tp3.elapsed().as_nanos() as u64;
        if train && nbytes == 111 && blk.id_status != IdStatus::Inferred {
            if blk.inner_clean || self.cfg.train_dd_all {
                self.train_on(n, kmin, l);
            } else if self.cfg.train_corrected {
                let mut cw = [0u8; 109];
                cw.copy_from_slice(&blk.bytes[2..111]);
                if let Ok(info) = crate::format::hd2::inner().decode(&mut cw, &[]) {
                    if info.corrected() <= 5 {
                        let mut fixed = blk.bytes;
                        fixed[2..111].copy_from_slice(&cw);
                        self.reencode_bits(j0, &fixed, 111, kind);
                        self.train_on(n, kmin, l);
                        self.corrected_trained += 1;
                    }
                }
            }
        } else if train && nbytes == 12 && self.hd2 && blk.inner_clean && blk.id_status == IdStatus::Ok {
            // HD2 bootstrap: the main sync is not yet trusted, so learn from the subcode sector
            self.train_on(n, kmin, l);
        } else if train && blk.id_status == IdStatus::Ok && nbytes == 90 {
            if blk.inner_clean || self.cfg.train_dd_all {
                self.train_on(n, kmin, l);
            } else if self.cfg.train_corrected {
                // decision-directed training on ECC-corrected data: rebuild the exact NRZ
                // sequence from the corrected bytes (sync from the pattern, 24/25 extra bits
                // from the detector) — essential when few blocks are error-free.
                let mut cw = [0u8; 85];
                cw.copy_from_slice(&blk.bytes[5..90]);
                if let Ok(info) = ecc::RsCode::dv_inner().decode(&mut cw, &[]) {
                    if info.corrected() <= 3 {
                        let mut fixed = blk.bytes;
                        fixed[5..90].copy_from_slice(&cw);
                        self.reencode_bits(j0, &fixed, 90, kind);
                        self.train_on(n, kmin, l);
                        self.corrected_trained += 1;
                    }
                }
            }
        }
        blk
    }

    /// Overwrite `self.bits` (from index `j0`, laid out as for `deframe`) with the NRZ
    /// sequence that encodes `bytes` (de-randomized, positions 2..nbytes), keeping the
    /// detected sync polarity and 24/25 extra bits.
    fn reencode_bits(&mut self, j0: usize, bytes: &[u8; 111], nbytes: usize, kind: SectorKind) {
        let a = &mut self.bits[j0..];
        // d_k = a_k ^ a_{k-2}, k relative to the sync start; a[k + 2] holds a_k
        let ncw = nbytes / 3;
        let nbits = ncw * 25;
        let mut d = vec![0u8; nbits];
        for k in 0..nbits {
            d[k] = a[k + 2] ^ a[k];
        }
        let mut raw = *bytes;
        crate::format::randomizer::apply_from_pos2(&mut raw[2..nbytes]);
        let put = |start: usize, v: u8, d: &mut [u8]| {
            for i in 0..8 {
                d[start + i] = (v >> (7 - i)) & 1;
            }
        };
        put(17, raw[2], &mut d);
        for c in 1..ncw {
            let base = c * 25 + 1;
            put(base, raw[3 * c], &mut d);
            put(base + 8, raw[3 * c + 1], &mut d);
            put(base + 16, raw[3 * c + 2], &mut d);
        }
        // sync: take the pattern with the detected polarity
        let pat = if kind == SectorKind::Main { self.pat_primary } else { crate::format::SYNC_F };
        let agree = (0..17).filter(|&i| a[i + 2] == pat.bit(i)).count();
        let inv = agree < 9;
        for i in 0..17 {
            a[i + 2] = pat.bit(i) ^ inv as u8;
        }
        for k in 17..nbits {
            a[k + 2] = a[k] ^ d[k];
        }
    }

    /// Add the just-decoded block (decisions assumed correct) to the LS trainer.
    fn train_on(&mut self, n: usize, kmin: isize, l: isize) {
        let h = self.design.half();
        let tl = self.cfg.target_len as isize;
        let tlh = (tl - 1) / 2;
        // a_k = bits[k - kmin - l]; valid k in [kmin+l, kmin+l+n)
        let a = |k: isize| -> f32 {
            let j = k - kmin - l;
            2.0 * self.bits[j as usize] as f32 - 1.0
        };
        let mut tv = [0f32; 15];
        let ntaps = 2 * h + 1;
        let mut se = 0.0f64;
        let mut cnt = 0usize;
        let lo = kmin + l + tlh + 2;
        let hi = kmin + l + n as isize - tlh - 1;
        let mut k = lo;
        while k < hi {
            for i in 0..tl {
                let kk = k + tlh - i;
                tv[i as usize] = (a(kk) - a(kk - 1)) * 0.5;
            }
            let c = 2 * (k - kmin) as usize + h; // center index in x2 for bit k
            let xs = &self.x2[c - h..c - h + ntaps];
            // track current MSE vs current design
            let yk = self.y[(k - kmin) as usize];
            let lc = self.design.target_l() as isize;
            let mut z = 0.0f32;
            for (i, f) in self.design.target.iter().enumerate() {
                let kk = k + lc - i as isize;
                if kk - 1 >= kmin + l && kk < kmin + l + n as isize {
                    z += f * (a(kk) - a(kk - 1)) * 0.5;
                }
            }
            se += ((yk - z) as f64).powi(2);
            cnt += 1;
            let (xs_v, t_v) = (xs.to_vec(), tv[..tl as usize].to_vec());
            self.trainer.add(&xs_v, &t_v);
            k += if self.trained { 3 } else { 1 };
        }
        self.mse_acc.0 += se;
        self.mse_acc.1 += cnt;
    }
}

fn sector_index(k: SectorKind) -> usize {
    match k {
        SectorKind::Audio => 0,
        SectorKind::Video | SectorKind::Main => 1,
        _ => 2,
    }
}

fn epr_target(len: usize) -> Vec<f32> {
    // binomial taps (PR4 -> EPR4 -> ...) normalized to center 1
    let mut c = vec![1.0f64];
    for _ in 1..len {
        let mut n = vec![0.0; c.len() + 1];
        for (i, v) in c.iter().enumerate() {
            n[i] += v;
            n[i + 1] += v;
        }
        c = n;
    }
    let mx = c[len / 2];
    c.iter().map(|v| (v / mx) as f32).collect()
}

/// Like [`fit_line`] but requires at least 3 mutually consistent anchors.
fn fit_line_consensus(pts: &[(u32, f64)], nominal: f64) -> Option<(f64, f64)> {
    if pts.len() < 3 {
        return None;
    }
    let mut offs: Vec<f64> = pts.iter().map(|&(b, p)| p - b as f64 * nominal).collect();
    offs.sort_by(|a, b| a.total_cmp(b));
    let med = offs[offs.len() / 2];
    let agree = offs.iter().filter(|o| (*o - med).abs() < 120.0 * nominal).count();
    if agree < 3 {
        return None;
    }
    fit_line(pts, nominal)
}

/// Robust LS fit of sample = p0 + bit·r. Falls back to nominal rate with one point.
fn fit_line(pts: &[(u32, f64)], nominal: f64) -> Option<(f64, f64)> {
    if pts.is_empty() {
        return None;
    }
    let mut use_: Vec<(f64, f64)> = pts.iter().map(|&(b, p)| (b as f64, p)).collect();
    // consensus on offset with nominal rate first (median of p - b*nominal)
    let mut offs: Vec<f64> = use_.iter().map(|(b, p)| p - b * nominal).collect();
    offs.sort_by(|a, b| a.total_cmp(b));
    let med = offs[offs.len() / 2];
    let tol = 120.0 * nominal; // allows ~0.1% rate error over a sector
    use_.retain(|(b, p)| (p - b * nominal - med).abs() < tol);
    let mut p0 = med;
    let mut r = nominal;
    for _ in 0..3 {
        if use_.len() < 2 {
            break;
        }
        let n = use_.len() as f64;
        let mb = use_.iter().map(|v| v.0).sum::<f64>() / n;
        let mp = use_.iter().map(|v| v.1).sum::<f64>() / n;
        let sbb = use_.iter().map(|v| (v.0 - mb).powi(2)).sum::<f64>();
        if sbb < 1.0 {
            p0 = mp - mb * r;
            break;
        }
        let sbp = use_.iter().map(|v| (v.0 - mb) * (v.1 - mp)).sum::<f64>();
        r = sbp / sbb;
        p0 = mp - mb * r;
        let before = use_.len();
        use_.retain(|(b, p)| (p - (p0 + b * r)).abs() < 2.0 * nominal);
        if use_.len() == before {
            break;
        }
    }
    if (r / nominal - 1.0).abs() > 0.002 {
        // implausible rate (false anchors / too short baseline): keep the running rate and
        // fit the offset only, from the consensus set
        r = nominal;
        let mut offs: Vec<f64> = use_.iter().map(|(b, p)| p - b * nominal).collect();
        if offs.is_empty() {
            return Some((med, nominal));
        }
        offs.sort_by(|a, b| a.total_cmp(b));
        p0 = offs[offs.len() / 2];
    }
    Some((p0, r))
}
