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
use super::eq::{EqDesign, LsTrainer, ROW};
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
    /// Re-detect SD blocks the product code cannot repair, with the bytes it did confirm as
    /// detector constraints and a block-adaptive equalizer (`redetect_sector`;
    /// `DVRF_NOREDETECT=1` disables).
    pub ecc_redetect: bool,
    /// ... also in the video sector (`DVRF_NOREDETECTV=1` disables only that).
    pub ecc_redetect_video: bool,
    /// Also decode every sync block of each scan independently (`phy::trick`, trick-play
    /// captures); the blocks go to `TrackOutput::extra`.
    pub trickplay: bool,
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
            ecc_redetect: std::env::var_os("DVRF_NOREDETECT").is_none(),
            ecc_redetect_video: std::env::var_os("DVRF_NOREDETECTV").is_none(),
            trickplay: false,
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
    /// audio-sector equalizer statistics (SD only)
    trainer_a: Option<LsTrainer>,
    training: bool,
    rate_obs: f64,
    /// per sector: (offset, rate) measured in this track
    off_obs: [Option<(f64, f64)>; 3],
    offs_reset: bool,
    corrected_trained: u64,
    /// (error-free, expected) primary-sector blocks of this track
    quality: (u32, u32),
}

impl TrackDelta {
    /// The read found less than half of its primary-sector blocks error-free: training
    /// gathered by further decoding is kept (see [`ReadChannel::absorb_training`]).
    pub fn poor_read(&self) -> bool {
        self.quality.0 * 2 < self.quality.1
    }
}

const LEAD: isize = 12;

static DBG_ANCH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
static DBG_LOC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
static DBG_NOREACQ: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
/// Half-width (channel bits) of the window searched to re-acquire sync after a timing jump.
const REACQ_BITS: f64 = 60.0;
static DBG_NOGUARD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
static DBG_TRICKREDET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
/// `DVRF_TWOSTEP`: resample to T/2 then equalize (reference path) instead of the fused FIR.
static DBG_TWOSTEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Debug switch from the environment, looked up once (not per block).
fn debug_env(cell: &std::sync::OnceLock<bool>, name: &str) -> bool {
    *cell.get_or_init(|| std::env::var_os(name).is_some())
}

#[derive(Clone)]
pub struct ReadChannel {
    pub cfg: ReadConfig,
    fmt: std::sync::Arc<dyn TrackFormat>,
    /// HDV HD2 mode (main sector instead of audio/video).
    hd2: bool,
    /// Sync pattern of the primary (video / main) sector.
    pat_primary: SyncPattern,
    ip: Interpolator,
    /// AGC lag weights from [`Interpolator::power_weights`] (lag 0 and the symmetric pairs)
    pw: [f32; 5],
    det_f: SyncDetector,
    det_d: SyncDetector,
    design: EqDesign,
    vit: Viterbi,
    trainer: LsTrainer,
    trained: bool,
    tracks_seen: usize,
    rate: f64,
    // scratch
    /// T/2 samples of the last block (after AGC); only filled for training
    x2: Vec<f32>,
    /// x2 geometry of the last decoded block: (start, step, gain, length)
    x2_geom: (f64, f64, f32, usize),
    /// even / odd samples of `x2` (two-step reference path)
    xe: Vec<f32>,
    xo: Vec<f32>,
    train_rows: Vec<[f64; ROW]>,
    tr: Vec<f32>,
    zb: Vec<f32>,
    train_d: Vec<f64>,
    y: Vec<f32>,
    bits: Vec<u8>,
    relb: Vec<f32>,
    /// A-priori known precoded data bits per Viterbi step for the next `decode_block`
    /// (empty = unconstrained), see [`Viterbi::detect_constrained`].
    cons: Vec<i8>,
    /// `train_on` uses only samples on known (`cons`) bits.
    train_known_only: bool,
    /// Constrained detection without reliabilities (first pass of the re-detection).
    cons_hard: bool,
    /// `decode_block` equalizes the block's T/2 samples left in `x2` by `train_on`.
    y_from_x2: bool,
    mse_acc: (f64, usize),
    soft_now: bool,
    sector_off: [Option<f64>; 3],
    /// Train on every track (used for extra bootstrap passes).
    pub force_train: bool,
    /// Decodes whose blocks are not output (bootstrap scoring): skip the ECC-driven
    /// re-detection, which only improves the blocks and never changes the channel state.
    pub skip_redetect: bool,
    /// Decodes whose training statistics are discarded (trick-play per-block read of a scan
    /// the normal read decoded well, see [`Self::absorb_training`]): `train_on` gathers
    /// nothing. Everything else (the re-encoded decisions of a corrected block) is unchanged,
    /// so the decoded blocks are identical.
    pub no_train_stats: bool,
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
    /// Separate equalizer / target / detector for the SD audio sector (track start).
    aux: AuxEq,
    /// (pos, rate) the last `decode_refined` settled on
    last_pr: (f64, f64),
    /// audio-sector training rows also go to the main trainer
    aux_shares: bool,
    /// Cold-start attempts rejected so far (see `pipeline::bootstrap_train`).
    pub boot_rejects: u32,
    /// Running clean-block fraction and the best design seen (steady-state watchdog).
    guard: Guard,
}

/// Equalizer set for the audio sector. The head enters the tape there: the signal is
/// several dB weaker and its high frequencies more so, so the MMSE solution differs from
/// the mid-track one. Swapped into `ReadChannel::{design, vit, trainer}` while that sector
/// is decoded. Until it has its own statistics it follows the main design.
#[derive(Clone)]
struct AuxEq {
    design: EqDesign,
    vit: Viterbi,
    trainer: LsTrainer,
    trained: bool,
    active: bool,
}

static DBG_NOAUX: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Watchdog against decision-directed drift: at low SNR the adaptive equalizer can slide
/// into a poor solution mid-stream (it trains on what it decodes). Keep the design that
/// gave the best running quality; if quality collapses to well below that, go back to it.
#[derive(Clone, Default)]
struct Guard {
    /// exponential average of the clean fraction (per track)
    ema: f64,
    n: u64,
    best: Option<(f64, EqDesign, EqDesign)>,
    since_revert: u64,
    pub reverts: u32,
}

const GUARD_ALPHA: f64 = 0.02;

pub(crate) fn bitpos(kind: SectorKind, syb: u8) -> Option<u32> {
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

/// Whether bit position `b` (relative to the sector's bit 0) is within 40 bits of a sync
/// block start of sector `kind` (with some slack beyond both ends).
fn on_sync_grid(kind: SectorKind, b: f64) -> bool {
    const TOL: f64 = 40.0;
    let (first, pitch, n) = match kind {
        SectorKind::Main => (0.0, 925.0, 139.0),
        SectorKind::Video => {
            if (b - 0.0).abs() < TOL || (b - 50.0).abs() < TOL {
                return true; // pre-sync blocks
            }
            (100.0, 750.0, 150.0)
        }
        _ => return true,
    };
    let m = ((b - first) / pitch).round();
    (-2.0..=n + 1.0).contains(&m) && (b - first - m * pitch).abs() < TOL
}

pub(crate) fn nbytes_of(kind: SectorKind, syb: u8) -> usize {
    match (kind, syb) {
        (SectorKind::Subcode, _) => 12,
        (SectorKind::Main, _) => 111,
        (SectorKind::Audio, 0 | 1 | 16) | (SectorKind::Video, 17 | 18 | 168) => 6,
        _ => 90,
    }
}

pub(crate) fn syb_range(kind: SectorKind) -> std::ops::RangeInclusive<u8> {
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
        let aux = AuxEq { design: design.clone(), vit: vit.clone(), trainer: trainer.clone(), trained: false, active: false };
        ReadChannel {
            cfg,
            fmt,
            hd2,
            pat_primary,
            ip: Interpolator::new(),
            pw: {
                let c = Interpolator::new().power_weights();
                [c[0] as f32, 2.0 * c[1] as f32, 2.0 * c[2] as f32, 2.0 * c[3] as f32, 2.0 * c[4] as f32]
            },
            det_f,
            det_d,
            design,
            vit,
            trainer,
            trained: false,
            tracks_seen: 0,
            rate,
            x2: Vec::new(),
            x2_geom: (0.0, 0.0, 0.0, 0),
            xe: Vec::new(),
            xo: Vec::new(),
            train_rows: Vec::new(),
            tr: Vec::new(),
            zb: Vec::new(),
            train_d: Vec::new(),
            y: Vec::new(),
            bits: Vec::new(),
            relb: Vec::new(),
            cons: Vec::new(),
            train_known_only: false,
            cons_hard: false,
            y_from_x2: false,
            mse_acc: (0.0, 0),
            soft_now: true,
            sector_off: [None; 3],
            force_train: false,
            skip_redetect: false,
            no_train_stats: false,
            corrected_trained: 0,
            defer: false,
            last_training: false,
            obs_off: [None; 3],
            obs_reset: false,
            prof: [0; 5],
            aux,
            last_pr: (0.0, 0.0),
            aux_shares: true,
            boot_rejects: 0,
            guard: Guard::default(),
        }
    }

    // --- accessors for the trick-play scan reader (`phy::trick`) ---
    pub(crate) fn is_hd2(&self) -> bool {
        self.hd2
    }
    pub(crate) fn rate_now(&self) -> f64 {
        self.rate
    }
    pub(crate) fn det_primary(&self) -> &SyncDetector {
        &self.det_f
    }
    pub(crate) fn det_subcode(&self) -> &SyncDetector {
        &self.det_d
    }
    pub(crate) fn probe_id_pub(&mut self, x: &[f32], pos: f64, r: f64, subcode: bool) -> Option<(SectorKind, u8)> {
        self.probe_id(x, pos, r, subcode)
    }
    /// (pos, rate) the last refined decode settled on.
    pub(crate) fn last_refined(&self) -> (f64, f64) {
        self.last_pr
    }
    /// `decode_refined` (no training) with the audio-sector equalizer swapped in for audio.
    pub(crate) fn decode_with_sector_eq(&mut self, x: &[f32], pos: f64, r: f64, nb: usize, kind: SectorKind, syb: u8, train: bool) -> RawSyncBlock {
        let aux = kind == SectorKind::Audio && self.aux_enabled();
        if aux {
            self.swap_aux();
        }
        let b = self.decode_refined(x, pos, r, nb, kind, syb, train);
        if aux {
            self.swap_aux();
        }
        b
    }

    /// After [`Self::read_track_isolated`] and more decoding on the same channel (e.g.
    /// [`Self::scan_blocks`]), when the per-track read found less than half of its
    /// primary-sector blocks error-free (trick play: the scan is not one track): put all
    /// training statistics gathered since into `d` (`trained`: the extra decoding trained
    /// on blocks, so the delta counts as training), and the bit rate `rate` measured by
    /// that decoding in place of the read's. Otherwise `d` stays as the read left it
    /// (normal play trains exactly as without the extra decoding).
    pub fn absorb_training(&self, d: &mut TrackDelta, trained: bool, rate: Option<f64>) {
        if !d.poor_read() {
            return;
        }
        d.trainer = (self.trainer.count > 0).then(|| self.trainer.clone());
        d.trainer_a = (self.aux.trainer.count > 0).then(|| self.aux.trainer.clone());
        d.training |= trained;
        if let Some(r) = rate {
            d.rate_obs = r;
        }
    }

    /// Training rows gathered so far (main + audio-sector equalizer).
    pub fn training_rows(&self) -> usize {
        self.trainer.count + self.aux.trainer.count
    }

    /// Exchange the main and the audio-sector equalizer sets.
    fn swap_aux(&mut self) {
        std::mem::swap(&mut self.design, &mut self.aux.design);
        std::mem::swap(&mut self.vit, &mut self.aux.vit);
        std::mem::swap(&mut self.trainer, &mut self.aux.trainer);
        self.aux.active = !self.aux.active;
    }

    fn aux_enabled(&self) -> bool {
        !self.hd2 && !debug_env(&DBG_NOAUX, "DVRF_NOAUX")
    }

    /// Solve the audio-sector statistics if there are enough.
    fn solve_aux(&mut self, min: usize) {
        if self.aux.trainer.count > min {
            if let Some(d) = self.aux.trainer.solve() {
                let c = transition_to_nrz(&d.target);
                if c.len() - 1 != self.aux.vit.memory() {
                    self.aux.vit = Viterbi::new(&c, self.cfg.soft);
                } else {
                    self.aux.vit.set_taps(&c);
                }
                self.aux.design = d;
                self.aux.trained = true;
            }
            self.aux.trainer.decay(0.3);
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
        if code.is_valid(&blk.bytes[2..111]) {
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
        let out0 = out.len();
        // audio blocks decoded this track: (out index, pos, rate)
        let mut audio_at: Vec<(usize, f64, f64)> = Vec::new();
        let mut vfit = None;
        for attempt in 0..2 {
            let (vlo, vhi) = match (attempt, self.sector_off[1]) {
                (0, Some(o)) => ((o - win_h * sps).max(0.0), (o + win_h * sps).min(len)),
                _ => (0.0, len * 0.985),
            };
            hits.clear();
            anchors[1].clear();
            {
                let _p = crate::prof::scope(crate::prof::Stage::SyncScan);
                self.det_f.scan(x, vlo, vhi, self.cfg.sync_thr, min_dist, &mut hits);
            }
            rep.sync_hits += hits.len();
            hits.sort_by(|a, b| b.score.abs().total_cmp(&a.score.abs()));
            // Probe in score order. The correlator separates true syncs from data only
            // weakly, so once one anchor is validated, hits off its sync-block grid are
            // deferred, and only probed if the on-grid ones yield fewer than 4 anchors (a
            // false first anchor); with 4+ consistent anchors they essentially never
            // decode, and on HDV each failed probe is a full block decode.
            let mut tries = 0;
            let mut deferred: Vec<SyncHit> = Vec::new();
            for pass in 0..2 {
                let list: Vec<SyncHit> = if pass == 0 { hits.clone() } else { std::mem::take(&mut deferred) };
                if pass == 1 && anchors[1].len() >= 4 {
                    break;
                }
                for h in list {
                    if anchors[1].len() >= 8 || tries >= max_tries {
                        break;
                    }
                    if pass == 0 {
                        if let Some(&(bp0, p0)) = anchors[1].first() {
                            if !on_sync_grid(pk, bp0 as f64 + (h.pos - p0) / sps) {
                                deferred.push(h);
                                continue;
                            }
                        }
                    }
                    tries += 1;
                    if let Some((kind, syb)) = self.probe_id(x, h.pos, sps, false) {
                        if kind == pk {
                            anchors[1].push((bitpos(kind, syb).unwrap(), h.pos));
                        }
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
                let _p = crate::prof::scope(crate::prof::Stage::SyncScan);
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

        if debug_env(&DBG_ANCH, "DVRF_ANCH") {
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
            let use_aux = kind == SectorKind::Audio && self.aux_enabled();
            if use_aux {
                self.swap_aux();
            }
            // the audio set trains on every track (its rows also feed the main trainer;
            // training it only on the periodic schedule cost 4x the video failures on LP)
            let training = if use_aux { training || self.trained } else { training };
            let st = match kind {
                SectorKind::Audio => &mut rep.audio,
                SectorKind::Video => &mut rep.video,
                SectorKind::Main => &mut rep.main,
                _ => &mut rep.subcode,
            };
            let mut stats = SectorStats::default();
            // (out index, pos, rate) of this sector's blocks
            let mut blk_at: Vec<(usize, f64, f64)> = Vec::new();
            let sec0 = out.len();
            // phase 1: locate every expected sync block
            let det_owned = if kind == SectorKind::Subcode { self.det_d.clone() } else { self.det_f.clone() };
            let det = &det_owned;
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
            let reacq_off = kind == SectorKind::Subcode || debug_env(&DBG_NOREACQ, "DVRF_NOREACQ");
            let mut reacquired = 0u32;
            for dir in [1isize, -1] {
                let mut resid = 0.0f64;
                let mut misses = 0u32;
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
                        let hit = {
                            let _p = crate::prof::scope(crate::prof::Stage::SyncScan);
                            det.best_in(x, pred - 2.5 * r, pred + 2.5 * r)
                        };
                        let mut ok = false;
                        if let Some(SyncHit { pos, score }) = hit {
                            if score.abs() > 0.45 {
                                found[iu] = Some((pos, score.abs()));
                                resid = pos - (p0 + bps[iu] * r);
                                ok = true;
                                misses = 0;
                            }
                        }
                        if !ok {
                            misses += 1;
                            // timing jump (seen on post-EQ testpoint captures: the read goes
                            // on several bits off): after two misses in a row, search a wide
                            // window and accept a hit only if its ID names this very block
                            if misses >= 2 && !reacq_off {
                                let _p = crate::prof::scope(crate::prof::Stage::SyncScan);
                                let mut hs = Vec::new();
                                det.scan(x, (pred - REACQ_BITS * r).max(0.0), (pred + REACQ_BITS * r).min(len), self.cfg.sync_thr, 40.0 * r, &mut hs);
                                hs.sort_by(|a, b| b.score.abs().total_cmp(&a.score.abs()));
                                for h in hs.iter().take(6) {
                                    if (h.pos - pred).abs() <= 2.5 * r {
                                        continue;
                                    }
                                    if let Some((k2, s2)) = self.probe_id(x, h.pos, r, kind == SectorKind::Subcode) {
                                        if k2 == kind && s2 == sybs[iu] {
                                            found[iu] = Some((h.pos, h.score.abs()));
                                            resid = h.pos - (p0 + bps[iu] * r);
                                            misses = 0;
                                            reacquired += 1;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    i += dir;
                }
            }
            if reacquired > 0 && debug_env(&DBG_LOC, "DVRF_LOC") {
                eprintln!("  {kind:?}: sync re-acquired {reacquired}x after a timing jump");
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
                if debug_env(&DBG_LOC, "DVRF_LOC") && kind == SectorKind::Video && (syb >= 150 || std::env::var_os("DVRF_LOCALL").is_some()) {
                    eprintln!("  syb {syb} bp {bp} pred {:.1} pos {:.1} score {:.2} rl {:.5} id {:?} idsyb {} clean {}", p0 + bp * r, pos, score, rl, blk.id_status, blk.id[1], blk.inner_clean);
                }
                blk.sync_score = score;
                if nb == 90 {
                    blk_at.push((out.len(), self.last_pr.0, self.last_pr.1));
                    if kind == SectorKind::Audio {
                        audio_at.push((out.len(), self.last_pr.0, self.last_pr.1));
                    }
                }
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
            // trick play: a video sector read that found less than a quarter of its blocks
            // error-free is a scan across tracks, not this sector: the costly video
            // re-detection is skipped there (the per-block reader decodes those blocks; same
            // output on the reverse / mixed test captures, half the read time in reverse;
            // `DVRF_TRICK_REDETECT=1` re-detects anyway)
            let crossed = self.cfg.trickplay && kind == SectorKind::Video && stats.clean * 4 < stats.expected && !debug_env(&DBG_TRICKREDET, "DVRF_TRICK_REDETECT");
            *st = stats;
            if use_aux && training && self.trained {
                self.train_audio_from_ecc(x, &out[out0..], out0, &audio_at);
            }
            // (after the training above: training on the rows the re-detection recovers
            // measurably hurt, LP 2026-11-25)
            if matches!(kind, SectorKind::Audio | SectorKind::Video) && self.trained && !self.force_train && !self.skip_redetect && !crossed && self.cfg.ecc_redetect && (kind == SectorKind::Audio || self.cfg.ecc_redetect_video) {
                self.redetect_sector(kind, x, &mut out[sec0..], sec0, &blk_at);
            }
            if use_aux {
                self.swap_aux();
            }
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
        if !self.force_train {
            self.solve_aux(if self.aux.trained { 30_000 } else { 12_000 });
        }
        rep
    }

    /// Decode one track on a (cloned) channel without letting it learn: the training
    /// statistics and timing observations are returned as a [`TrackDelta`] that the owner of
    /// the master channel merges in track order with [`ReadChannel::apply_delta`]. `seq` is
    /// the per-head track sequence number (drives the periodic-training schedule).
    pub fn read_track_isolated(&mut self, x: &[f32], out: &mut Vec<RawSyncBlock>, seq: usize) -> (TrackReport, TrackDelta) {
        self.trainer.clear();
        self.aux.trainer.clear();
        self.corrected_trained = 0;
        self.tracks_seen = seq;
        self.defer = true;
        let rep = self.read_track(x, out);
        self.defer = false;
        let d = TrackDelta {
            trainer: (self.trainer.count > 0).then(|| self.trainer.clone()),
            trainer_a: (self.aux.trainer.count > 0).then(|| self.aux.trainer.clone()),
            training: self.last_training,
            rate_obs: rep.video_sps,
            off_obs: self.obs_off,
            offs_reset: self.obs_reset,
            corrected_trained: self.corrected_trained,
            quality: {
                let st = if self.hd2 { rep.main } else { rep.video };
                (st.clean as u32, st.expected as u32)
            },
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
        self.watch(d.quality);
        if let Some(t) = &d.trainer {
            self.trainer.merge(t);
        }
        if d.training && self.trainer.count > if self.trained { 30_000 } else { 12_000 } {
            let _p = crate::prof::scope(crate::prof::Stage::Solve);
            if let Some(des) = self.trainer.solve() {
                self.set_design(des);
                self.trained = true;
            }
            self.trainer.decay(0.3);
        }
        if let Some(t) = &d.trainer_a {
            self.aux.trainer.merge(t);
        }
        {
            let _p = crate::prof::scope(crate::prof::Stage::Solve);
            self.solve_aux(if self.aux.trained { 30_000 } else { 12_000 });
        }
    }

    /// Start from a previously trained equalizer/target (e.g. from another tape on the
    /// same deck). Training continues from there.
    pub fn load_design(&mut self, d: EqDesign) {
        self.set_design(d);
        self.trained = true;
    }

    /// Quality of the current channel on some tracks, without changing it: number of
    /// primary-sector blocks whose ID checks plus (weighted) error-free ones.
    pub fn score_on(&self, tracks: &[&Vec<f32>]) -> usize {
        let mut rc = self.clone();
        rc.force_train = false;
        rc.skip_redetect = true;
        rc.trained = true;
        rc.tracks_seen = 1; // not a training track
        let mut sc = 0;
        let mut blocks = Vec::new();
        for t in tracks {
            blocks.clear();
            let r = rc.read_track(t, &mut blocks);
            let st = if self.hd2 { r.main } else { r.video };
            sc += st.id_ok + 4 * st.clean + r.audio.clean;
        }
        sc
    }

    /// The untrained start: pass-through equalizer, Lorentzian bootstrap target.
    pub fn start_design(&self) -> EqDesign {
        let boot: Vec<f32> = (-3..=3).map(|i| lorentzian(i as f64, self.cfg.pw50) as f32).collect();
        EqDesign::identity(self.cfg.eq_half, boot)
    }

    fn watch(&mut self, (clean, expected): (u32, u32)) {
        if expected == 0 || !self.trained || debug_env(&DBG_NOGUARD, "DVRF_NOGUARD") {
            return;
        }
        let g = &mut self.guard;
        let q = clean as f64 / expected as f64;
        g.n += 1;
        g.since_revert += 1;
        g.ema = if g.n == 1 { q } else { g.ema + GUARD_ALPHA * (q - g.ema) };
        if g.n < 50 {
            return;
        }
        if g.best.as_ref().is_none_or(|b| g.ema >= b.0) {
            g.best = Some((g.ema, self.design.clone(), self.aux.design.clone()));
            return;
        }
        let (bq, bd, ba) = g.best.clone().unwrap();
        if bq > 0.1 && g.ema < 0.5 * bq && g.since_revert > 150 {
            g.since_revert = 0;
            g.reverts += 1;
            // restart from the earlier design, with fresh statistics (the accumulated ones
            // describe the bad solution) and the quality estimate reset to that design's
            g.ema = bq;
            self.trainer.clear();
            self.aux.trainer.clear();
            self.set_design(bd);
            if self.aux.trained {
                let c = transition_to_nrz(&ba.target);
                self.aux.vit = Viterbi::new(&c, self.cfg.soft);
                self.aux.design = ba;
            }
        }
    }

    /// Design reverts by the drift watchdog (diagnostic).
    pub fn guard_reverts(&self) -> u32 {
        self.guard.reverts
    }

    /// Forget that the channel is trained (the next tracks bootstrap it again).
    pub fn reject_training(&mut self) {
        self.trained = false;
        self.boot_rejects += 1;
    }

    /// Replace the design (and restart its training statistics).
    pub fn restart_with(&mut self, d: EqDesign) {
        self.trainer.clear();
        self.aux.trainer.clear();
        self.aux.trained = false;
        self.trained = false;
        self.set_design(d);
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
        self.solve_aux(5_000);
        ok
    }

    fn set_design(&mut self, d: EqDesign) {
        let c = transition_to_nrz(&d.target);
        if c.len() - 1 != self.vit.memory() {
            self.vit = Viterbi::new(&c, self.cfg.soft);
        } else {
            self.vit.set_taps(&c);
        }
        if !self.aux.trained && !self.aux.active {
            self.aux.design = d.clone();
            self.aux.vit = self.vit.clone();
        }
        self.design = d;
    }

    /// ID-only (two codeword) hard decode of a candidate sync; returns sector and syb if
    /// the ID parity checks.
    fn probe_id(&mut self, x: &[f32], pos: f64, r: f64, subcode: bool) -> Option<(SectorKind, u8)> {
        let t0 = crate::prof::start();
        let res = self.probe_id_inner(x, pos, r, subcode);
        crate::prof::add(if res.is_some() { crate::prof::Stage::ProbeId } else { crate::prof::Stage::ProbeMiss }, t0);
        res
    }

    fn probe_id_inner(&mut self, x: &[f32], pos: f64, r: f64, subcode: bool) -> Option<(SectorKind, u8)> {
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
            let mut best_mse = self.block_mse();
            for _ in 0..3 {
                let (alpha, beta) = self.timing_estimate();
                let nbits = (nbytes / 3 * 25) as f64;
                if alpha.abs() < 0.02 && (beta * nbits).abs() < 0.02 {
                    break;
                }
                pos -= alpha * r;
                r *= 1.0 - beta;
                let b = self.decode_block(x, pos, r, nbytes, kind, syb, train);
                let mse = self.block_mse();
                if b.inner_clean || mse < best_mse {
                    best_mse = mse;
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
        self.last_pr = (bpos, br);
        if !ok && self.cfg.soft && self.soft_now && (nbytes == 90 || nbytes == 111 || nbytes == 12) {
            // soft output only where the ECC will need erasure information
            best = self.decode_block(x, bpos, br, nbytes, kind, syb, false);
        }
        best
    }

    /// LS fit of timing error tau(k) = alpha + beta*k (bits) from the last decoded block.
    fn timing_estimate(&self) -> (f64, f64) {
        let _p = crate::prof::scope(crate::prof::Stage::TimingEst);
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
        if hi <= lo {
            return (0.0, 0.0);
        }
        // z(k) for k in lo-1 ..= hi, computed once (same arithmetic as the closure)
        let zs: Vec<f32> = (lo - 1..=hi).map(z).collect();
        for k in lo..hi {
            let i = (k - lo + 1) as usize;
            let yk = self.y[(k - kmin) as usize] as f64;
            let zk = zs[i] as f64;
            let dz = 0.5 * (zs[i + 1] - zs[i - 1]) as f64;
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

    /// Residual energy of the last decoded block vs its decisions (timing/quality metric
    /// for the refinement loop; computed only when needed).
    fn block_mse(&mut self) -> f32 {
        let _p = crate::prof::scope(crate::prof::Stage::BlockPost);
        let n = self.y.len();
        let l = self.design.target_l() as isize;
        {
            // block residual energy vs decisions (timing/quality metric)
            // same arithmetic as the per-j loop (z summed over q in order, e² summed over j
            // in order), but z is built tap-outer over contiguous arrays so it vectorizes
            let f = &self.design.target;
            let tl = f.len();
            // valid j: tl+1 <= j < n and 0 <= j - l < n
            let j0 = (tl + 1).max(l.max(0) as usize);
            let j1 = n.min((n as isize + l).max(0) as usize);
            let mut se = 0.0f32;
            let mut cnt = 0usize;
            if j1 > j0 {
                let m = j1 - j0;
                self.tr.clear();
                self.tr.extend(self.bits[..n].windows(2).map(|w| w[1] as f32 - w[0] as f32));
                // tr[jj - 1] = bits[jj] - bits[jj - 1]
                self.zb.clear();
                self.zb.resize(m, 0.0);
                for (q, &fq) in f.iter().enumerate() {
                    let src = &self.tr[j0 - q - 1..j0 - q - 1 + m];
                    for (z, &t) in self.zb.iter_mut().zip(src) {
                        *z += fq * t;
                    }
                }
                let ys = &self.y[(j0 as isize - l) as usize..(j1 as isize - l) as usize];
                for (&yv, &z) in ys.iter().zip(self.zb.iter()) {
                    let e = yv - z;
                    se += e * e;
                }
                cnt = m;
            }
            se / cnt.max(1) as f32
        }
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
        let start = pos + (kmin as f64 - h as f64 / 2.0) * r;
        self.y.resize(n, 0.0);
        if debug_env(&DBG_TWOSTEP, "DVRF_TWOSTEP") {
            let pr = crate::prof::scope(crate::prof::Stage::Resample);
            self.x2.resize(m, 0.0);
            self.ip.resample(x, start, r / 2.0, &mut self.x2);
            // AGC
            // energy with 16 partial sums (vectorizes; a single f32 chain is latency bound)
            let ms = {
                let mut acc = [0f32; 16];
                let mut it = self.x2.chunks_exact(16);
                for c in &mut it {
                    for (a, &v) in acc.iter_mut().zip(c) {
                        *a += v * v;
                    }
                }
                for (a, &v) in acc.iter_mut().zip(it.remainder()) {
                    *a += v * v;
                }
                acc.iter().sum::<f32>() / m as f32
            };
            let g = 1.0 / (ms.sqrt() + 1e-12);
            self.xe.resize(m / 2, 0.0);
            self.xo.resize(m / 2, 0.0);
            for ((p, e), o) in self.x2.chunks_exact_mut(2).zip(self.xe.iter_mut()).zip(self.xo.iter_mut()) {
                p[0] *= g;
                p[1] *= g;
                *e = p[0];
                *o = p[1];
            }
            self.x2_geom = (start, r / 2.0, g, m);
            drop(pr);
            let _pr = crate::prof::scope(crate::prof::Stage::Equalize);
            self.design.apply_eo(&self.xe, &self.xo, n, &mut self.y);
        } else if self.y_from_x2 && self.x2_geom.0 == start && self.x2_geom.3 == m {
            // re-equalize the T/2 samples `train_on` interpolated for this very block (with
            // a block-specific design: the fused interpolator+equalizer cache would miss)
            let _pr = crate::prof::scope(crate::prof::Stage::Equalize);
            self.design.apply(&self.x2, h, n, &mut self.y[..n]);
        } else {
            let _pr = crate::prof::scope(crate::prof::Stage::Resample);
            // AGC: mean square of the T/2 samples, predicted from the input autocorrelation
            // over the span of the T/2 grid (interpolation at uniformly spread phases scales
            // lag d by `pw[d]`; out-of-range samples count as 0). Cheaper than interpolating.
            let g = {
                let lo = start.ceil();
                let hi = (start + (m - 1) as f64 * r / 2.0).floor();
                let span = (hi - lo + 1.0).max(1.0);
                let a = (lo.max(0.0) as usize).min(x.len());
                let b = ((hi + 1.0).max(0.0) as usize).min(x.len()).max(a);
                let xs = &x[a..b];
                let mut ms = 0.0f32;
                for (d, &c) in self.pw.iter().enumerate() {
                    if d >= xs.len() {
                        break;
                    }
                    let mut acc = [0f32; 16];
                    let (u, v) = (&xs[..xs.len() - d], &xs[d..]);
                    let mut iu = u.chunks_exact(16);
                    let mut iv = v.chunks_exact(16);
                    for (cu, cv) in (&mut iu).zip(&mut iv) {
                        for ((s, &p), &q) in acc.iter_mut().zip(cu).zip(cv) {
                            *s += p * q;
                        }
                    }
                    for ((s, &p), &q) in acc.iter_mut().zip(iu.remainder()).zip(iv.remainder()) {
                        *s += p * q;
                    }
                    ms += c * acc.iter().sum::<f32>();
                }
                1.0 / ((ms / span as f32).max(0.0).sqrt() + 1e-12)
            };
            self.x2_geom = (start, r / 2.0, g, 0);
            // bit k (index 0..n) sits at pos + (kmin + k) * r
            super::fused::apply_cached(&self.ip, &self.design.w, x, pos + kmin as f64 * r, r, self.design.dc, g, &mut self.y[..n]);
            // (x2 stays empty: train_on interpolates it on demand)
            let _ = m;
        }
        let tp1 = tp0;
        let tp2 = std::time::Instant::now();
        self.bits.resize(n, 0);
        self.relb.resize(n, 0.0);
        if !self.cons.is_empty() && self.cons_hard {
            let _p = crate::prof::scope(crate::prof::Stage::ViterbiHard);
            self.vit.detect_constrained(&self.y, &mut self.bits, None, &self.cons);
        } else if !self.cons.is_empty() {
            let _p = crate::prof::scope(crate::prof::Stage::ViterbiSoft);
            self.vit.detect_constrained(&self.y, &mut self.bits, Some(&mut self.relb), &self.cons);
            for r in self.relb.iter_mut() {
                *r = r.min(1e3);
            }
        } else if self.cfg.soft && self.soft_now {
            let _p = crate::prof::scope(crate::prof::Stage::ViterbiSoft);
            self.vit.detect(&self.y, &mut self.bits, Some(&mut self.relb));
        } else {
            let _p = crate::prof::scope(crate::prof::Stage::ViterbiHard);
            self.vit.detect(&self.y, &mut self.bits, None);
        }
        let tp3 = std::time::Instant::now();
        self.prof[0] += (tp1 - tp0).as_nanos() as u64;
        self.prof[1] += (tp2 - tp1).as_nanos() as u64;
        self.prof[2] += (tp3 - tp2).as_nanos() as u64;
        self.prof[4] += 1;
        let pr = crate::prof::scope(crate::prof::Stage::BlockPost);
        let l = self.design.target_l() as isize;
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
        let rel_opt = if (self.cfg.soft && self.soft_now) || (!self.cons.is_empty() && !self.cons_hard) { Some(&self.relb[j0..]) } else { None };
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
        blk.inner_clean = match nbytes {
            90 => ecc::RsCode::dv_inner().is_valid(&blk.bytes[5..90]),
            111 => blk.id_status == IdStatus::Ok,
            12 => {
                let mut b = [0u8; 7];
                b.copy_from_slice(&blk.bytes[5..12]);
                ecc::rs::subcode_check(&b)
            }
            _ => blk.id_status == IdStatus::Ok,
        };
        self.prof[3] += tp3.elapsed().as_nanos() as u64;
        drop(pr);
        if train && nbytes == 111 && blk.id_status != IdStatus::Inferred {
            if blk.inner_clean || self.cfg.train_dd_all {
                self.train_on(x, n, kmin, l);
            } else if self.cfg.train_corrected {
                let mut cw = [0u8; 109];
                cw.copy_from_slice(&blk.bytes[2..111]);
                if let Ok(info) = crate::format::hd2::inner().decode(&mut cw, &[]) {
                    if info.corrected() <= 5 {
                        let mut fixed = blk.bytes;
                        fixed[2..111].copy_from_slice(&cw);
                        self.reencode_bits(j0, &fixed, 111, kind);
                        self.train_on(x, n, kmin, l);
                        self.corrected_trained += 1;
                    }
                }
            }
        } else if train && nbytes == 12 && self.hd2 && blk.inner_clean && blk.id_status == IdStatus::Ok {
            // HD2 bootstrap: the main sync is not yet trusted, so learn from the subcode sector
            self.train_on(x, n, kmin, l);
        } else if train && blk.id_status == IdStatus::Ok && nbytes == 90 {
            if blk.inner_clean || self.cfg.train_dd_all {
                self.train_on(x, n, kmin, l);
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
                        self.train_on(x, n, kmin, l);
                        self.corrected_trained += 1;
                    }
                }
            }
        }
        blk
    }

    /// Product-decode the audio sector of this track and train (the audio equalizer, which
    /// is swapped in) on rows that only the ECC recovered: those are the weakest blocks, at
    /// the head's entry into the tape, and the ones the equalizer most needs to learn.
    fn train_audio_from_ecc(&mut self, x: &[f32], blocks: &[RawSyncBlock], base: usize, at: &[(usize, f64, f64)]) {
        use crate::track::{DecodeOptions, RowStatus, Sector};
        let mut sec = Sector::new(2, 14);
        for b in blocks.iter().filter(|b| b.kind == SectorKind::Audio) {
            sec.insert(b);
        }
        let before: Vec<RowStatus> = sec.status.clone();
        if before.iter().filter(|s| **s == RowStatus::Clean).count() == 14 {
            return;
        }
        sec.decode(ecc::RsCode::dv_audio_outer(), &DecodeOptions::default());
        // ID0 per half (the high nibble differs between syb 2..10 and 11..15)
        let mut id0 = [None; 2];
        for b in blocks.iter().filter(|b| b.kind == SectorKind::Audio && b.id_status == IdStatus::Ok && (2..=15).contains(&b.syb)) {
            id0[(b.syb > 10) as usize].get_or_insert(b.id[0]);
        }
        let kmin = -LEAD;
        let nbits = (90 / 3 * 25) as isize;
        let n = (nbits + 2 * LEAD) as usize;
        for &(oi, pos, r) in at {
            let b = &blocks[oi - base];
            if !(2..=15).contains(&b.syb) {
                continue;
            }
            let row = (b.syb - 2) as usize;
            // only rows the inner decoder could not train on (clean / <= 3 hard corrections
            // are trained in decode_block already)
            let st = sec.status[row];
            if !st.good() || b.inner_clean || matches!(st, RowStatus::InnerCorrected(c) if c <= 3 && before[row] != RowStatus::Failed) {
                continue;
            }
            let id = if b.id_status == IdStatus::Ok {
                [b.id[0], b.id[1], b.id[2]]
            } else if let Some(i0) = id0[(b.syb > 10) as usize] {
                [i0, b.syb, ecc::id_parity(i0, b.syb)]
            } else {
                continue;
            };
            let soft = std::mem::replace(&mut self.soft_now, false);
            let _ = self.decode_block(x, pos, r, 90, SectorKind::Audio, b.syb, false);
            self.soft_now = soft;
            let mut fixed = [0u8; 111];
            fixed[2..5].copy_from_slice(&id);
            fixed[5..90].copy_from_slice(&sec.data[row]);
            let l = self.design.target_l() as isize;
            let j0 = (-2 - kmin - l) as usize;
            self.reencode_bits(j0, &fixed, 90, SectorKind::Audio);
            self.train_on(x, n, kmin, l);
            self.corrected_trained += 1;
        }
    }

    /// ECC feedback to the detector ("turbo equalization lite") for an SD audio or video
    /// sector: product-decode the sector; for every row still bad, the bytes its column codes
    /// confirmed, the ID and the sync are a-priori known. Re-detect the block with those
    /// data bits as trellis constraints and with a block-adaptive equalizer fitted (LS) on
    /// the known bits only: error events can no longer run through known bits, and the
    /// equalizer follows the block's own channel (at the head's entry into the tape it
    /// changes from block to block). The product decoder then gets another try, and the
    /// bytes it confirms in that round constrain the next. Only sectors that do not decode
    /// completely cost anything.
    fn redetect_sector(&mut self, kind: SectorKind, x: &[f32], blocks: &mut [RawSyncBlock], base: usize, at: &[(usize, f64, f64)]) {
        use crate::track::{DecodeOptions, RowStatus, Sector};
        // re-detection rounds (LP: 1 round gets ~70 % of the gain, more than 3 nothing)
        const ROUNDS: usize = 3;
        // weight of the channel's own statistics in the per-block equalizer fit, in rows
        // (LP audio rows recovered: 3 -> 51080, 10 -> 51273, 30 -> 50868, 100 -> 49374)
        const ADAPT_PRIOR: f64 = 10.0;
        let (first, rows, outer, split) = match kind {
            SectorKind::Audio => (2u8, 14usize, ecc::RsCode::dv_audio_outer(), 11u8),
            _ => (19u8, 149usize, ecc::RsCode::dv_video_outer(), 157u8),
        };
        let last = first + rows as u8 - 1;
        let opts = DecodeOptions::default();
        // ID0 per class (data / parity sync blocks differ in the high nibble): majority of
        // the error-free IDs, at least two agreeing
        let mut id0 = [None; 2];
        for (cl, v) in id0.iter_mut().enumerate() {
            let mut h = [0u16; 256];
            for b in blocks.iter().filter(|b| b.kind == kind && b.id_status == IdStatus::Ok && (first..=last).contains(&b.syb) && (b.syb >= split) as usize == cl) {
                h[b.id[0] as usize] += 1;
            }
            let (i, &c) = h.iter().enumerate().max_by_key(|(_, c)| **c).unwrap();
            if c >= 2 {
                *v = Some(i as u8);
            }
        }
        let mut prev_good = usize::MAX;
        // confirmed-byte set each row was last re-detected with (same set = same result)
        let mut done: Vec<Option<u128>> = vec![None; rows];
        for round in 0..ROUNDS {
            let mut sec = Sector::new(first, rows);
            for b in blocks.iter().filter(|b| b.kind == kind) {
                sec.insert(b);
            }
            if sec.status.iter().all(|s| *s == RowStatus::Clean) {
                return;
            }
            if round == 0 {
                // cheap exit: rows the inner code cannot repair are few enough for the
                // column code (erasures with a spare parity symbol): nothing to do here
                let inner = ecc::RsCode::dv_inner();
                let mut nbad = 0;
                for i in 0..rows {
                    if sec.status[i] == RowStatus::Failed {
                        let mut cw = sec.data[i];
                        if !crate::track::inner_decode(inner, &mut cw, &sec.rel[i], &opts).good() {
                            nbad += 1;
                        }
                    } else if sec.status[i] == RowStatus::Missing {
                        nbad += 1;
                    }
                }
                if nbad < outer.parity() {
                    return;
                }
            }
            sec.decode(outer, &opts);
            let good = sec.good_rows();
            if good == rows || (round > 1 && good <= prev_good) {
                return;
            }
            prev_good = good;
            let mut any = false;
            for &(oi, pos, r) in at {
                let b = &blocks[oi - base];
                if b.kind != kind || !(first..=last).contains(&b.syb) {
                    continue;
                }
                let row = (b.syb - first) as usize;
                if sec.status[row].good() || sec.status[row] == RowStatus::Missing || done[row] == Some(sec.ver[row]) {
                    continue;
                }
                done[row] = Some(sec.ver[row]);
                let mut known = [false; 90];
                let mut val = [0u8; 90];
                for c in 0..85 {
                    if sec.ver[row] >> c & 1 == 1 {
                        known[5 + c] = true;
                        val[5 + c] = sec.data[row][c];
                    }
                }
                if let Some(i0) = id0[(b.syb >= split) as usize] {
                    val[2..5].copy_from_slice(&[i0, b.syb, ecc::id_parity(i0, b.syb)]);
                    known[2..5].fill(true);
                }
                crate::format::randomizer::apply_from_pos2(&mut val[2..90]);
                let l = self.design.target_l() as isize;
                let j0 = (-2 - (-LEAD) - l) as usize;
                let n = (750 + 2 * LEAD) as usize;
                self.cons.clear();
                self.cons.resize(n, -1);
                let set = |k: usize, v: u8, cons: &mut Vec<i8>| {
                    if let Some(c) = cons.get_mut(j0 + k + 2) {
                        *c = v as i8;
                    }
                };
                let pat = crate::format::SYNC_F;
                for k in 2..17 {
                    set(k, pat.bit(k) ^ pat.bit(k - 2), &mut self.cons);
                }
                for p in 2..90 {
                    if !known[p] {
                        continue;
                    }
                    let start = if p == 2 { 17 } else { (p / 3) * 25 + 1 + (p % 3) * 8 };
                    for i in 0..8 {
                        set(start + i, (val[p] >> (7 - i)) & 1, &mut self.cons);
                    }
                }
                let soft = std::mem::replace(&mut self.soft_now, true);
                let mut adapted = None;
                if self.trainer.count > 0 {
                    // decisions for the fit: only their known part is used, so hard is enough
                    self.cons_hard = true;
                    let _ = self.decode_block(x, pos, r, 90, kind, b.syb, false);
                    self.cons_hard = false;
                    // block-adaptive equalizer: LS on the samples whose bits are all known,
                    // regularized by the current statistics scaled down to ADAPT_PRIOR rows
                    // (`trained = false` makes `train_on` use every sample, not every 3rd)
                    let mut tmp = self.trainer.clone();
                    tmp.decay(ADAPT_PRIOR / self.trainer.count as f64);
                    std::mem::swap(&mut self.trainer, &mut tmp);
                    let shares = std::mem::replace(&mut self.aux_shares, false);
                    let mse = self.mse_acc;
                    let trained = std::mem::replace(&mut self.trained, false);
                    self.train_known_only = true;
                    self.train_on(x, n, -LEAD, l);
                    self.train_known_only = false;
                    self.trained = trained;
                    self.mse_acc = mse;
                    self.aux_shares = shares;
                    std::mem::swap(&mut self.trainer, &mut tmp);
                    if let Some(d) = tmp.solve() {
                        let c = transition_to_nrz(&d.target);
                        if c.len() - 1 == self.vit.memory() && d.target_l() as isize == l {
                            let saved = std::mem::replace(&mut self.design, d);
                            self.vit.set_taps(&c);
                            self.y_from_x2 = true;
                            adapted = Some(self.decode_block(x, pos, r, 90, kind, b.syb, false));
                            self.y_from_x2 = false;
                            self.vit.set_taps(&transition_to_nrz(&saved.target));
                            self.design = saved;
                        }
                    }
                }
                let nb = match adapted {
                    Some(nb) => nb,
                    None => self.decode_block(x, pos, r, 90, kind, b.syb, false),
                };
                self.soft_now = soft;
                self.cons.clear();
                let b = &mut blocks[oi - base];
                if nb.bytes[5..90] != b.bytes[5..90] {
                    any = true;
                }
                b.bytes[5..90].copy_from_slice(&nb.bytes[5..90]);
                b.rel[5..90].copy_from_slice(&nb.rel[5..90]);
                b.inner_clean = ecc::RsCode::dv_inner().is_valid(&b.bytes[5..90]);
            }
            if !any {
                return;
            }
        }
    }

    /// Overwrite `self.bits` (from index `j0`, laid out as for `deframe`) with the NRZ
    /// sequence that encodes `bytes` (de-randomized, positions 2..nbytes), keeping the
    /// detected sync polarity and 24/25 extra bits.
    fn reencode_bits(&mut self, j0: usize, bytes: &[u8; 111], nbytes: usize, kind: SectorKind) {
        // d_k = a_k ^ a_{k-2}, k relative to the sync start; bits[j0 + k + 2] holds a_k
        let ncw = nbytes / 3;
        let nbits = ncw * 25;
        let mut d = vec![0u8; nbits];
        {
            let a = &self.bits[j0..];
            for k in 0..nbits {
                d[k] = a[k + 2] ^ a[k];
            }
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
        let agree = (0..17).filter(|&i| self.bits[j0 + i + 2] == pat.bit(i)).count();
        let inv = agree < 9;
        for i in 0..17 {
            self.bits[j0 + i + 2] = pat.bit(i) ^ inv as u8;
        }
        // The extra (25th) bit of each word is the recorder's free choice (pilot control):
        // it is not determined by the data, and a wrong value inverts every later bit of its
        // parity class. The detected value is usually right (detector errors are local in
        // d), but not in weak blocks; so pick, per word, the value whose bit sequence best
        // explains the equalized samples (residual over the word).
        let f = &self.design.target;
        let tl = f.len();
        let ny = self.y.len();
        let mut k = 17;
        while k < nbits {
            let end = if k % 25 == 0 { k + 25 } else { (k / 25 + 1) * 25 }.min(nbits);
            // (HD2 only trains on blocks with <= 5 corrected symbols, where the detected
            // value is reliable; re-choosing there measurably hurt on the HDV test capture)
            if k % 25 == 0 && k >= 25 && kind != SectorKind::Main {
                let mut best = (f32::INFINITY, d[k]);
                for e in [d[k], d[k] ^ 1] {
                    let b = &mut self.bits;
                    for jj in k..end {
                        let dv = if jj == k { e } else { d[jj] };
                        b[j0 + jj + 2] = b[j0 + jj] ^ dv;
                    }
                    // y[i] = sum_q f[q] (bits[i-q] - bits[i-q-1]) (same indexing as block_mse)
                    let (i0, i1) = (j0 + k + 2, (j0 + end + 2).min(ny));
                    let mut se = 0.0f32;
                    for i in i0.max(tl + 1)..i1 {
                        let mut z = 0.0f32;
                        for (q, &fq) in f.iter().enumerate() {
                            z += fq * (b[i - q] as f32 - b[i - q - 1] as f32);
                        }
                        let ev = self.y[i] - z;
                        se += ev * ev;
                    }
                    if se < best.0 {
                        best = (se, e);
                    }
                }
                d[k] = best.1;
            }
            for jj in k..end {
                self.bits[j0 + jj + 2] = self.bits[j0 + jj] ^ d[jj];
            }
            k = end;
        }
    }

    /// Add the just-decoded block (decisions assumed correct) to the LS trainer.
    fn train_on(&mut self, x: &[f32], n: usize, kmin: isize, l: isize) {
        if self.no_train_stats {
            return;
        }
        let _p = crate::prof::scope(crate::prof::Stage::Train);
        let h = self.design.half();
        let (start, step, g, m) = self.x2_geom;
        let need = 2 * n + 2 * h;
        if m != need {
            // fused path: interpolate the T/2 samples of this block now (after AGC)
            self.x2.resize(need, 0.0);
            self.ip.resample(x, start, step, &mut self.x2);
            for v in self.x2.iter_mut() {
                *v *= g;
            }
            self.x2_geom.3 = need;
        }
        let tl = self.cfg.target_len as isize;
        let tlh = (tl - 1) / 2;
        // a_k = bits[k - kmin - l]; valid k in [kmin+l, kmin+l+n). Transition
        // t_k = (a_k - a_{k-1}) / 2 = bits[j] - bits[j-1] (exact), j = k - kmin - l,
        // stored as tr[j] (tr[0] unused).
        self.tr.clear();
        self.tr.push(0.0);
        self.tr.extend(self.bits[..n].windows(2).map(|w| w[1] as f32 - w[0] as f32));
        let t = |k: isize| -> f32 { self.tr[(k - kmin - l) as usize] };
        let mut tv = [0f32; 15];
        let ntaps = 2 * h + 1;
        let batched = self.trainer.batched();
        let lo = kmin + l + tlh + 2;
        let hi = kmin + l + n as isize - tlh - 1;
        let stride = if self.trained { 3 } else { 1 };
        let nrows = if hi > lo { ((hi - lo) as usize).div_ceil(stride) } else { 0 };
        if batched {
            self.train_rows.resize(nrows, [0.0; ROW]);
            self.train_d.resize(nrows, 0.0);
        }
        let lc = self.design.target_l() as isize;
        let f = &self.design.target;
        let mut se = 0.0f64;
        // rows kept (known-only mode drops the others instead of zeroing them)
        let mut w = 0usize;
        let known_only = self.train_known_only && !self.cons.is_empty();
        for r in 0..nrows {
            let k = lo + (r * stride) as isize;
            if known_only {
                // only samples whose transition window lies on a-priori known data bits
                // (no MSE bookkeeping in this mode: it is a private per-block fit)
                let j_hi = (k + tlh - kmin - l) as usize;
                let j_lo = j_hi.saturating_sub(tl as usize + 1);
                if self.cons.get(j_lo..=j_hi).is_none_or(|c| c.iter().any(|&v| v < 0)) {
                    continue;
                }
            }
            for i in 0..tl {
                tv[i as usize] = t(k + tlh - i);
            }
            let c = 2 * (k - kmin) as usize + h; // center index in x2 for bit k
            let xs = &self.x2[c - h..c - h + ntaps];
            // track current MSE vs current design (same terms and order as before)
            let yk = self.y[(k - kmin) as usize];
            let mut z = 0.0f32;
            for (i, fi) in f.iter().enumerate() {
                let kk = k + lc - i as isize;
                if kk - 1 >= kmin + l && kk < kmin + l + n as isize {
                    z += fi * t(kk);
                }
            }
            se += ((yk - z) as f64).powi(2);
            if batched {
                self.train_d[w] = self.trainer.fill_row(xs, &tv[..tl as usize], &mut self.train_rows[w]);
            } else {
                self.trainer.add(xs, &tv[..tl as usize]);
            }
            w += 1;
        }
        let cnt = nrows;
        if batched {
            self.train_rows.truncate(w);
            self.train_d.truncate(w);
            let _p = crate::prof::scope(crate::prof::Stage::TrainAcc);
            self.trainer.add_rows(&self.train_rows, &self.train_d);
            if self.aux.active && self.aux_shares {
                // audio rows also keep training the main equalizer (as before the split)
                self.aux.trainer.add_rows(&self.train_rows, &self.train_d);
            }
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
