//! Process-wide stage profiler (thread-safe accumulators of nanoseconds and call counts).
//!
//! Cheap enough to leave on: one `Instant::now()` pair per scope. Enabled with the
//! environment variable `DVRF_PROF` (checked once); otherwise scopes are no-ops.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
#[repr(usize)]
pub enum Stage {
    Hpf,
    SyncScan,
    ProbeId,
    Resample,
    Equalize,
    ViterbiHard,
    ViterbiSoft,
    BlockPost,
    Train,
    TimingEst,
    TrackEcc,
    Hd2Inner,
    Solve,
    JobCopy,
    TrainAcc,
    Bootstrap,
    MainWait,
    BootFlush,
    BootTrainPar,
    BootFinalPar,
    Segment,
    Advance,
    Dispatch,
    Emit,
    OuterUnit,
    Demux,
    ProbeMiss,
    FirBuild,
    /// whole per-block trick-play read of a scan (`ReadChannel::scan_blocks`; nested)
    TrickScan,
    /// whole normal read of a job (`read_track_isolated`; nested)
    JobRead,
    /// trick-play block decodes from a sync seed / along a flywheel walk (incl. misses)
    TrickSeed,
    TrickWalk,
    TrickWalkMiss,
    TrickSync,
    TrickProbe,
}

pub const NSTAGES: usize = 35;
pub const NAMES: [&str; NSTAGES] = [
    "hpf", "sync-scan", "probe-id", "resample", "equalize", "viterbi-hard", "viterbi-soft", "block-post", "train", "timing-est", "track-ecc", "hd2-inner", "solve", "job-copy", "train-acc", "BOOTSTRAP(main)", "WAIT(main)", "BOOT-flush", "BOOT-train", "BOOT-final", "SEGMENT(main)", "ADVANCE(main)", "DISPATCH(main)", "EMIT(main)", "hdv-outer(main)", "hdv-demux(main)", "probe-miss", "fir-build", "TRICK-SCAN", "JOB-READ", "trick-seed", "trick-walk", "trick-walk-miss", "trick-sync", "trick-probe",
];

static NS: [AtomicU64; NSTAGES] = [const { AtomicU64::new(0) }; NSTAGES];
static CALLS: [AtomicU64; NSTAGES] = [const { AtomicU64::new(0) }; NSTAGES];

#[inline]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("DVRF_PROF").is_some())
}

/// Add a measured interval to a stage (for scopes whose stage is known only at the end).
pub fn add(st: Stage, t0: Option<Instant>) {
    if let Some(t0) = t0 {
        NS[st as usize].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        CALLS[st as usize].fetch_add(1, Ordering::Relaxed);
    }
}

/// Start time if profiling is enabled.
pub fn start() -> Option<Instant> {
    enabled().then(Instant::now)
}

pub struct Scope {
    st: Stage,
    t0: Option<Instant>,
}

#[inline]
pub fn scope(st: Stage) -> Scope {
    Scope { st, t0: enabled().then(Instant::now) }
}

impl Drop for Scope {
    #[inline]
    fn drop(&mut self) {
        if let Some(t0) = self.t0 {
            NS[self.st as usize].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            CALLS[self.st as usize].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Formatted table of all stages with nonzero time.
pub fn report() -> String {
    let mut s = String::new();
    let tot: u64 = NS.iter().map(|v| v.load(Ordering::Relaxed)).sum();
    for i in 0..NSTAGES {
        let ns = NS[i].load(Ordering::Relaxed);
        if ns == 0 {
            continue;
        }
        let c = CALLS[i].load(Ordering::Relaxed);
        s += &format!("  {:<13} {:>9.1} ms {:>5.1}%  {:>9} calls {:>8.2} us/call\n", NAMES[i], ns as f64 / 1e6, 100.0 * ns as f64 / tot.max(1) as f64, c, ns as f64 / 1e3 / c.max(1) as f64);
    }
    s
}
