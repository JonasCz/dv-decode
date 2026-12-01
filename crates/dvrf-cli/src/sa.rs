//! Streaming output of the scan-agnostic mode (`--scan-agnostic`).
//!
//! ```text
//! scan blocks ─► Placer ─► per-track row stores ─► frames, in play order ─┬─► direct output
//!   (trick.rs)   (lagged)   (all copies of a row)   (once the read          │   (slot writer)
//!                                                    position left them)   └─► run file ─► assembly
//!                                                                                 (tape order)
//! ```
//!
//! * Frames are emitted as soon as the read position (median coarse ABST of the last scans)
//!   is more than a horizon away from them, in play order: ascending in forward play,
//!   descending in reverse play. Every change of direction starts a new *run*.
//! * **Direct output** (default): frames go straight into the output file, one fixed-size
//!   slot per frame. This needs the capture to start with forward play (the first frame's
//!   slot is the start of the file). A frame read again later (rewind and replay, a reverse
//!   pass over the same section) is merged into its slot block by block: rows that were bad
//!   and are good in the new read replace the old ones. Frames before the first one written
//!   (and inside large gaps) cannot be placed and are dropped (counted).
//! * **Run file** (`--run-file PATH`, or automatically next to the output when the capture
//!   starts in reverse): every emitted frame's row stores (all copies of every row, with
//!   read counts and the reliabilities of the not-clean copies) are appended to the run
//!   file. At the end the assembly reads them back per frame in tape order, merges every
//!   read of every track at block level (majority of the error-free copies, soft
//!   combination of the others), decodes each track once with all of that and writes the
//!   output in tape order. This is the place for second-stage error correction that uses
//!   the extra reads (see `trick::combine`).
//!
//! Realtime / preview (not implemented): the frame emission in [`Collector::push`] is the
//! hook. A preview consumer would receive frames there in play order (reverse play shows
//! frames in reverse order as the tape moves) through a bounded channel with `try_send`:
//! when the consumer cannot keep up, frames are dropped (or only every n-th frame decoded,
//! i.e. a lower frame rate) instead of blocking the decoder. Decoding for preview can be
//! cheaper than for output (video only, DC/low-resolution), and must not consume the row
//! stores, which still go to the output.

use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::PathBuf;

use dvrf_core::dif::{self, AudioCarry, FrameOptions};
use dvrf_core::format::System;
use dvrf_core::phy::reader::RawSyncBlock;
use dvrf_core::track::{DecodeOptions, DecodedTrack, RowStatus};

use crate::trick::{self, Placed, Placer, StoreStats, TrackStore};

/// Frames the read position must be away from a frame (in tracks, beyond its own tracks)
/// before the frame is emitted.
fn horizon(tpf: u32) -> f64 {
    (2 * tpf + 4) as f64
}

/// Scan positions the read position is the median of.
const POS_WINDOW: usize = 16;
/// Largest run of missing frames filled with empty frames (keeps A/V timing).
const MAX_GAP_FILL: i64 = 50;

/// A frame the read position has left, in play order.
pub struct FrameChunk {
    pub frame: i64,
    /// absolute track of slot 0
    pub abs0: u32,
    /// +1: left while the read position moved up the tape (forward), -1: down (reverse)
    pub dir: i8,
    /// stretch of monotonic play this frame belongs to (a new run starts at every change of
    /// direction)
    pub run: u32,
    pub tracks: Vec<TrackStore>,
}

#[derive(Default, Debug)]
pub struct CollectStats {
    pub frames: usize,
    /// frames with blocks that the read position never came near (misplaced blocks): dropped
    pub stray_frames: usize,
    pub stray_blocks: usize,
    /// (direction, first frame, last frame, frames) per run
    pub runs: Vec<(i8, i64, i64, usize)>,
}

/// Groups placed blocks per absolute track and emits frames once the read has left them.
pub struct Collector {
    tpf: u32,
    /// row stores of tracks not emitted yet, and whether the read position came near them
    pending: BTreeMap<u32, (TrackStore, bool)>,
    pos: VecDeque<f64>,
    cur: Option<f64>,
    last_dir: i8,
    pub st: CollectStats,
}

impl Collector {
    pub fn new(tpf: u32) -> Self {
        Collector { tpf, pending: BTreeMap::new(), pos: VecDeque::new(), cur: None, last_dir: 1, st: CollectStats::default() }
    }

    fn frame_of(&self, a: u32, off: u32) -> i64 {
        (a as i64 - off as i64).div_euclid(self.tpf as i64)
    }

    fn near(&self, a: u32, p: f64) -> bool {
        (a as f64 - p).abs() <= horizon(self.tpf) + self.tpf as f64
    }

    /// Add one placed scan (`off` = the placer's current ABST offset); frames the read
    /// position has left go to `out` in play order.
    pub fn push(&mut self, s: Placed, off: u32, out: &mut Vec<FrameChunk>) {
        if let Some(p) = s.pos {
            if self.pos.len() == POS_WINDOW {
                self.pos.pop_front();
            }
            self.pos.push_back(p);
            let mut v: Vec<f64> = self.pos.iter().copied().collect();
            let m = v.len() / 2;
            self.cur = Some(*v.select_nth_unstable_by(m, f64::total_cmp).1);
        }
        let cur = self.cur;
        for (a, b) in s.blocks {
            let near = cur.is_some_and(|p| self.near(a, p));
            let e = self.pending.entry(a).or_default();
            e.0.insert(b, 1, s.index as u32);
            e.1 |= near;
        }
        let Some(p) = cur else { return };
        let h = horizon(self.tpf);
        let tpf = self.tpf;
        for (a, e) in self.pending.iter_mut() {
            if !e.1 && (*a as f64 - p).abs() <= h + tpf as f64 {
                e.1 = true;
            }
        }
        // frames entirely more than the horizon below / above the read position
        let mut below = Vec::new();
        let mut above = Vec::new();
        let mut last = None;
        for &a in self.pending.keys() {
            let f = self.frame_of(a, off);
            if last == Some(f) {
                continue;
            }
            last = Some(f);
            let lo = off as f64 + (f * tpf as i64) as f64;
            let hi = lo + (tpf - 1) as f64;
            if hi + h < p {
                below.push(f);
            } else if lo - h > p {
                above.push(f);
            }
        }
        for f in below {
            self.emit(f, off, 1, out);
        }
        for f in above.into_iter().rev() {
            self.emit(f, off, -1, out);
        }
    }

    /// Emit everything left (end of input), in the current direction of play.
    pub fn finish(&mut self, off: u32, out: &mut Vec<FrameChunk>) {
        let mut fs: Vec<i64> = self.pending.keys().map(|&a| self.frame_of(a, off)).collect();
        fs.dedup();
        if self.last_dir < 0 {
            fs.reverse();
        }
        let d = self.last_dir;
        for f in fs {
            self.emit(f, off, d, out);
        }
    }

    fn emit(&mut self, f: i64, off: u32, dir: i8, out: &mut Vec<FrameChunk>) {
        let abs0 = (off as i64 + f * self.tpf as i64).max(0) as u32;
        let mut tracks = Vec::with_capacity(self.tpf as usize);
        let mut visited = false;
        let mut blocks = 0usize;
        for i in 0..self.tpf {
            // (tracks below ABST 0 of a frame starting before the tape start do not exist)
            let a = off as i64 + f * self.tpf as i64 + i as i64;
            let e = if a >= 0 { self.pending.remove(&(a as u32)) } else { None };
            let (s, v) = e.unwrap_or_default();
            visited |= v;
            blocks += s.blocks as usize;
            tracks.push(s);
        }
        if !visited {
            self.st.stray_frames += 1;
            self.st.stray_blocks += blocks;
            return;
        }
        if dir != self.last_dir || self.st.runs.is_empty() {
            self.st.runs.push((dir, f, f, 0));
        }
        self.last_dir = dir;
        let r = self.st.runs.last_mut().unwrap();
        r.2 = f;
        r.3 += 1;
        self.st.frames += 1;
        // PREVIEW HOOK (see the module documentation): frames leave here in play order.
        out.push(FrameChunk { frame: f, abs0, dir, run: self.st.runs.len() as u32 - 1, tracks });
    }
}

/// Decode the tracks of one frame from their row stores.
pub fn decode_frame(abs0: u32, tracks: &[TrackStore], opts: &DecodeOptions, ss: &mut StoreStats) -> Vec<Option<DecodedTrack>> {
    tracks
        .iter()
        .enumerate()
        .map(|(i, s)| {
            if s.is_empty() {
                return None;
            }
            let mut t = DecodedTrack::from_blocks(&s.to_blocks(ss));
            t.decode(opts);
            t.abs_track = Some(abs0 + i as u32);
            Some(t)
        })
        .collect()
}

impl StoreStats {
    fn add(&mut self, o: &StoreStats) {
        self.row_votes[0] += o.row_votes[0];
        self.row_votes[1] += o.row_votes[1];
        self.combined += o.combined;
    }
}

type FrameJob = (u64, u32, Vec<TrackStore>);
type FrameDone = (u64, Vec<Option<DecodedTrack>>, StoreStats);

/// Decodes frames ([`decode_frame`]) on worker threads. Results are handed on in submission
/// order, and decoding a frame depends on nothing but its row stores: the output is the
/// same as decoding the frames one after the other.
struct FramePool {
    tx: Option<std::sync::mpsc::Sender<FrameJob>>,
    rx: std::sync::mpsc::Receiver<FrameDone>,
    handles: Vec<std::thread::JoinHandle<()>>,
    sent: u64,
    next: u64,
    /// frame numbers of the submitted, not yet handed on frames
    frames: VecDeque<i64>,
    done: BTreeMap<u64, Vec<Option<DecodedTrack>>>,
    max_inflight: usize,
}

impl FramePool {
    fn new(threads: usize, opts: &DecodeOptions) -> Self {
        let n = threads.max(1);
        let (tx, jrx) = std::sync::mpsc::channel::<FrameJob>();
        let (rtx, rx) = std::sync::mpsc::channel::<FrameDone>();
        let jrx = std::sync::Arc::new(std::sync::Mutex::new(jrx));
        let handles = (0..n)
            .map(|_| {
                let (jrx, rtx, opts) = (jrx.clone(), rtx.clone(), opts.clone());
                std::thread::spawn(move || loop {
                    let job = { jrx.lock().unwrap().recv() };
                    let Ok((k, abs0, tracks)) = job else { break };
                    let mut ss = StoreStats::default();
                    let t = decode_frame(abs0, &tracks, &opts, &mut ss);
                    drop(tracks);
                    if rtx.send((k, t, ss)).is_err() {
                        break;
                    }
                })
            })
            .collect();
        FramePool { tx: Some(tx), rx, handles, sent: 0, next: 0, frames: VecDeque::new(), done: BTreeMap::new(), max_inflight: 2 * n }
    }

    /// Queue frame `f` (tracks from ABST `abs0`); hands finished frames on to `sink` in order.
    fn submit(&mut self, f: i64, abs0: u32, tracks: Vec<TrackStore>, ss: &mut StoreStats, sink: impl FnMut(i64, Vec<Option<DecodedTrack>>)) {
        self.tx.as_ref().unwrap().send((self.sent, abs0, tracks)).expect("frame decoder died");
        self.frames.push_back(f);
        self.sent += 1;
        self.drain(false, ss, sink);
    }

    /// Hand on the finished frames (`all`: wait for all submitted ones).
    fn drain(&mut self, all: bool, ss: &mut StoreStats, mut sink: impl FnMut(i64, Vec<Option<DecodedTrack>>)) {
        loop {
            while let Some(t) = self.done.remove(&self.next) {
                sink(self.frames.pop_front().unwrap(), t);
                self.next += 1;
            }
            let inflight = (self.sent - self.next) as usize;
            let wait = if all { inflight > 0 } else { inflight >= self.max_inflight };
            let r = if wait { Some(self.rx.recv().expect("frame decoder died")) } else { self.rx.try_recv().ok() };
            let Some((k, t, s)) = r else { break };
            ss.add(&s);
            self.done.insert(k, t);
        }
    }
}

impl Drop for FramePool {
    fn drop(&mut self) {
        self.tx = None;
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

// ---------------------------------------------------------------------------------------
// Output file of fixed-size frame slots
// ---------------------------------------------------------------------------------------

/// Random-access output file (created lazily on the first write).
pub trait FrameFile {
    fn write_at(&mut self, off: u64, b: &[u8]) -> io::Result<()>;
    fn read_at(&mut self, off: u64, b: &mut [u8]) -> io::Result<()>;
    fn set_len(&mut self, n: u64) -> io::Result<()>;
    fn path(&self) -> Option<PathBuf>;
}

/// Good rows of one written track (what a later read may still improve).
#[derive(Clone, Copy, Default)]
struct TrackMask {
    present: bool,
    audio: u16,
    sub: u16,
    video: [u64; 3],
}

fn mask_of(t: &Option<DecodedTrack>) -> TrackMask {
    let mut m = TrackMask::default();
    if let Some(t) = t {
        m.present = true;
        for (i, s) in t.audio.status.iter().enumerate() {
            m.audio |= (s.good() as u16) << i;
        }
        for (i, s) in t.video.status.iter().enumerate() {
            m.video[i / 64] |= (s.good() as u64) << (i % 64);
        }
        for (j, s) in t.subcode.iter().enumerate() {
            m.sub |= (s.is_some() as u16) << j;
        }
    }
    m
}

struct Slot {
    idx: u64,
    mask: Vec<TrackMask>,
    rep: dif::FrameReport,
}

#[derive(Default, Debug)]
pub struct SlotStats {
    pub appended: usize,
    pub gap_filled: usize,
    /// frames read again and merged into their slot / rows (incl. subcode) that gained
    pub merged: usize,
    pub merge_gain: usize,
    /// frames that could not be placed in the file (before its first frame or in a large gap)
    pub dropped: usize,
    /// partial frames at the start / end not written
    pub partial: usize,
}

/// Writes frames into fixed-size slots: new frames after the last one are appended (small
/// gaps filled with empty frames), frames that already have a slot are merged into it.
pub struct SlotWriter {
    system: System,
    tpf: usize,
    file: Option<Box<dyn FrameFile>>,
    slots: BTreeMap<i64, Slot>,
    nslots: u64,
    max_frame: Option<i64>,
    carry: AudioCarry,
    /// frames held back until the first AAUX SOURCE pack is known: demuxers decide on "has
    /// audio" from the first frames, so a damaged stream start would otherwise hide the
    /// whole track (see `SdOut::write_frame`)
    held: BTreeMap<u64, Vec<u8>>,
    buf: Vec<u8>,
    /// frame size in bytes
    fb: u64,
    pub st: SlotStats,
}

impl SlotWriter {
    pub fn new(system: System, file: Option<Box<dyn FrameFile>>) -> Self {
        let tpf = dif::seqs_per_frame(system);
        SlotWriter { system, tpf, file, slots: BTreeMap::new(), nslots: 0, max_frame: None, carry: AudioCarry::default(), held: BTreeMap::new(), buf: vec![0; dif::frame_bytes(system)], fb: dif::frame_bytes(system) as u64, st: SlotStats::default() }
    }

    fn write_slot(&mut self, idx: u64, data: &[u8]) {
        if let Some(h) = self.held.get_mut(&idx) {
            h.copy_from_slice(data);
            return;
        }
        if !self.carry.has_source() && self.held.len() < 250 {
            self.held.insert(idx, data.to_vec());
            return;
        }
        self.flush_held();
        let fb = self.fb;
        if let Some(f) = self.file.as_mut() {
            f.write_at(idx * fb, data).expect("write output");
        }
    }

    fn read_slot(&mut self, idx: u64) -> Vec<u8> {
        if let Some(h) = self.held.get(&idx) {
            return h.clone();
        }
        let mut v = vec![0u8; self.fb as usize];
        let fb = self.fb;
        if let Some(f) = self.file.as_mut() {
            f.read_at(idx * fb, &mut v).expect("read back output");
        }
        v
    }

    fn flush_held(&mut self) {
        let fb = self.fb;
        for (idx, mut d) in std::mem::take(&mut self.held) {
            self.carry.patch_frame(self.system, &mut d);
            if let Some(f) = self.file.as_mut() {
                f.write_at(idx * fb, &d).expect("write output");
            }
        }
    }

    fn append(&mut self, f: i64, tracks: &[Option<DecodedTrack>]) {
        let refs: Vec<Option<&DecodedTrack>> = tracks.iter().map(|t| t.as_ref()).collect();
        let mut buf = std::mem::take(&mut self.buf);
        let rep = dif::build_frame_carry(&refs, self.system, &FrameOptions::default(), &mut self.carry, &mut buf);
        if std::env::var("DVRF_FRAMEREP").is_ok() && rep.total_bad() > 0 {
            println!("frame {}: {:?}", self.nslots, rep);
        }
        let idx = self.nslots;
        self.nslots += 1;
        self.write_slot(idx, &buf);
        self.buf = buf;
        self.slots.insert(f, Slot { idx, mask: tracks.iter().map(mask_of).collect(), rep });
        self.max_frame = Some(f);
    }

    /// One frame (decoded tracks, slot i = track i of the frame).
    pub fn put(&mut self, f: i64, tracks: Vec<Option<DecodedTrack>>) {
        if self.slots.contains_key(&f) {
            self.merge(f, tracks);
            return;
        }
        let present = tracks.iter().filter(|t| t.is_some()).count();
        match self.max_frame {
            None if present < self.tpf / 2 => {
                self.st.partial += 1; // partial frame at stream start
                return;
            }
            None => {}
            Some(m) if f > m => {
                if f - m - 1 <= MAX_GAP_FILL {
                    let empty: Vec<Option<DecodedTrack>> = (0..self.tpf).map(|_| None).collect();
                    for g in m + 1..f {
                        self.append(g, &empty);
                        self.st.gap_filled += 1;
                    }
                }
            }
            Some(_) => {
                self.st.dropped += 1;
                return;
            }
        }
        self.append(f, &tracks);
        self.st.appended += 1;
    }

    fn merge(&mut self, f: i64, new: Vec<Option<DecodedTrack>>) {
        let (idx, mask) = {
            let s = &self.slots[&f];
            (s.idx, s.mask.clone())
        };
        let old = self.read_slot(idx);
        let mut tr: Vec<Option<DecodedTrack>> = dif::frame_to_tracks(&old, self.system).into_iter().map(Some).collect();
        for (t, m) in tr.iter_mut().zip(mask.iter()) {
            if !m.present {
                *t = None;
                continue;
            }
            let t = t.as_mut().unwrap();
            for (i, s) in t.audio.status.iter_mut().enumerate() {
                *s = if m.audio >> i & 1 != 0 { RowStatus::Clean } else { RowStatus::Failed };
            }
            for (i, s) in t.video.status.iter_mut().enumerate() {
                *s = if m.video[i / 64] >> (i % 64) & 1 != 0 { RowStatus::Clean } else { RowStatus::Failed };
            }
            for (j, s) in t.subcode.iter_mut().enumerate() {
                if m.sub >> j & 1 == 0 {
                    *s = None;
                }
            }
        }
        let mut gain = 0;
        for (o, n) in tr.iter_mut().zip(new) {
            let Some(n) = n else { continue };
            match o {
                None => {
                    gain += n.audio.good_rows() + n.video.good_rows() + n.subcode.iter().flatten().count();
                    *o = Some(n);
                }
                Some(o) => {
                    gain += merge_sector(&mut o.audio, &n.audio) + merge_sector(&mut o.video, &n.video);
                    for j in 0..12 {
                        if o.subcode[j].is_none() && n.subcode[j].is_some() {
                            o.subcode[j] = n.subcode[j];
                            gain += 1;
                        }
                    }
                    if o.seq.is_none() {
                        o.seq = n.seq;
                    }
                }
            }
        }
        self.st.merged += 1;
        if gain == 0 {
            return;
        }
        self.st.merge_gain += gain;
        let refs: Vec<Option<&DecodedTrack>> = tr.iter().map(|t| t.as_ref()).collect();
        // (a copy of the carry: a frame rebuilt out of tape order must not change it)
        let mut carry = self.carry.clone();
        let mut buf = std::mem::take(&mut self.buf);
        let rep = dif::build_frame_carry(&refs, self.system, &FrameOptions::default(), &mut carry, &mut buf);
        self.write_slot(idx, &buf);
        self.buf = buf;
        let s = self.slots.get_mut(&f).unwrap();
        s.mask = tr.iter().map(mask_of).collect();
        s.rep = rep;
    }

    /// Flush; a partial frame at the end is cut off (like the one at the start). Returns the
    /// output path and (frames, frames with errors, bad video blocks, missing tracks).
    pub fn finish(&mut self) -> (Option<PathBuf>, [usize; 4]) {
        if let Some((&f, s)) = self.slots.iter().next_back() {
            if s.idx + 1 == self.nslots && s.mask.iter().filter(|m| m.present).count() < self.tpf / 2 {
                let idx = s.idx;
                self.slots.remove(&f);
                self.held.remove(&idx);
                self.nslots -= 1;
                self.st.partial += 1;
                let fb = self.fb;
                if let Some(file) = self.file.as_mut() {
                    // (only if the slot already reached the file)
                    let _ = file.set_len(idx * fb);
                }
            }
        }
        self.flush_held();
        let mut r = [0usize; 4];
        for s in self.slots.values() {
            r[0] += 1;
            r[1] += (s.rep.total_bad() > 0) as usize;
            r[2] += s.rep.bad_video;
            r[3] += s.rep.missing_tracks;
        }
        let fb = self.fb;
        if let Some(file) = self.file.as_mut() {
            let _ = file.set_len(self.nslots * fb);
        }
        (self.file.as_ref().and_then(|f| f.path()), r)
    }
}

/// Rows bad in `o` and good in `n` taken from `n`.
fn merge_sector(o: &mut dvrf_core::track::Sector, n: &dvrf_core::track::Sector) -> usize {
    let mut g = 0;
    for i in 0..o.rows.min(n.rows) {
        if !o.status[i].good() && n.status[i].good() {
            o.data[i] = n.data[i];
            o.status[i] = n.status[i];
            g += 1;
        }
    }
    g
}

// ---------------------------------------------------------------------------------------
// Run file
// ---------------------------------------------------------------------------------------
//
// header  "DVRS" u32 version=1, u32 tpf
// chunk   "TRAK" u32 abs, u32 run, u32 len, then `len` bytes of entries:
//         u32 read count + block record (trick::write_block)
// footer  "INDX" u32 offset, u64 n, n × (u32 abs, u64 chunk offset), u64 footer offset, "DVRE"
//
// Chunks are written in play order (one per track of every emitted frame); the footer lets
// the assembly read all chunks of a track without scanning. Without a footer (interrupted
// capture) the chunk headers are walked instead.
// (Reserved for a joint re-detection stage: the equalized samples of not-clean reads.)

const RUN_MAGIC: &[u8; 4] = b"DVRS";

pub struct RunWriter {
    w: BufWriter<File>,
    pos: u64,
    index: Vec<(u32, u64)>,
    tmp: Vec<u8>,
    pub path: PathBuf,
}

impl RunWriter {
    pub fn create(path: PathBuf, tpf: u32) -> io::Result<Self> {
        let mut w = BufWriter::with_capacity(1 << 20, File::create(&path)?);
        w.write_all(RUN_MAGIC)?;
        w.write_all(&1u32.to_le_bytes())?;
        w.write_all(&tpf.to_le_bytes())?;
        Ok(RunWriter { w, pos: 12, index: Vec::new(), tmp: Vec::new(), path })
    }

    pub fn put(&mut self, c: &FrameChunk) -> io::Result<()> {
        for (i, s) in c.tracks.iter().enumerate() {
            if s.is_empty() {
                continue;
            }
            self.tmp.clear();
            for (b, n) in s.entries() {
                self.tmp.extend_from_slice(&n.to_le_bytes());
                trick::write_block(&mut self.tmp, b);
            }
            let a = c.abs0 + i as u32;
            self.index.push((a, self.pos));
            self.w.write_all(b"TRAK")?;
            self.w.write_all(&a.to_le_bytes())?;
            self.w.write_all(&c.run.to_le_bytes())?;
            self.w.write_all(&(self.tmp.len() as u32).to_le_bytes())?;
            self.w.write_all(&self.tmp)?;
            self.pos += 16 + self.tmp.len() as u64;
        }
        Ok(())
    }

    /// Write the index; returns the file size.
    pub fn finish(mut self, off: u32) -> io::Result<u64> {
        let at = self.pos;
        self.w.write_all(b"INDX")?;
        self.w.write_all(&off.to_le_bytes())?;
        self.w.write_all(&(self.index.len() as u64).to_le_bytes())?;
        for (a, o) in &self.index {
            self.w.write_all(&a.to_le_bytes())?;
            self.w.write_all(&o.to_le_bytes())?;
        }
        self.w.write_all(&at.to_le_bytes())?;
        self.w.write_all(b"DVRE")?;
        self.w.flush()?;
        Ok(at + 16 + 12 * self.index.len() as u64 + 12)
    }
}

/// Chunk index of a run file: (abs, chunk offset) and the ABST offset.
fn run_index(r: &mut BufReader<File>) -> io::Result<(u32, Vec<(u32, u64)>, u32)> {
    let mut h = [0u8; 12];
    r.seek(SeekFrom::Start(0))?;
    r.read_exact(&mut h)?;
    if &h[0..4] != RUN_MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not a run file"));
    }
    let tpf = u32::from_le_bytes(h[8..12].try_into().unwrap());
    let len = r.seek(SeekFrom::End(0))?;
    let mut t = [0u8; 12];
    if len >= 24 {
        r.seek(SeekFrom::Start(len - 12))?;
        r.read_exact(&mut t)?;
    }
    if &t[8..12] == b"DVRE" {
        let at = u64::from_le_bytes(t[0..8].try_into().unwrap());
        r.seek(SeekFrom::Start(at))?;
        let mut f = [0u8; 16];
        r.read_exact(&mut f)?;
        let off = u32::from_le_bytes(f[4..8].try_into().unwrap());
        let n = u64::from_le_bytes(f[8..16].try_into().unwrap()) as usize;
        let mut v = vec![0u8; 12 * n];
        r.read_exact(&mut v)?;
        let idx = v.chunks_exact(12).map(|e| (u32::from_le_bytes(e[0..4].try_into().unwrap()), u64::from_le_bytes(e[4..12].try_into().unwrap()))).collect();
        return Ok((tpf, idx, off));
    }
    // no footer: walk the chunks (offset unknown: 0)
    let mut idx = Vec::new();
    let mut o = 12u64;
    let mut ch = [0u8; 16];
    while o + 16 <= len {
        r.seek(SeekFrom::Start(o))?;
        r.read_exact(&mut ch)?;
        if &ch[0..4] != b"TRAK" {
            break;
        }
        let l = u32::from_le_bytes(ch[12..16].try_into().unwrap()) as u64;
        if o + 16 + l > len {
            break;
        }
        idx.push((u32::from_le_bytes(ch[4..8].try_into().unwrap()), o));
        o += 16 + l;
    }
    Ok((tpf, idx, 0))
}

fn read_chunk(r: &mut BufReader<File>, at: u64, into: &mut TrackStore) -> io::Result<()> {
    r.seek(SeekFrom::Start(at))?;
    let mut ch = [0u8; 16];
    r.read_exact(&mut ch)?;
    let mut v = vec![0u8; u32::from_le_bytes(ch[12..16].try_into().unwrap()) as usize];
    r.read_exact(&mut v)?;
    let mut o = 0;
    while o + 4 + trick::BLOCK_REC <= v.len() {
        let n = u32::from_le_bytes(v[o..o + 4].try_into().unwrap());
        let b: RawSyncBlock = trick::read_block(&v[o + 4..]);
        o += 4 + trick::block_len(&v[o + 4..]);
        // (n = read count of an error-free copy, read id of another)
        if b.inner_clean {
            into.insert(b, n, 0)
        } else {
            into.insert(b, 1, n)
        }
    }
    Ok(())
}

/// Second stage: every frame of the run file in tape order, all reads of each track merged
/// at block level and decoded once.
/// The frames are decoded on `threads` threads (same result as decoding them in order).
pub fn assemble(path: &std::path::Path, opts: &DecodeOptions, threads: usize, ss: &mut StoreStats, mut emit: impl FnMut(i64, Vec<Option<DecodedTrack>>)) -> io::Result<usize> {
    let mut pool = FramePool::new(threads, opts);
    let mut r = BufReader::with_capacity(1 << 16, File::open(path)?);
    let (tpf, mut idx, off) = run_index(&mut r)?;
    idx.sort_unstable();
    let mut k = 0;
    let mut frames = 0;
    while k < idx.len() {
        let f = (idx[k].0 as i64 - off as i64).div_euclid(tpf as i64);
        let abs0 = off as i64 + f * tpf as i64;
        let mut tracks: Vec<TrackStore> = (0..tpf).map(|_| TrackStore::default()).collect();
        while k < idx.len() && (idx[k].0 as i64) < abs0 + tpf as i64 {
            read_chunk(&mut r, idx[k].1, &mut tracks[(idx[k].0 as i64 - abs0) as usize])?;
            k += 1;
        }
        pool.submit(f, abs0.max(0) as u32, tracks, ss, &mut emit);
        frames += 1;
    }
    pool.drain(true, ss, &mut emit);
    Ok(frames)
}

// ---------------------------------------------------------------------------------------
// The whole stream
// ---------------------------------------------------------------------------------------

enum Out {
    /// direct output, chosen at the first frame (needs forward play at the start)
    Direct,
    Runs(RunWriter, bool),
}

pub struct Stream {
    tpf: u32,
    opts: DecodeOptions,
    placer: Placer,
    col: Collector,
    out: Option<Out>,
    /// run file to use: given (kept) or automatic (deleted after the assembly)
    run_file: Option<PathBuf>,
    auto_run_file: Option<PathBuf>,
    writer: SlotWriter,
    placed: Vec<Placed>,
    chunks: Vec<FrameChunk>,
    pub ss: StoreStats,
    /// frame decoder threads (direct output) / their number
    pool: Option<FramePool>,
    threads: usize,
    /// profiling (ns): placement, frame decode + slot writer, run file
    tm: [u128; 3],
}

impl Stream {
    /// `file`: the output (None: decode only); `run_file`: `--run-file`; `auto_run_file`:
    /// where to put a temporary run file if the capture does not start with forward play.
    /// `threads`: frame decoder threads.
    pub fn new(system: System, opts: DecodeOptions, fs: f64, file: Option<Box<dyn FrameFile>>, run_file: Option<PathBuf>, auto_run_file: Option<PathBuf>, threads: usize) -> Self {
        let tpf = dif::seqs_per_frame(system) as u32;
        Stream {
            tpf,
            opts,
            placer: Placer::new(tpf, fs),
            col: Collector::new(tpf),
            out: None,
            run_file,
            auto_run_file,
            writer: SlotWriter::new(system, file),
            placed: Vec::new(),
            chunks: Vec::new(),
            ss: StoreStats::default(),
            pool: None,
            threads,
            tm: [0; 3],
        }
    }

    pub fn push_scan(&mut self, index: u64, t: f64, pass_abs: Option<u32>, blocks: Vec<RawSyncBlock>) {
        let t0 = std::time::Instant::now();
        self.placer.push_scan(index, t, pass_abs, blocks, &mut self.placed);
        self.tm[0] += t0.elapsed().as_nanos();
        self.drain();
    }

    fn drain(&mut self) {
        let off = self.placer.offset();
        for p in std::mem::take(&mut self.placed) {
            self.col.push(p, off, &mut self.chunks);
        }
        for c in std::mem::take(&mut self.chunks) {
            self.put(c);
        }
    }

    fn put(&mut self, c: FrameChunk) {
        if self.out.is_none() {
            self.out = Some(match (&self.run_file, c.dir, &self.auto_run_file) {
                (Some(p), _, _) => Out::Runs(RunWriter::create(p.clone(), self.tpf).expect("create --run-file"), true),
                (None, d, Some(p)) if d < 0 => {
                    println!("scan-agnostic: capture starts in reverse play: frames go through a run file ({})", p.display());
                    Out::Runs(RunWriter::create(p.clone(), self.tpf).expect("create run file"), false)
                }
                _ => Out::Direct,
            });
        }
        match self.out.as_mut().unwrap() {
            Out::Runs(w, _) => {
                let t0 = std::time::Instant::now();
                w.put(&c).expect("write run file");
                self.tm[2] += t0.elapsed().as_nanos();
            }
            Out::Direct => {
                let t0 = std::time::Instant::now();
                // (up to 8 threads: they share the machine with the decoder)
                let pool = self.pool.get_or_insert_with(|| FramePool::new(self.threads.min(8), &self.opts));
                let wr = &mut self.writer;
                pool.submit(c.frame, c.abs0, c.tracks, &mut self.ss, |f, t| wr.put(f, t));
                self.tm[1] += t0.elapsed().as_nanos();
            }
        }
    }

    /// End of input: place and emit everything, assemble the run file if there is one, and
    /// close the output. Prints statistics.
    pub fn finish(mut self) {
        let mut placed = Vec::new();
        self.placer.finish(&mut placed);
        self.placed = placed;
        self.drain();
        let off = self.placer.offset();
        let mut ch = Vec::new();
        self.col.finish(off, &mut ch);
        for c in ch {
            self.put(c);
        }
        println!("scan-agnostic placement: {:?}", self.placer.st);
        let runs: Vec<String> = self.col.st.runs.iter().map(|r| format!("{}{}..{} ({})", if r.0 > 0 { '+' } else { '-' }, r.1, r.2, r.3)).collect();
        println!(
            "scan-agnostic frames: {} emitted in play order, runs [{}], stray {} frames / {} blocks",
            self.col.st.frames,
            runs.join(", "),
            self.col.st.stray_frames,
            self.col.st.stray_blocks
        );
        if let Some(mut pool) = self.pool.take() {
            let wr = &mut self.writer;
            pool.drain(true, &mut self.ss, |f, t| wr.put(f, t));
        }
        if dvrf_core::prof::enabled() {
            println!("scan-agnostic output: place {} ms, frame decode + write {} ms, run file {} ms", self.tm[0] / 1_000_000, self.tm[1] / 1_000_000, self.tm[2] / 1_000_000);
        }
        if let Some(Out::Runs(w, keep)) = self.out.take() {
            let path = w.path.clone();
            let size = w.finish(off).expect("finish run file");
            println!("run file {}: {:.1} MB", path.display(), size as f64 / 1e6);
            let (opts, ss, wr) = (&self.opts, &mut self.ss, &mut self.writer);
            let t0 = std::time::Instant::now();
            let n = assemble(&path, opts, self.threads, ss, |f, t| wr.put(f, t)).expect("assemble run file");
            if dvrf_core::prof::enabled() {
                println!("assembly {} ms", t0.elapsed().as_millis());
            }
            println!("assembled {n} frames from the run file in tape order");
            if !keep {
                let _ = std::fs::remove_file(&path);
            }
        }
        println!("row stores: {:?}", self.ss);
        let (path, r) = self.writer.finish();
        println!("slot writer: {:?}", self.writer.st);
        match path {
            Some(p) => println!("wrote {} frames to {} ({} with errors, {} bad video blocks, {} missing tracks)", r[0], p.display(), r[1], r[2], r[3]),
            None if r[0] > 0 => println!("decoded {} frames ({} with errors, {} bad video blocks, {} missing tracks)", r[0], r[1], r[2], r[3]),
            None => println!("scan-agnostic: no DV frames produced, nothing written"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dvrf_core::format::SectorKind;
    use dvrf_core::phy::reader::IdStatus;

    fn blk(syb: u8, fill: u8, clean: bool) -> RawSyncBlock {
        RawSyncBlock { kind: SectorKind::Video, syb, id: [0, syb, 0], id_status: IdStatus::Ok, nbytes: 90, bytes: [fill; 111], rel: [1.5; 111], inner_clean: clean, pos: 0.0, sync_score: 1.0, wave: None }
    }

    #[test]
    fn run_file_roundtrip_merges_runs() {
        let p = std::env::temp_dir().join(format!("dvrf_runs_test_{}.runs", std::process::id()));
        let mut w = RunWriter::create(p.clone(), 12).unwrap();
        for run in 0..2u32 {
            let mut tracks: Vec<TrackStore> = (0..12).map(|_| TrackStore::default()).collect();
            tracks[3].insert(blk(30, 1, true), 1, 0);
            tracks[3].insert(blk(31, 2, false), 1, run + 5);
            w.put(&FrameChunk { frame: 2, abs0: 24, dir: 1, run, tracks }).unwrap();
        }
        w.finish(0).unwrap();
        let mut r = BufReader::new(File::open(&p).unwrap());
        let (tpf, idx, off) = run_index(&mut r).unwrap();
        assert_eq!((tpf, off, idx.len()), (12, 0, 2));
        let mut s = TrackStore::default();
        for (a, o) in &idx {
            assert_eq!(*a, 27);
            read_chunk(&mut r, *o, &mut s).unwrap();
        }
        let e: Vec<(u8, u32)> = s.entries().map(|(b, n)| (b.syb, n)).collect();
        assert_eq!(e, vec![(30, 2), (31, 5), (31, 6)]);
        drop(r);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn collector_emits_in_play_order() {
        let mut c = Collector::new(12);
        let mut out = Vec::new();
        // forward over frames 0..5, then reverse back to frame 0
        let mut pos: Vec<f64> = (0..70).map(|k| k as f64).collect();
        pos.extend((0..70).rev().map(|k| k as f64));
        for (i, p) in pos.iter().enumerate() {
            c.push(Placed { index: i as u64, pos: Some(*p), blocks: vec![(*p as u32, blk(30, 1, true))] }, 0, &mut out);
        }
        c.finish(0, &mut out);
        let fwd: Vec<i64> = out.iter().filter(|f| f.dir > 0).map(|f| f.frame).collect();
        let rev: Vec<i64> = out.iter().filter(|f| f.dir < 0).map(|f| f.frame).collect();
        assert!(fwd.windows(2).all(|w| w[0] < w[1]) && !fwd.is_empty());
        assert!(rev.windows(2).all(|w| w[0] > w[1]) && !rev.is_empty());
        assert_eq!(c.st.runs.len(), 2);
    }
}
