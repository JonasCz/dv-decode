//! `dvrf viz`: a picture of what the heads read off the tape, rendered from `--trickplay`
//! dumps (`.trk`) into video frames: PNG stills, a video encoded by ffmpeg, or raw RGB on
//! stdout for a live `ffplay` window.
//!
//! Two columns, one per head (A: even tracks, B: odd tracks):
//! * **Tracks** (a waterfall): one row per track, one cell per sync block from the track
//!   entrance (audio, left) to its exit (subcode, right), centred near the heads' position:
//!   forward play scrolls it up, reverse down. Each cell shows the best state over every pass
//!   and file given: clean (lighter green the more passes read it clean), corrected, recovered
//!   by the track decoder (inner + outer code over all copies, olive), bad data, bad ID.
//! * **Tracking profile** below: per sync block, the share of the head's passes over the last
//!   second that read it, stacked by state. Flat and high = good tape path; a drop at one end
//!   = tracking, tension or guide problems at the track entrance or exit.
//!
//! The renderer ([`TapeViz`]) only needs each scan's blocks, so it can later be fed live by
//! the decoder (and its RGB frames shown in a GUI panel).

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::io::{BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

use dvrf_core::ecc::RsCode;
use dvrf_core::format::SectorKind;
use dvrf_core::phy::reader::{IdStatus, RawSyncBlock};
use dvrf_core::track::{DecodeOptions, DecodedTrack};

use crate::trick::{Placed, Placer, ScanReader};

/// Rows kept per head.
const SWEEP_KEEP: usize = 4096;
/// Row slots of a track: payload sync blocks 0..=168, subcode 0..=11 at 169..=180.
const NSLOT: usize = 181;

// block quality (low 3 bits of a sweep bin)
const NONE: u8 = 0;
const BAD_ID: u8 = 1;
const BAD_DATA: u8 = 2;
const FIXED: u8 = 3;
const CLEAN: u8 = 4;

type Rgb = [u8; 3];
const BG: Rgb = [12, 14, 18];
const PANEL: Rgb = [22, 25, 31];
const EMPTY: Rgb = [36, 40, 48];
const TEXT: Rgb = [215, 220, 226];
const DIM: Rgb = [125, 132, 145];
const HEAD_COL: [Rgb; 2] = [[90, 170, 255], [255, 150, 80]];
/// corrected (no pass clean), clean in 1, 2, 3+ passes: darkest to lightest
const GREEN: [Rgb; 4] = [[20, 95, 48], [35, 145, 72], [70, 200, 105], [165, 235, 170]];

fn class_rgb(c: u8) -> Rgb {
    match c & 7 {
        BAD_ID => [205, 45, 45],
        BAD_DATA => [235, 125, 35],
        FIXED => GREEN[0],
        CLEAN => [45, 175, 90],
        _ => EMPTY,
    }
}

fn kind_code(k: SectorKind) -> u8 {
    match k {
        SectorKind::Audio => 0,
        SectorKind::Video => 1,
        _ => 2,
    }
}

/// Drawn part of a track (0..1 from entrance to exit) of a row slot: every sync block the
/// same width (the drawing leaves a 1 px gap between the sectors); pre-/post-sync slots
/// are not drawn.
fn slot_u(slot: usize) -> Option<(f32, f32)> {
    let i = match slot {
        2..=15 => slot - 2,
        19..=167 => slot - 5,
        169..=180 => slot - 6,
        _ => return None,
    };
    let n = 175.0;
    Some((i as f32 / n, (i + 1) as f32 / n))
}

fn parse_tc(p: &[u8]) -> Option<[u8; 4]> {
    let bcd = |v: u8, tens: u8| -> Option<u8> {
        let (t, u) = ((v >> 4) & tens, v & 15);
        (u < 10).then_some(t * 10 + u)
    };
    let f = bcd(p[1], 3)?;
    let s = bcd(p[2], 7)?;
    let m = bcd(p[3], 7)?;
    let h = bcd(p[4], 3)?;
    (f < 30 && s < 60 && m < 60 && h < 24).then_some([h, m, s, f])
}

// ---------------------------------------------------------------------------------------
// Canvas
// ---------------------------------------------------------------------------------------

/// RGB frame with a few drawing primitives and a 5x7 bitmap font.
pub struct Canvas {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u8>,
}

impl Canvas {
    pub fn new(w: usize, h: usize) -> Self {
        Canvas { w, h, px: vec![0; w * h * 3] }
    }

    fn put(&mut self, x: i32, y: i32, c: Rgb) {
        if x >= 0 && y >= 0 && (x as usize) < self.w && (y as usize) < self.h {
            let o = (y as usize * self.w + x as usize) * 3;
            self.px[o..o + 3].copy_from_slice(&c);
        }
    }

    fn rect(&mut self, x: i32, y: i32, w: i32, h: i32, c: Rgb) {
        let (x0, y0) = (x.max(0), y.max(0));
        let (x1, y1) = ((x + w).min(self.w as i32), (y + h).min(self.h as i32));
        for yy in y0..y1 {
            let o = (yy as usize * self.w + x0 as usize) * 3;
            for k in 0..(x1 - x0).max(0) as usize {
                self.px[o + 3 * k..o + 3 * k + 3].copy_from_slice(&c);
            }
        }
    }

    fn frame(&mut self, x: i32, y: i32, w: i32, h: i32, c: Rgb) {
        self.rect(x, y, w, 1, c);
        self.rect(x, y + h - 1, w, 1, c);
        self.rect(x, y, 1, h, c);
        self.rect(x + w - 1, y, 1, h, c);
    }

    fn line(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, c: Rgb) {
        let n = (x1 - x0).abs().max((y1 - y0).abs()).max(1);
        for i in 0..=n {
            self.put(x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n, c);
        }
    }

    /// Draw text (5x7 glyphs, 6 px advance at scale 1); returns the width.
    fn text(&mut self, x: i32, y: i32, s: &str, c: Rgb, scale: i32) -> i32 {
        let mut cx = x;
        for ch in s.chars() {
            let g = glyph(ch.to_ascii_uppercase());
            for (r, bits) in g.iter().enumerate() {
                for col in 0..5 {
                    if bits & (0x10 >> col) != 0 {
                        self.rect(cx + col * scale, y + r as i32 * scale, scale, scale, c);
                    }
                }
            }
            cx += 6 * scale;
        }
        cx - x
    }
}

fn text_w(s: &str, scale: i32) -> i32 {
    s.chars().count() as i32 * 6 * scale
}

fn glyph(c: char) -> [u8; 7] {
    match c {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x11, 0x0A, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '.' => [0, 0, 0, 0, 0, 0x0C, 0x0C],
        ',' => [0, 0, 0, 0, 0x0C, 0x04, 0x08],
        ':' => [0, 0x0C, 0x0C, 0, 0x0C, 0x0C, 0],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        '+' => [0, 0x04, 0x04, 0x1F, 0x04, 0x04, 0],
        '-' => [0, 0, 0, 0x1F, 0, 0, 0],
        '/' => [0, 0x01, 0x02, 0x04, 0x08, 0x10, 0],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '=' => [0, 0, 0x1F, 0, 0x1F, 0, 0],
        '<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        '>' => [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08],
        '|' => [0x04; 7],
        '_' => [0, 0, 0, 0, 0, 0, 0x1F],
        '#' => [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A],
        '^' => [0x04, 0x0A, 0x11, 0, 0, 0, 0],
        '\'' => [0x04, 0x04, 0x08, 0, 0, 0, 0],
        _ => [0; 7],
    }
}

// ---------------------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------------------

/// Best quality of every slot of one track, the number of passes that read it clean, and
/// whether the track decoder (inner + outer code over all copies read) recovered it.
struct Cells {
    best: [u8; NSLOT],
    clean: [u8; NSLOT],
    dec: [bool; NSLOT],
    /// every copy read of the track's payload blocks, for the track decoder (dropped once
    /// the heads are far away)
    dt: Option<Box<DecodedTrack>>,
    /// blocks were added since the last decode
    dirty: bool,
}

/// Recovered by the track decoder only (the outer code, or inner decoding with erasures):
/// between the darkest green and the orange of bad data.
const DECODED: Rgb = [150, 150, 40];

/// Order of a slot's states, worst first: never read, bad ID, bad data, recovered by the
/// decoder, corrected, clean in 1, 2, 3+ passes.
fn cell_rank(t: &Cells, s: usize) -> u8 {
    match (t.clean[s], t.best[s]) {
        (0, FIXED) => 4,
        (0, b) if t.dec[s] => b.max(3),
        (0, b) => b,
        (n, _) => 4 + n.min(3),
    }
}

/// Colour of a slot: green when recovered, darkest when only corrected, lighter the more
/// passes read it clean; olive when only the track decoder recovered it; else the colour of
/// its best read; `None` when never read.
fn cell_rgb(t: &Cells, s: usize) -> Option<Rgb> {
    match cell_rank(t, s) {
        0 => None,
        3 => Some(DECODED),
        4 => Some(GREEN[0]),
        r if r > 4 => Some(GREEN[(r - 4) as usize]),
        r => Some(class_rgb(r)),
    }
}

/// A block of a scan as read (before placement).
struct RawB {
    pos: f64,
    kind: u8,
    class: u8,
    payload: bool,
}

struct RawScan {
    index: u64,
    t: f64,
    blocks: Vec<RawB>,
}

/// One head pass row of the sweep waterfall.
struct Row {
    /// best state of each row slot read in the pass (any track)
    slots: Box<[u8; NSLOT]>,
    /// bad payload blocks of the pass: (track, slot), so the bars can show those the track
    /// decoder recovered later
    bad: Vec<(u32, u8)>,
}

/// Bar state of a block the track decoder recovered (after the 5 block classes).
const DEC_BIN: u8 = 5;

pub struct TapeViz {
    tpf: u32,
    /// tracks per second at normal play
    tps: f64,
    inner: &'static RsCode,
    raw: VecDeque<RawScan>,
    tracks: HashMap<u32, Box<Cells>>,
    tcs: BTreeMap<i64, [u8; 4]>,
    sweep: [VecDeque<Row>; 2],
    /// (t, coarse ABST) of recent placed scans
    speed: VecDeque<(f64, f64)>,
    /// per scan: audio read, audio good, video read, video good
    stat: VecDeque<[u32; 4]>,
    /// placed head passes so far
    nscan: u32,
    /// time of the last placed scan
    pub last_t: f64,
    /// track the last head pass read most of
    cur_track: Option<u32>,
    /// scan index parity vs ABST parity (azimuth of scans without placed blocks)
    az_vote: [u32; 2],
    off: u32,
    pub label: String,
}

impl TapeViz {
    pub fn new(tpf: u32, _fs: f64) -> Self {
        TapeViz {
            tpf,
            tps: if tpf == 12 { 300.0 } else { 300.0 / 1.001 },
            inner: RsCode::dv_inner(),
            raw: VecDeque::new(),
            tracks: HashMap::new(),
            tcs: BTreeMap::new(),
            sweep: [VecDeque::new(), VecDeque::new()],
            speed: VecDeque::new(),
            stat: VecDeque::new(),
            nscan: 0,
            last_t: 0.0,
            cur_track: None,
            az_vote: [0; 2],
            off: 0,
            label: String::new(),
        }
    }

    fn classify(&self, b: &RawSyncBlock) -> u8 {
        if b.inner_clean {
            return CLEAN;
        }
        if b.nbytes == 90 && matches!(b.kind, SectorKind::Audio | SectorKind::Video) {
            let mut cw = [0u8; 85];
            cw.copy_from_slice(&b.bytes[5..90]);
            // as the placer: up to 2 corrected bytes count as a good block
            if matches!(self.inner.decode(&mut cw, &[]), Ok(i) if i.corrected() <= 2) {
                return FIXED;
            }
        }
        if b.id_status == IdStatus::Inferred { BAD_ID } else { BAD_DATA }
    }

    /// A scan as read, before it goes to the placer (`t` in seconds).
    pub fn push_raw(&mut self, index: u64, t: f64, blocks: &[RawSyncBlock]) {
        let blocks = blocks
            .iter()
            .filter(|b| b.kind != SectorKind::Iti && b.kind != SectorKind::Main)
            .map(|b| RawB { pos: b.pos, kind: kind_code(b.kind), class: self.classify(b), payload: b.nbytes == 90 && b.kind != SectorKind::Subcode })
            .collect();
        self.raw.push_back(RawScan { index, t, blocks });
    }

    fn frame_of(&self, a: u32) -> i64 {
        (a as i64 - self.off as i64).div_euclid(self.tpf as i64)
    }

    /// A placed scan (from the placer fed with the scans given to [`Self::push_raw`]).
    pub fn apply(&mut self, p: Placed, off: u32) {
        self.off = off;
        while self.raw.front().is_some_and(|r| r.index < p.index) {
            self.raw.pop_front();
        }
        if self.raw.front().is_none_or(|r| r.index != p.index) {
            return;
        }
        let raw = self.raw.pop_front().unwrap();
        self.nscan += 1;
        let lookup: HashMap<u64, usize> = raw.blocks.iter().enumerate().map(|(i, b)| (b.pos.to_bits(), i)).collect();
        let mut cnt: HashMap<u32, usize> = HashMap::new();
        // (track, slot) read clean in this pass (both detectors may deliver a block)
        let mut clean_here: std::collections::HashSet<(u32, usize)> = std::collections::HashSet::new();
        let mut bad_here: Vec<(u32, u8)> = Vec::new();
        let mut row_slots = Box::new([NONE; NSLOT]);
        for (a, b) in &p.blocks {
            let i = lookup.get(&b.pos.to_bits()).copied();
            let mut cls = i.map(|i| raw.blocks[i].class).unwrap_or(if b.inner_clean { CLEAN } else { BAD_DATA });
            if b.inner_clean {
                cls = cls.max(FIXED);
            }
            let slot = match b.kind {
                SectorKind::Subcode => 169 + (b.syb as usize).min(11),
                _ => (b.syb as usize).min(168),
            };
            let c = self.tracks.entry(*a).or_insert_with(|| Box::new(Cells { best: [NONE; NSLOT], clean: [0; NSLOT], dec: [false; NSLOT], dt: None, dirty: false }));
            c.best[slot] = c.best[slot].max(cls);
            row_slots[slot] = row_slots[slot].max(cls);
            if matches!(b.kind, SectorKind::Audio | SectorKind::Video) {
                c.dt.get_or_insert_with(|| Box::new(DecodedTrack::new())).add_blocks(std::slice::from_ref(b));
                c.dirty = true;
            }
            if cls < FIXED && matches!(b.kind, SectorKind::Audio | SectorKind::Video) {
                bad_here.push((*a, slot as u8));
            }
            if cls == CLEAN && clean_here.insert((*a, slot)) {
                c.clean[slot] = c.clean[slot].saturating_add(1);
            }
            if b.kind == SectorKind::Subcode {
                if b.inner_clean && b.bytes[5] == 0x13 {
                    if let Some(tc) = parse_tc(&b.bytes[5..10]) {
                        let f = self.frame_of(*a);
                        self.tcs.insert(f, tc);
                    }
                }
            } else {
                *cnt.entry(*a).or_default() += 1;
            }
        }
        let dom = cnt.iter().max_by_key(|(a, n)| (**n, std::cmp::Reverse(**a))).map(|(a, _)| *a);
        // the head is told by the azimuth (parity) of the track it read; scans with
        // nothing placed: by the scan index parity, voted
        let head = match dom {
            Some(a) => {
                self.az_vote[((a as u64 + p.index) % 2) as usize] += 1;
                (a % 2) as usize
            }
            None => ((p.index + (self.az_vote[1] > self.az_vote[0]) as u64) % 2) as usize,
        };
        let mut st = [0u32; 4];
        for b in raw.blocks.iter().filter(|b| b.payload) {
            let k = if b.kind == 0 { 0 } else { 2 };
            st[k] += 1;
            st[k + 1] += (b.class >= FIXED) as u32;
        }
        let q = &mut self.sweep[head];
        q.push_back(Row { slots: row_slots, bad: bad_here });
        if q.len() > SWEEP_KEEP {
            q.pop_front();
        }
        self.stat.push_back(st);
        if self.stat.len() > 300 {
            self.stat.pop_front();
        }
        if let Some(pos) = p.pos {
            self.speed.push_back((raw.t, pos));
            if self.speed.len() > 120 {
                self.speed.pop_front();
            }
        }
        self.cur_track = dom.or(self.cur_track);
        self.last_t = raw.t;
        if self.nscan % 256 == 0 {
            self.flush();
        }
    }

    /// Run the track decoder on the tracks read since the last call (as `dvrf` decodes them,
    /// over every copy read), and drop the blocks of tracks the heads left far behind.
    pub fn flush(&mut self) {
        let opts = DecodeOptions::default();
        let here = self.cur_track.unwrap_or(0) as i64;
        for (&a, c) in self.tracks.iter_mut() {
            if c.dirty {
                c.dirty = false;
                // nothing to recover when every payload block was read good
                let todo = (2..=15).chain(19..=167).any(|s| c.best[s] < FIXED && !c.dec[s]);
                if let (true, Some(dt)) = (todo, c.dt.as_ref()) {
                    let mut d = (**dt).clone();
                    d.decode(&opts);
                    for (sec, s0) in [(&d.audio, 2), (&d.video, 19)] {
                        for (i, st) in sec.status.iter().enumerate() {
                            c.dec[s0 + i] |= st.good();
                        }
                    }
                }
            }
            if (a as i64 - here).abs() > 3000 {
                c.dt = None;
            }
        }
    }

    /// Tape speed (x normal play) and the heads' current position (ABST) from a line through
    /// the recent scans' positions.
    fn motion(&self) -> Option<(f64, f64)> {
        let v = &self.speed;
        let v: Vec<&(f64, f64)> = v.iter().filter(|x| self.last_t - x.0 < 0.5).collect();
        if v.len() < 8 {
            return None;
        }
        let n = v.len() as f64;
        let (mt, mp) = (v.iter().map(|x| x.0).sum::<f64>() / n, v.iter().map(|x| x.1).sum::<f64>() / n);
        let (mut sxy, mut sxx) = (0.0, 0.0);
        for x in &v {
            sxy += (x.0 - mt) * (x.1 - mp);
            sxx += (x.0 - mt) * (x.0 - mt);
        }
        if sxx <= 0.0 {
            return None;
        }
        let s = sxy / sxx;
        Some((s / self.tps, mp + s * (self.last_t - mt)))
    }

    fn tc_near(&self, f: i64, within: i64) -> Option<[u8; 4]> {
        let (lo, hi) = (self.tcs.range(..=f).next_back(), self.tcs.range(f..).next());
        let pick = match (lo, hi) {
            (Some(a), Some(b)) => if f - a.0 <= b.0 - f { a } else { b },
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => return None,
        };
        ((pick.0 - f).abs() <= within).then(|| {
            // count frames from the nearest one read (25/30 fps, no drop frame)
            let fps = if self.tpf == 12 { 25 } else { 30 } as i64;
            let [h, m, s, fr] = *pick.1;
            let t = ((h as i64 * 60 + m as i64) * 60 + s as i64) * fps + fr as i64 + (f - pick.0);
            let t = t.max(0);
            [(t / fps / 3600 % 24) as u8, (t / fps / 60 % 60) as u8, (t / fps % 60) as u8, (t % fps) as u8]
        })
    }

    pub fn render(&self, cv: &mut Canvas) {
        let (w, h) = (cv.w as i32, cv.h as i32);
        cv.rect(0, 0, w, h, BG);
        let motion = self.motion();
        let cur = motion.map(|m| m.1).or(self.cur_track.map(|a| a as f64));
        let tpf = self.tpf as i64;

        // ---- header
        let tc = cur.and_then(|c| self.tc_near(self.frame_of(c.round().max(0.0) as u32), 50));
        let tcs = tc.map_or("--:--:--:--".to_string(), |t| format!("{:02}:{:02}:{:02}:{:02}", t[0], t[1], t[2], t[3]));
        let sp = match motion {
            Some((s, _)) if s.abs() < 0.03 => "STILL".to_string(),
            Some((s, _)) => format!("{:+.2}X {}", s, if s > 0.0 { "FWD" } else { "REV" }),
            None => "--".to_string(),
        };
        let mut x = 10;
        x += cv.text(x, 8, "DVRF TAPE VIEW", TEXT, 2) + 24;
        x += cv.text(x, 8, &format!("TC {tcs}"), TEXT, 2) + 24;
        x += cv.text(x, 8, &format!("SPEED {sp}"), if motion.is_some_and(|m| m.0 < 0.0) { HEAD_COL[1] } else { TEXT }, 2) + 24;
        cv.text(x, 8, &format!("T {:.2}S", self.last_t), DIM, 2);
        let s: [u32; 4] = self.stat.iter().fold([0; 4], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]);
        let pc = |g: u32, n: u32| if n == 0 { "--".to_string() } else { format!("{:.1}%", 100.0 * g as f64 / n as f64) };
        // ---- layout
        let top = 46;
        let legend_h = 20;
        let prof_h = 96;
        let px0 = 10;
        let gl = 74;
        let hgap = 14;
        let tw = (w - px0 - gl - hgap - 10) / 2;
        let txs = [px0 + gl, px0 + gl + tw + hgap];
        let span_y = top + 12;
        let wf_y = span_y + 23;
        let wf_h = h - wf_y - prof_h - 30 - legend_h;
        // heads' position: below the middle in forward play (the tape read so far above it),
        // above it in reverse
        let dir = motion.map_or(0, |m| if m.0 > 0.03 { 1 } else if m.0 < -0.03 { -1 } else { 0 });
        // the slot each pixel column of a track row shows: the block under its centre
        let mut tslots: Vec<Option<usize>> = (0..tw)
            .map(|xx| {
                let u = (xx as f32 + 0.5) / tw as f32;
                (0..NSLOT).find(|&s| slot_u(s).is_some_and(|(a, b)| a <= u && u < b))
            })
            .collect();
        // 1 px gap where a sector starts (video, subcode)
        for s in [19, 169] {
            let x = (slot_u(s).unwrap().0 * tw as f32).round() as usize;
            tslots[x.min(tw as usize - 1)] = None;
        }
        let tc_label = |f: i64| match self.tc_near(f, 30) {
            Some(t) => format!("{:02}:{:02}:{:02}:{:02}", t[0], t[1], t[2], t[3]),
            None => format!("F{f}"),
        };

        // ---- sector spans over each head's column
        cv.text(px0, top, "TRACKS: 1 ROW = 1 TRACK PER HEAD, EACH FROM ENTRANCE (LEFT) TO EXIT (RIGHT)", TEXT, 1);
        let span = |cv: &mut Canvas, x0: i32, s0: usize, s1: usize, y: i32, hgt: i32, name: &str, col: Rgb| {
            // (after the gap pixel where a sector starts)
            let a = x0 + (slot_u(s0).unwrap().0 * tw as f32).round() as i32 + matches!(s0, 19 | 169) as i32;
            let b = x0 + (slot_u(s1).unwrap().1 * tw as f32).round() as i32;
            cv.frame(a, y, b - a, hgt, col);
            // the name, else its first letters, as far as they fit
            let fit = ((b - a - 2) / 6).max(0) as usize;
            let name: String = name.chars().take(fit).collect();
            if !name.is_empty() {
                cv.text((a + b) / 2 - text_w(&name, 1) / 2 + 1, y + (hgt - 7) / 2, &name, col, 1);
            }
        };
        for hd in 0..2 {
            let x0 = txs[hd];
            let l = format!("HEAD {} ({} TRACKS)", ["A", "B"][hd], ["EVEN", "ODD"][hd]);
            cv.text(x0 + tw / 2 - text_w(&l, 1) / 2, span_y - 1, &l, HEAD_COL[hd], 1);
            let sa = span_y + 9;
            span(cv, x0, 2, 15, sa, 11, "AUDIO", TEXT);
            span(cv, x0, 19, 167, sa, 11, "VIDEO", TEXT);
            span(cv, x0, 169, 180, sa, 11, "SUB", TEXT);
            cv.rect(x0, wf_y, tw, wf_h, PANEL);
        }

        // ---- tracks: one row per track pair, head A's (even) track left, head B's right
        // (a few rows of the tape ahead stay visible)
        let ytc = wf_y + wf_h / 2 + dir * (wf_h / 2 - 16);
        let mut vis = [0u64; 4];
        if let Some(c) = cur {
            let cp = (c / 2.0).floor() as i64;
            for y in wf_y..wf_y + wf_h {
                let pair = cp + (y - ytc) as i64;
                if pair < 0 {
                    continue;
                }
                let a0 = 2 * pair;
                if (a0 - self.off as i64).rem_euclid(tpf * 4) == 0 && y + 7 < wf_y + wf_h {
                    cv.rect(txs[0] - 5, y, 4, 1, DIM);
                    cv.text(px0, y, &tc_label(self.frame_of(a0 as u32)), DIM, 1);
                }
                for hd in 0..2 {
                    let a = (a0 + hd as i64) as u32;
                    let Some(t) = self.tracks.get(&a) else { continue };
                    for (xx, ss) in tslots.iter().enumerate() {
                        if let Some(col) = ss.and_then(|s| cell_rgb(t, s)) {
                            cv.put(txs[hd] + xx as i32, y, col);
                        }
                    }
                    for s in (2..=15).chain(19..=167) {
                        let i = if s <= 15 { 0 } else { 2 };
                        vis[i] += 1;
                        vis[i + 1] += (cell_rank(t, s) >= 3) as u64;
                    }
                    if self.cur_track == Some(a) {
                        cv.rect(txs[hd] - 3, y - 1, 2, 3, [255, 255, 255]);
                    }
                }
            }
        }
        cv.text(txs[0] - 13, ytc - 3, ">", TEXT, 1);
        cv.text(txs[1] + tw + 2, ytc - 3, "<", TEXT, 1);
        for hd in 0..2 {
            cv.frame(txs[hd] - 1, wf_y - 1, tw + 2, wf_h + 2, [60, 66, 78]);
        }
        let line2 = format!(
            "{}   LAST 1 S OF PASSES: AUDIO {} GOOD, VIDEO {} GOOD   TRACKS SHOWN: AUDIO {}, VIDEO {} RECOVERED",
            self.label,
            pc(s[1], s[0]),
            pc(s[3], s[2]),
            pc(vis[1] as u32, vis[0] as u32),
            pc(vis[3] as u32, vis[2] as u32)
        );
        cv.text(10, 28, &line2, DIM, 1);

        // ---- tracking profile per head (over the head passes of the last second), under its
        // column
        let colw = tw;
        for hd in 0..2 {
            let cx = txs[hd];
            let q = &self.sweep[hd];
            let py = wf_y + wf_h + 8;
            cv.rect(cx, py, colw, prof_h, PANEL);
            for g in [0.25, 0.5, 0.75] {
                cv.rect(cx, py + prof_h - (prof_h as f32 * g) as i32, colw, 1, [40, 45, 54]);
            }
            if hd == 0 {
                cv.text(cx - 30, py, "100%", DIM, 1);
                cv.text(cx - 24, py + prof_h / 2 - 3, "50%", DIM, 1);
                cv.text(cx - 18, py + prof_h - 7, "0%", DIM, 1);
            }
            let n = q.len().min(150);
            if n > 0 {
                let mut prev: Option<(i32, i32)> = None;
                // each pass's slots, with its bad blocks the track decoder recovered since
                let eff: Vec<Box<[u8; NSLOT]>> = q
                    .iter()
                    .rev()
                    .take(n)
                    .map(|r| {
                        let mut e = r.slots.clone();
                        for &(a, slot) in &r.bad {
                            let v = &mut e[slot as usize];
                            if *v < FIXED && self.tracks.get(&a).is_some_and(|t| t.dec[slot as usize]) {
                                *v = DEC_BIN;
                            }
                        }
                        e
                    })
                    .collect();
                // one bar per sync block, on its columns of the track view above
                for s0 in (2..=15).chain(19..=167).chain(169..=180) {
                    let (u0, u1) = slot_u(s0).unwrap();
                    // (after the gap pixel where a sector starts, as the track view)
                    let x0 = cx + (u0 * colw as f32).round() as i32 + matches!(s0, 19 | 169) as i32;
                    let x1 = cx + (u1 * colw as f32).round() as i32;
                    if x1 <= x0 {
                        continue;
                    }
                    // share of the passes per state, stacked from the bottom: clean,
                    // corrected, recovered by the track decoder, bad data, bad ID (the rest:
                    // nothing read); the line: the top of the corrected part (the pass alone)
                    let mut cnt = [0usize; 6];
                    for e in &eff {
                        cnt[e[s0] as usize] += 1;
                    }
                    let tot = n as f32;
                    let mut acc = 0.0;
                    let mut ytop = py + prof_h;
                    for (k, col) in [(CLEAN, GREEN[1]), (FIXED, GREEN[0]), (DEC_BIN, DECODED), (BAD_DATA, class_rgb(BAD_DATA)), (BAD_ID, class_rgb(BAD_ID))] {
                        let y0 = py + prof_h - ((acc / tot) * prof_h as f32).round() as i32;
                        acc += cnt[k as usize] as f32;
                        let y1 = py + prof_h - ((acc / tot) * prof_h as f32).round() as i32;
                        cv.rect(x0, y1, x1 - x0, y0 - y1, col);
                        if k == FIXED {
                            ytop = y1;
                        }
                    }
                    let pt = (x0, ytop);
                    if let Some(pp) = prev.filter(|_| !matches!(s0, 19 | 169)) {
                        cv.line(pp.0, pp.1, pt.0, pt.1, HEAD_COL[hd]);
                    }
                    cv.line(pt.0, pt.1, x1 - 1, pt.1, HEAD_COL[hd]);
                    prev = Some((x1 - 1, pt.1));
                }
            }
            cv.frame(cx - 1, py - 1, colw + 2, prof_h + 2, [60, 66, 78]);
            let ly = py + prof_h + 4;
            cv.text(cx, ly, "HEAD ENTERS", DIM, 1);
            let lbl = format!("HEAD {}: BLOCKS PER PASS, LAST 1 S", ["A", "B"][hd]);
            cv.text(cx + colw / 2 - text_w(&lbl, 1) / 2, ly, &lbl, HEAD_COL[hd], 1);
            cv.text(cx + colw - text_w("EXITS", 1), ly, "EXITS", DIM, 1);
        }

        // ---- legend
        let ly = h - legend_h + 6;
        let mut lx = txs[0];
        for (c, name) in [
            (GREEN[3], "CLEAN 3+ PASSES"),
            (GREEN[2], "2 PASSES"),
            (GREEN[1], "1 PASS"),
            (GREEN[0], "CORRECTED"),
            (DECODED, "DECODER FIXED"),
            (class_rgb(BAD_DATA), "BAD DATA"),
            (class_rgb(BAD_ID), "BAD ID+DATA"),
        ] {
            cv.rect(lx, ly, 10, 8, c);
            lx += 14 + cv.text(lx + 14, ly + 1, name, DIM, 1) + 14;
        }
    }
}

// ---------------------------------------------------------------------------------------
// Output
// ---------------------------------------------------------------------------------------

fn crc32(data: &[u8], mut c: u32) -> u32 {
    static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let t = TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for (n, e) in t.iter_mut().enumerate() {
            let mut c = n as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xEDB88320 ^ (c >> 1) } else { c >> 1 };
            }
            *e = c;
        }
        t
    });
    c = !c;
    for &b in data {
        c = t[((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);
    }
    !c
}

/// PNG (RGB, uncompressed deflate: simple and good enough for stills).
pub fn write_png(path: &Path, w: usize, h: usize, rgb: &[u8]) -> std::io::Result<()> {
    let mut raw = Vec::with_capacity((w * 3 + 1) * h);
    for y in 0..h {
        raw.push(0);
        raw.extend_from_slice(&rgb[y * w * 3..(y + 1) * w * 3]);
    }
    let mut z = vec![0x78, 0x01];
    let chunks: Vec<&[u8]> = raw.chunks(65535).collect();
    for (i, c) in chunks.iter().enumerate() {
        z.push((i + 1 == chunks.len()) as u8);
        z.extend_from_slice(&(c.len() as u16).to_le_bytes());
        z.extend_from_slice(&(!(c.len() as u16)).to_le_bytes());
        z.extend_from_slice(c);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &x in &raw {
        a = (a + x as u32) % 65521;
        b = (b + a) % 65521;
    }
    z.extend_from_slice(&((b << 16) | a).to_be_bytes());
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut chunk = |ty: &[u8], d: &[u8]| {
        out.extend_from_slice(&(d.len() as u32).to_be_bytes());
        out.extend_from_slice(ty);
        out.extend_from_slice(d);
        out.extend_from_slice(&crc32(d, crc32(ty, 0)).to_be_bytes());
    };
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&(w as u32).to_be_bytes());
    ihdr.extend_from_slice(&(h as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    chunk(b"IHDR", &ihdr);
    chunk(b"IDAT", &z);
    chunk(b"IEND", &[]);
    std::fs::write(path, out)
}

fn usage() -> ! {
    eprintln!(
        "usage: dvrf viz <file.trk>... [--fs HZ] [--ntsc] [--size WxH] [--fps N] [--rate X]\n\
         \x20      [--start SEC] [--dur SEC] [--mp4 FILE] [--ffmpeg PATH] [--png DIR [--png-every N]] [--raw]\n\
         Renders the head sweeps and the tape map of --trickplay dumps (several files: passes\n\
         over the same tape, accumulated). --rate: capture seconds per output second.\n\
         --raw: rgb24 frames on stdout, e.g. | ffplay -f rawvideo -pixel_format rgb24 -video_size 960x720 -framerate 25 -i -"
    );
    std::process::exit(2)
}

pub fn main(args: &[String]) {
    let mut inputs: Vec<PathBuf> = Vec::new();
    let mut fs = 80e6;
    let mut tpf = 12u32;
    let (mut w, mut h) = (960usize, 720usize);
    let mut fps = 25.0f64;
    let mut rate = 1.0f64;
    let (mut start, mut dur) = (0.0f64, f64::INFINITY);
    let mut mp4: Option<PathBuf> = None;
    let mut ffmpeg = std::env::var("DVRF_FFMPEG").unwrap_or_else(|_| "ffmpeg".into());
    let mut png: Option<PathBuf> = None;
    let mut png_every = 0usize;
    let mut raw = false;
    let mut it = args.iter();
    let num = |v: Option<&String>| -> f64 { v.and_then(|s| s.parse().ok()).unwrap_or_else(|| usage()) };
    while let Some(a) = it.next() {
        match a.as_str() {
            "--fs" => fs = num(it.next()),
            "--ntsc" => tpf = 10,
            "--fps" => fps = num(it.next()),
            "--rate" => rate = num(it.next()),
            "--start" => start = num(it.next()),
            "--dur" => dur = num(it.next()),
            "--mp4" => mp4 = it.next().map(PathBuf::from),
            "--ffmpeg" => ffmpeg = it.next().cloned().unwrap_or_else(|| usage()),
            "--png" => png = it.next().map(PathBuf::from),
            "--png-every" => png_every = num(it.next()) as usize,
            "--raw" => raw = true,
            "--size" => {
                let v = it.next().unwrap_or_else(|| usage());
                let (a, b) = v.split_once('x').unwrap_or_else(|| usage());
                (w, h) = (a.parse().unwrap_or_else(|_| usage()), b.parse().unwrap_or_else(|_| usage()));
            }
            s if s.starts_with('-') => usage(),
            s => inputs.push(PathBuf::from(s)),
        }
    }
    if inputs.is_empty() || (mp4.is_none() && png.is_none() && !raw) {
        usage();
    }
    if let Some(d) = &png {
        std::fs::create_dir_all(d).expect("create --png directory");
    }
    let mut ff: Option<Child> = mp4.as_ref().map(|out| {
        Command::new(&ffmpeg)
            .args(["-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", &format!("{w}x{h}"), "-framerate", &fps.to_string(), "-i", "-"])
            .args(["-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p"])
            .arg(out)
            .stdin(Stdio::piped())
            .spawn()
            .unwrap_or_else(|e| panic!("start {ffmpeg}: {e} (--ffmpeg PATH or DVRF_FFMPEG)"))
    });
    let stdout = std::io::stdout();
    let mut so = raw.then(|| stdout.lock());
    let mut viz = TapeViz::new(tpf, fs);
    let mut cv = Canvas::new(w, h);
    let dt = rate / fps;
    let mut next_t = start;
    let mut frames = 0usize;
    let mut t_base = 0.0;
    let mut emit = |viz: &mut TapeViz, cv: &mut Canvas, n: usize, frames: &mut usize| {
        viz.flush();
        viz.render(cv);
        for _ in 0..n {
            if let Some(c) = ff.as_mut() {
                c.stdin.as_mut().unwrap().write_all(&cv.px).expect("write to ffmpeg");
            }
            if let Some(s) = so.as_mut() {
                if s.write_all(&cv.px).is_err() {
                    std::process::exit(0); // player closed
                }
            }
            if let (Some(d), true) = (&png, png_every > 0 && *frames % png_every.max(1) == 0) {
                write_png(&d.join(format!("frame_{:06}.png", *frames)), cv.w, cv.h, &cv.px).expect("write png");
            }
            *frames += 1;
        }
    };
    for path in &inputs {
        let f = std::fs::File::open(path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
        let mut rd = ScanReader::new(BufReader::with_capacity(1 << 22, f));
        let mut placer = Placer::new(tpf, fs);
        let mut placed: Vec<Placed> = Vec::new();
        viz.label = path.file_name().map(|s| s.to_string_lossy().to_uppercase()).unwrap_or_default();
        let mut base: Option<f64> = None;
        let mut step = |viz: &mut TapeViz, placed: &mut Vec<Placed>, off: u32, frames: &mut usize| {
            for p in placed.drain(..) {
                viz.apply(p, off);
                let mut n = 0;
                while next_t <= viz.last_t {
                    if next_t >= start && next_t < start + dur {
                        n += 1;
                    }
                    next_t += dt;
                }
                if n > 0 {
                    emit(viz, &mut cv, n, frames);
                }
            }
        };
        while let Some((index, t, pa, blocks)) = rd.next_scan() {
            let b = *base.get_or_insert(t_base - t);
            viz.push_raw(index, t + b, &blocks);
            placer.push_scan(index, t, pa, blocks, &mut placed);
            step(&mut viz, &mut placed, placer.offset(), &mut frames);
        }
        placer.finish(&mut placed);
        step(&mut viz, &mut placed, placer.offset(), &mut frames);
        t_base = viz.last_t + 0.5;
        eprintln!("{}: {} head passes, up to {:.2} s, {} frames", path.display(), viz.nscan, viz.last_t, frames);
    }
    if let Some(d) = &png {
        viz.flush();
        viz.render(&mut cv);
        write_png(&d.join("last.png"), w, h, &cv.px).expect("write png");
    }
    if let Some(mut c) = ff {
        drop(c.stdin.take());
        let st = c.wait().expect("ffmpeg");
        if !st.success() {
            eprintln!("ffmpeg failed: {st}");
        }
    }
}
