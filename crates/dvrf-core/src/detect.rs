//! Automatic per-track format detection with hysteresis.
//!
//! The read channel decodes every head pass with the *active* physical family (DV SD track
//! layout or HDV HD2) and, only when that yields (almost) no validated sync-block IDs, with
//! the other family as well (see [`crate::pipeline`]). The resulting per-track evidence is
//! fed, in input order, to a [`FormatTracker`], which keeps the active format and starts a
//! new *segment* only after `hysteresis` consecutive tracks confidently decode as another
//! format. Junk tracks (dropouts, edit points, blank tape) are neutral: they never switch
//! and never reset a pending switch.
//!
//! Tracks of a pending (not yet confirmed) switch are held back (at most `hysteresis`
//! tracks of latency). When the switch is confirmed they are released as part of the new
//! segment; if it is not confirmed they are released into the old one.
//!
//! Distinguished formats ([`DetectedFormat`]): DV SD 525-60 / 625-50, HDV HD1 720p60/50
//! (SD track layout carrying an MPEG-TS), HDV HD2 1080i60/50 (M0/M1 main sector).
//!
//! * Family: validated sync-block IDs (SD layout vs HD2 main sector).
//! * 525 vs 625 (DV SD, and HD1 which shares the SD layout): 50/60 flag of the AAUX source
//!   pack (confirmed on a 625-50 capture; the 525 value is per the standard and untested),
//!   falling back to the track pair number (>= 5 only exists at 625-50). Tracks without such
//!   evidence are ambiguous: they neither support nor oppose a 525/625 switch.
//! * HD1 vs DV SD: AP2 (application ID of the video area, Table 5 of IEC 61834-11) lives in
//!   the ITI/TIA area and the DIF header, neither of which the phy decodes yet. Instead the
//!   content of the video sector is tested for the DTV/HD1 mapping of IEC 61834-10 clause 5
//!   (5_SB units of two TS packets with a 3-byte timestamp header, sync byte removed): a track
//!   is HD1 if enough packets have plausible TS headers and timestamps. UNTESTED on real HD1
//!   tape (no capture available); covered by synthetic unit tests only. TODO: replace/confirm
//!   with AP2 once the ITI sector is decoded.
//! * HD2 1080i60 vs 1080i50: the phy cannot tell. Until the payload layer reports the MPEG
//!   frame rate with [`FormatTracker::report_rate`] (via `Decoder::report_hd2_rate`) the rate
//!   is *assumed* 60; the first report resolves the assumption in place (no new segment) and a
//!   later confirmed change of the reported rate is treated like any other format change.

use crate::format::System;
use crate::pipeline::{Family, TrackOutput};
use crate::track::DecodedTrack;
use crate::track::hd2::Hd2Track;

/// Content family of a format (independent of the 50/60 Hz system).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// DV SD (IEC 61834-2).
    Sd,
    /// HDV HD1, 720p (SD track layout, MPEG-TS in the video sector).
    Hd1,
    /// HDV HD2, 1080i (main sector).
    Hd2,
}

/// Physical/logical format of a track or segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum DetectedFormat {
    /// No signal / not (yet) known.
    #[default]
    Unknown,
    /// DV SD 525-60.
    DvSd525,
    /// DV SD 625-50.
    DvSd625,
    /// HDV HD1 720p/60 (525-60 family).
    Hdv1_720p60,
    /// HDV HD1 720p/50 (625-50 family).
    Hdv1_720p50,
    /// HDV HD2 1080i/60 (also the assumed value while the rate is unknown).
    Hdv2_1080i60,
    /// HDV HD2 1080i/50.
    Hdv2_1080i50,
}

impl DetectedFormat {
    pub fn new(kind: Kind, sys: System) -> Self {
        use DetectedFormat::*;
        match (kind, sys) {
            (Kind::Sd, System::Sd525_60) => DvSd525,
            (Kind::Sd, System::Sd625_50) => DvSd625,
            (Kind::Hd1, System::Sd525_60) => Hdv1_720p60,
            (Kind::Hd1, System::Sd625_50) => Hdv1_720p50,
            (Kind::Hd2, System::Sd525_60) => Hdv2_1080i60,
            (Kind::Hd2, System::Sd625_50) => Hdv2_1080i50,
        }
    }
    pub fn name(&self) -> &'static str {
        match self {
            DetectedFormat::Unknown => "unknown",
            DetectedFormat::DvSd525 => "DV SD 525-60",
            DetectedFormat::DvSd625 => "DV SD 625-50",
            DetectedFormat::Hdv1_720p60 => "HDV HD1 720p/60",
            DetectedFormat::Hdv1_720p50 => "HDV HD1 720p/50",
            DetectedFormat::Hdv2_1080i60 => "HDV HD2 1080i/60",
            DetectedFormat::Hdv2_1080i50 => "HDV HD2 1080i/50",
        }
    }
    pub fn kind(&self) -> Option<Kind> {
        use DetectedFormat::*;
        match self {
            Unknown => None,
            DvSd525 | DvSd625 => Some(Kind::Sd),
            Hdv1_720p60 | Hdv1_720p50 => Some(Kind::Hd1),
            Hdv2_1080i60 | Hdv2_1080i50 => Some(Kind::Hd2),
        }
    }
    /// 525-60 / 625-50 frame-rate family.
    pub fn system(&self) -> Option<System> {
        use DetectedFormat::*;
        match self {
            Unknown => None,
            DvSd525 | Hdv1_720p60 | Hdv2_1080i60 => Some(System::Sd525_60),
            DvSd625 | Hdv1_720p50 | Hdv2_1080i50 => Some(System::Sd625_50),
        }
    }
    pub fn is_sd(&self) -> bool {
        self.kind() == Some(Kind::Sd)
    }
    pub fn is_hd2(&self) -> bool {
        self.kind() == Some(Kind::Hd2)
    }
    /// DV SD system (None for anything but DV SD).
    pub fn sd_system(&self) -> Option<System> {
        if self.is_sd() { self.system() } else { None }
    }
    /// Physical read-channel family needed for this format.
    pub fn family(&self) -> Option<Family> {
        match self.kind()? {
            Kind::Sd | Kind::Hd1 => Some(Family::Sd),
            Kind::Hd2 => Some(Family::Hd2),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DetectConfig {
    /// Detect automatically (false = the configured format is forced for the whole input).
    pub auto: bool,
    /// Consecutive confident tracks of another format needed to switch.
    pub hysteresis: usize,
    /// Minimum number of validated sync-block IDs for a track to count as that format.
    pub valid_score: u32,
    /// Minimum number of plausible TS packets for an SD-layout track to count as HD1.
    pub hd1_packets: u32,
}

impl Default for DetectConfig {
    fn default() -> Self {
        DetectConfig { auto: false, hysteresis: 20, valid_score: 12, hd1_packets: 16 }
    }
}

/// 525/625 evidence of an SD-layout track: 50/60 flag of the AAUX source pack (bit 5 of PC3),
/// else track pair number evidence.
pub fn sd_system_hint(t: &DecodedTrack) -> Option<System> {
    let mut v = [0u32; 2]; // [525, 625]
    // AAUX: sync blocks 2..10 carry one 5-byte pack each; AS (source) pack header 0x50
    for i in 0..9 {
        if t.audio.status[i].good() {
            let d = &t.audio.data[i];
            if d[0] == 0x50 {
                v[((d[3] >> 5) & 1) as usize] += 1; // PC3 = 1 | ML | 50/60 | STYPE
            }
        }
    }
    if v[0] + v[1] > 0 {
        return Some(if v[1] > v[0] { System::Sd625_50 } else { System::Sd525_60 });
    }
    if t.track_pair.is_some_and(|p| p >= 5) || t.seq.is_some_and(|s| s >= 10 && s != 15) {
        return Some(System::Sd625_50);
    }
    None
}

/// Number of video-sector 5_SB-unit TS packets (IEC 61834-10 clause 5: SB_extra_header byte,
/// then two 3-byte-timestamp + 187-byte packets per five sync blocks, TS sync byte removed)
/// whose headers look like MPEG-TS: transport_error 0, scrambling 00, adaptation_field_control
/// != 00 and a timestamp below one drum revolution (180180 ticks of 27 MHz). Random DV video
/// data passes ~6.5 % of the time per packet.
pub fn hd1_packet_count(t: &DecodedTrack) -> u32 {
    let mut n = 0;
    // units 2..26 = sync blocks 31..155 (normal-play area); row = syb - 19
    for u in 2..27usize {
        let r0 = 5 * u + 2;
        if !(0..5).all(|i| t.video.status[r0 + i].good()) {
            continue;
        }
        let mut st = [0u8; 380];
        for i in 0..5 {
            st[i * 76..(i + 1) * 76].copy_from_slice(&t.video.data[r0 + i][1..77]);
        }
        for p in 0..2 {
            let ts = &st[p * 190..p * 190 + 190];
            let tsl = ((ts[0] as u32) << 16 | (ts[1] as u32) << 8 | ts[2] as u32) & 0x3_FFFF;
            let ok = ts[3] & 0x80 == 0 && ts[5] >> 6 == 0 && (ts[5] >> 4) & 3 != 0 && tsl < 180_180;
            n += ok as u32;
        }
    }
    n
}

/// What one track looks like, as seen by the tracker.
#[derive(Clone, Copy, Debug)]
enum Ev {
    None,
    Fmt(Kind, Option<System>),
}

/// Family (phy hint) a track's evidence points to (None for junk).
pub fn evidence_family(o: &TrackOutput, cfg: &DetectConfig) -> Option<Family> {
    if o.hd2_score >= cfg.valid_score && o.hd2_score > o.sd_score {
        Some(Family::Hd2)
    } else if o.sd_score >= cfg.valid_score {
        Some(Family::Sd)
    } else {
        None
    }
}

struct Run {
    kind: Kind,
    n: usize,
    /// votes for [525, 625] from tracks that carry a system hint
    v: [u32; 2],
}

pub struct FormatTracker {
    cfg: DetectConfig,
    active: Option<DetectedFormat>,
    /// the system of `active` was assumed (no evidence yet)
    assumed: bool,
    segment: u32,
    run: Option<Run>,
    /// tracks held back while a switch (or the initial format) is pending; bool = system ambiguous
    held: Vec<(TrackOutput, bool)>,
    change: Option<(DetectedFormat, DetectedFormat)>,
    reported_rate: Option<System>,
}

impl FormatTracker {
    pub fn new(cfg: DetectConfig, forced: Option<DetectedFormat>) -> Self {
        FormatTracker {
            cfg,
            active: forced,
            assumed: false,
            segment: 0,
            run: None,
            held: Vec::new(),
            change: forced.map(|f| (DetectedFormat::Unknown, f)),
            reported_rate: None,
        }
    }

    pub fn active(&self) -> DetectedFormat {
        self.active.unwrap_or_default()
    }

    /// The payload layer reports the HD2 frame rate it sees (MPEG frame_rate_code / AUX packs):
    /// `Sd525_60` = 1080i/59.94, `Sd625_50` = 1080i/50. Applies to tracks pushed from now on.
    pub fn report_rate(&mut self, s: System) {
        self.reported_rate = Some(s);
    }

    fn evidence(&self, o: &TrackOutput) -> Ev {
        let c = &self.cfg;
        if o.hd2_score >= c.valid_score && o.hd2_score > o.sd_score {
            Ev::Fmt(Kind::Hd2, self.reported_rate)
        } else if o.sd_score >= c.valid_score {
            if o.hd1_packets >= c.hd1_packets {
                Ev::Fmt(Kind::Hd1, o.sd_system_hint)
            } else {
                Ev::Fmt(Kind::Sd, o.sd_system_hint)
            }
        } else {
            Ev::None
        }
    }

    fn release(&mut self, mut o: TrackOutput, ambiguous: bool, out: &mut Vec<TrackOutput>) {
        let act = self.active();
        o.active_format = act;
        o.segment = self.segment;
        o.format_change = self.change.take();
        if ambiguous {
            o.detected_format = match (o.detected_format.kind(), act.system()) {
                (Some(k), Some(s)) if act.kind() == Some(k) => DetectedFormat::new(k, s),
                _ => o.detected_format,
            };
        }
        // keep the representation consistent with the segment format
        if act.is_hd2() {
            if o.hd2.is_none() {
                o.hd2 = Some(Hd2Track::new());
            }
        } else if act != DetectedFormat::Unknown {
            o.hd2 = None;
        }
        out.push(o);
    }

    fn flush_held(&mut self, out: &mut Vec<TrackOutput>) {
        for (o, amb) in std::mem::take(&mut self.held) {
            self.release(o, amb, out);
        }
    }

    fn confirm(&mut self, run: Run, out: &mut Vec<TrackOutput>) {
        let (sys, assumed) = if run.v[0] + run.v[1] == 0 {
            (self.reported_rate.filter(|_| run.kind == Kind::Hd2).unwrap_or(System::Sd525_60), self.reported_rate.is_none() || run.kind != Kind::Hd2)
        } else {
            (if run.v[1] > run.v[0] { System::Sd625_50 } else { System::Sd525_60 }, false)
        };
        let new = DetectedFormat::new(run.kind, sys);
        let from = self.active();
        if self.active.is_some() {
            self.segment += 1;
        }
        if from.kind() != Some(run.kind) {
            // a rate reported for the old content says nothing about the new one
            self.reported_rate = None;
        }
        self.active = Some(new);
        self.assumed = assumed;
        self.change = Some((from, new));
        self.flush_held(out);
    }

    fn vote(r: &mut Run, sys: Option<System>) {
        if let Some(s) = sys {
            r.v[(s == System::Sd625_50) as usize] += 1;
        }
    }

    /// Feed one track in input order; tracks that can be attributed are appended to `out`.
    pub fn push(&mut self, mut o: TrackOutput, out: &mut Vec<TrackOutput>) {
        let ev = if self.cfg.auto { self.evidence(&o) } else { Ev::None };
        o.detected_format = match ev {
            Ev::None => DetectedFormat::Unknown,
            Ev::Fmt(k, s) => DetectedFormat::new(k, s.unwrap_or(System::Sd525_60)),
        };
        if !self.cfg.auto {
            // forced format: every track is that format (not junk)
            o.detected_format = self.active();
            self.release(o, false, out);
            return;
        }
        let amb = matches!(ev, Ev::Fmt(_, None));
        let hyst = self.cfg.hysteresis.max(1);
        let Some(act) = self.active else {
            // initial format: first `hysteresis` consecutive tracks of one kind
            match ev {
                Ev::None => self.held.push((o, amb)),
                Ev::Fmt(kind, sys) => {
                    if self.run.as_ref().is_none_or(|r| r.kind != kind) {
                        self.run = Some(Run { kind, n: 0, v: [0; 2] });
                    }
                    let r = self.run.as_mut().unwrap();
                    r.n += 1;
                    Self::vote(r, sys);
                    self.held.push((o, amb));
                    if r.n >= hyst {
                        let run = self.run.take().unwrap();
                        self.confirm(run, out);
                    }
                }
            }
            return;
        };
        // an assumed system is resolved in place by the first evidence (no new segment)
        if self.assumed {
            if let Ev::Fmt(k, Some(s)) = ev {
                if Some(k) == act.kind() {
                    self.active = Some(DetectedFormat::new(k, s));
                    self.assumed = false;
                }
            }
        }
        let act = self.active.unwrap();
        #[derive(PartialEq)]
        enum C {
            Neutral,
            Support,
            Ambiguous,
            Oppose(Kind, Option<System>),
        }
        let class = match ev {
            Ev::None => C::Neutral,
            Ev::Fmt(k, s) => {
                if Some(k) == act.kind() {
                    match s {
                        None => C::Ambiguous,
                        Some(s) if Some(s) == act.system() => C::Support,
                        Some(s) => C::Oppose(k, Some(s)),
                    }
                } else {
                    C::Oppose(k, s)
                }
            }
        };
        let class = match class {
            // an ambiguous track neither supports nor opposes a pending system switch
            C::Ambiguous if self.run.as_ref().is_some_and(|r| Some(r.kind) == act.kind()) => C::Neutral,
            C::Ambiguous => C::Support,
            c => c,
        };
        match class {
            C::Neutral => {
                if self.run.is_some() {
                    self.held.push((o, amb));
                } else {
                    self.release(o, amb, out);
                }
            }
            C::Support | C::Ambiguous => {
                if self.run.take().is_some() {
                    self.flush_held(out);
                }
                self.release(o, amb, out);
            }
            C::Oppose(kind, sys) => {
                if self.run.as_ref().is_some_and(|r| r.kind != kind) {
                    self.run = None;
                    self.flush_held(out);
                }
                let r = self.run.get_or_insert(Run { kind, n: 0, v: [0; 2] });
                r.n += 1;
                Self::vote(r, sys);
                self.held.push((o, amb));
                if r.n >= hyst {
                    let run = self.run.take().unwrap();
                    self.confirm(run, out);
                }
            }
        }
    }

    /// End of input: attribute whatever is still held.
    pub fn finish(&mut self, out: &mut Vec<TrackOutput>) {
        if self.active.is_none() {
            if let Some(run) = self.run.take() {
                // short input: take the kind seen
                self.confirm(run, out);
                return;
            }
        }
        self.run = None;
        self.flush_held(out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phy::reader::TrackReport;
    use crate::phy::segment::TrackSpan;
    use crate::track::RowStatus;

    fn trk(index: u64, kind: Option<Kind>, sys: Option<System>) -> TrackOutput {
        let (sd, hd2, hd1) = match kind {
            None => (2, 1, 0),
            Some(Kind::Sd) => (100, 0, 0),
            Some(Kind::Hd1) => (100, 0, 40),
            Some(Kind::Hd2) => (0, 100, 0),
        };
        TrackOutput {
            index,
            span: TrackSpan { start: index * 1000, end: index * 1000 + 1000 },
            report: TrackReport::default(),
            blocks: Vec::new(),
            track: DecodedTrack::new(),
            hd2: (kind == Some(Kind::Hd2)).then(Hd2Track::new),
            family: if kind == Some(Kind::Hd2) { Family::Hd2 } else { Family::Sd },
            sd_score: sd,
            hd2_score: hd2,
            sd_system_hint: sys,
            hd1_packets: hd1,
            detected_format: DetectedFormat::Unknown,
            active_format: DetectedFormat::Unknown,
            segment: 0,
            format_change: None,
            extra: Vec::new(),
        }
    }

    fn auto() -> FormatTracker {
        FormatTracker::new(DetectConfig { auto: true, ..Default::default() }, None)
    }

    /// Run a track script through the tracker; returns released tracks.
    fn run(t: &mut FormatTracker, script: &[(Option<Kind>, Option<System>, usize)]) -> Vec<TrackOutput> {
        let mut out = Vec::new();
        let mut i = 0;
        for &(k, s, n) in script {
            for _ in 0..n {
                t.push(trk(i, k, s), &mut out);
                i += 1;
            }
        }
        t.finish(&mut out);
        out
    }

    fn segs(out: &[TrackOutput]) -> Vec<(u32, DetectedFormat, u64, u64)> {
        let mut v: Vec<(u32, DetectedFormat, u64, u64)> = Vec::new();
        for o in out {
            match v.last_mut() {
                Some(l) if l.0 == o.segment => l.3 = o.index,
                _ => v.push((o.segment, o.active_format, o.index, o.index)),
            }
        }
        v
    }

    const S60: Option<System> = Some(System::Sd525_60);
    const S50: Option<System> = Some(System::Sd625_50);

    #[test]
    fn sd_to_hd2_and_back_with_junk() {
        use Kind::*;
        let mut t = auto();
        let out = run(
            &mut t,
            &[(Some(Sd), S50, 50), (None, None, 3), (Some(Hd2), None, 60), (None, None, 5), (Some(Hd2), None, 10), (Some(Sd), S50, 40)],
        );
        assert_eq!(out.len(), 50 + 3 + 60 + 5 + 10 + 40);
        assert!(out.windows(2).all(|w| w[1].index == w[0].index + 1));
        let s = segs(&out);
        // junk before the switch stays with the old segment, the pending window joins the new one
        assert_eq!(s[0], (0, DetectedFormat::DvSd625, 0, 52));
        assert_eq!(s[1], (1, DetectedFormat::Hdv2_1080i60, 53, 127));
        assert_eq!(s[2], (2, DetectedFormat::DvSd625, 128, 167));
        assert_eq!(s.len(), 3);
        assert_eq!(out[0].format_change, Some((DetectedFormat::Unknown, DetectedFormat::DvSd625)));
        assert_eq!(out[53].format_change, Some((DetectedFormat::DvSd625, DetectedFormat::Hdv2_1080i60)));
        // HD2 segment tracks carry hd2 data, SD ones do not
        assert!(out.iter().all(|o| o.hd2.is_some() == o.active_format.is_hd2()));
    }

    #[test]
    fn short_glitch_does_not_switch() {
        use Kind::*;
        let mut t = auto();
        let out = run(&mut t, &[(Some(Sd), S50, 40), (Some(Hd2), None, 10), (Some(Sd), S50, 40), (Some(Hd2), None, 19), (Some(Sd), S50, 5)]);
        assert_eq!(segs(&out).len(), 1);
        assert_eq!(out.len(), 114);
    }

    #[test]
    fn pal_ntsc_switch() {
        use Kind::*;
        let mut t = auto();
        // ambiguous (no hint) tracks inside the switch window are neutral
        let mut script = vec![(Some(Sd), S60, 30)];
        for _ in 0..30 {
            script.push((Some(Sd), S50, 1));
            script.push((Some(Sd), None, 1));
        }
        script.push((Some(Sd), S50, 5));
        let out = run(&mut t, &script);
        let s = segs(&out);
        assert_eq!(s.len(), 2, "{s:?}");
        assert_eq!(s[0].1, DetectedFormat::DvSd525);
        assert_eq!(s[1].1, DetectedFormat::DvSd625);
        assert_eq!(s[1].2, 30);
        // the same for HD1
        let mut t = auto();
        let out = run(&mut t, &[(Some(Hd1), S60, 30), (Some(Hd1), S50, 30)]);
        let s = segs(&out);
        assert_eq!((s[0].1, s[1].1), (DetectedFormat::Hdv1_720p60, DetectedFormat::Hdv1_720p50));
        assert_eq!(s[1].2, 30);
    }

    #[test]
    fn hd1_hd2_hd1() {
        use Kind::*;
        let mut t = auto();
        let out = run(&mut t, &[(Some(Hd1), S60, 25), (Some(Hd2), None, 25), (Some(Hd1), S60, 25), (Some(Sd), S60, 25)]);
        let f: Vec<_> = segs(&out).iter().map(|s| s.1).collect();
        assert_eq!(f, [DetectedFormat::Hdv1_720p60, DetectedFormat::Hdv2_1080i60, DetectedFormat::Hdv1_720p60, DetectedFormat::DvSd525]);
    }

    #[test]
    fn hd2_rate_reports() {
        use Kind::*;
        let mut t = auto();
        let mut out = Vec::new();
        for i in 0..30 {
            t.push(trk(i, Some(Hd2), None), &mut out);
        }
        assert_eq!(t.active(), DetectedFormat::Hdv2_1080i60); // assumed
        // first report resolves the assumption in place: no new segment
        t.report_rate(System::Sd625_50);
        for i in 30..40 {
            t.push(trk(i, Some(Hd2), None), &mut out);
        }
        assert_eq!(t.active(), DetectedFormat::Hdv2_1080i50);
        assert!(out.iter().all(|o| o.segment == 0));
        // a confirmed change of the reported rate splits
        t.report_rate(System::Sd525_60);
        for i in 40..70 {
            t.push(trk(i, Some(Hd2), None), &mut out);
        }
        t.finish(&mut out);
        let s = segs(&out);
        assert_eq!(s.len(), 2, "{s:?}");
        // tracks released before the first report keep the assumed label, later ones carry the real rate
        assert_eq!(out[0].active_format, DetectedFormat::Hdv2_1080i60);
        assert_eq!(out[39].active_format, DetectedFormat::Hdv2_1080i50);
        assert_eq!(s[1].1, DetectedFormat::Hdv2_1080i60);
        assert_eq!(s[1].2, 40);
    }

    #[test]
    fn forced_never_switches() {
        use Kind::*;
        let mut t = FormatTracker::new(DetectConfig::default(), Some(DetectedFormat::DvSd625));
        let out = run(&mut t, &[(Some(Hd2), None, 60)]);
        assert_eq!(segs(&out).len(), 1);
        assert_eq!(out[0].active_format, DetectedFormat::DvSd625);
        assert!(out.iter().all(|o| o.hd2.is_none()));
    }

    /// Build a synthetic HD1-style video sector (5_SB units of two TS packets) and a random one.
    fn fill(t: &mut DecodedTrack, ts: bool) {
        let mut x = 0x1234_5678u32;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> 8) as u8
        };
        for u in 0..27 {
            let mut st = [0u8; 380];
            for b in st.iter_mut() {
                *b = rnd();
            }
            if ts {
                for p in 0..2 {
                    let o = p * 190;
                    let tsl = 1000 * (u as u32 + 1) + p as u32;
                    st[o] = (tsl >> 16) as u8 & 0x07;
                    st[o + 1] = (tsl >> 8) as u8;
                    st[o + 2] = tsl as u8;
                    st[o + 3] = 0x40 | 0x01; // pusi, PID hi
                    st[o + 4] = 0x00;
                    st[o + 5] = 0x10 | (rnd() & 0x0f); // payload only
                }
            }
            for i in 0..5 {
                let r = 5 * u + 2 + i;
                t.video.data[r][0] = 0x80;
                t.video.data[r][1..77].copy_from_slice(&st[i * 76..(i + 1) * 76]);
                t.video.status[r] = RowStatus::Clean;
            }
        }
    }

    #[test]
    fn hd1_packet_heuristic() {
        let mut t = DecodedTrack::new();
        fill(&mut t, true);
        assert_eq!(hd1_packet_count(&t), 50);
        let mut t = DecodedTrack::new();
        fill(&mut t, false);
        assert!(hd1_packet_count(&t) < 16, "{}", hd1_packet_count(&t));
    }
}
