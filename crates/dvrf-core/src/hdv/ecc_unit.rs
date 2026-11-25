//! HD2 ECC unit: 16 tracks x 139 main sync blocks, outer RS(139,121) over GF(256)
//! interleaved across the 16 tracks (IEC 61834-11 §6.2.3.5.3).
//!
//! Conventions
//! * A *row* is one main sync block, 111 bytes: 0-1 sync, 2 ID0 (Ftyp, Trp), 3 ID1 (SB
//!   number), 4 ID2 (OWP), 5..=100 the 96 data bytes, 101..=110 inner parity RS(109,99)
//!   over bytes 2..=100. The physical layer hands us rows whose inner code has already
//!   been decoded (`good[s]`).
//! * SB 0..=17 carry the outer parity (K17..K0), SB 18..=138 carry data D120..D0
//!   (Figure 8). The first byte of an SB's 96-byte area is the *SB header*, the rest is
//!   the 95-byte SB data.
//! * Codeword `n` (0..1536), array index `j` (0 = D120 ... 120 = D0, 121 = K17 ... 138 = K0):
//!   byte `b = n mod 96 + 5`, SB `s = 18 + j` (j < 121) or `j - 121` (j >= 121), track
//!   `t = (n div 96 * 5 + s * 11) mod 16`.
//! * Track number in the unit `t = 2 * (Trp mod 8) + (0 | 1)`; with ABST known,
//!   `t = ABST mod 16` and `unit = ABST div 16`.
//! * The *logical* data order of an ECC unit is track 0..15, SB 18..138 within a track.

use crate::ecc::rs::RsCode;

/// Bytes per main sync block row (including sync, ID and inner parity).
pub const ROW_LEN: usize = 111;
/// Main sync blocks per track.
pub const SBS_PER_TRACK: usize = 139;
/// Outer-parity SBs per track (SB 0..=17).
pub const PARITY_SBS: usize = 18;
/// Data SBs per track (SB 18..=138).
pub const DATA_SBS: usize = 121;
/// Tracks per ECC unit.
pub const TRACKS_PER_UNIT: usize = 16;
/// Outer codewords per ECC unit.
pub const CODEWORDS: usize = 1536;
/// SB header + SB data.
pub const SB_AREA: usize = 96;
/// Data SBs per ECC unit.
pub const UNIT_DATA_SBS: usize = TRACKS_PER_UNIT * DATA_SBS;

/// One track as delivered by the physical layer (inner-corrected rows).
#[derive(Clone, Debug, Default)]
pub struct Hd2TrackIn {
    /// Sync block rows indexed by SB number (0..139). Rows with `good == false` are ignored.
    pub rows: Vec<[u8; ROW_LEN]>,
    /// Per-row validity (inner decode succeeded / ID confirmed).
    pub good: Vec<bool>,
    /// Track pair number Trp[4:0] from the ID0 bytes, if known.
    pub trp: Option<u8>,
    /// Whether this is the second track of its pair (ABST bit 0 / ETN bit 0), if known.
    pub second_of_pair: Option<bool>,
    /// Absolute track number from the subcode (ABST / ETN), if known.
    pub abst: Option<u32>,
    /// Overwrite protection byte (ID2), if known.
    pub owp: Option<u8>,
}

impl Hd2TrackIn {
    /// Empty track (all rows bad).
    pub fn empty() -> Self {
        Hd2TrackIn { rows: vec![[0; ROW_LEN]; SBS_PER_TRACK], good: vec![false; SBS_PER_TRACK], ..Default::default() }
    }

    /// Number of good rows.
    pub fn good_rows(&self) -> usize {
        self.good.iter().filter(|&&g| g).count()
    }
}

/// Where outer codeword `n` stores array index `j`: `(track, sb, byte_in_row)`.
#[inline]
pub fn cw_location(n: usize, j: usize) -> (usize, usize, usize) {
    let s = if j < DATA_SBS { PARITY_SBS + j } else { j - DATA_SBS };
    let t = (n / 96 * 5 + s * 11) % TRACKS_PER_UNIT;
    (t, s, n % 96 + 5)
}

/// `cw_location` for all codewords as (grid row `t * SBS_PER_TRACK + s`, byte in SB area).
fn cw_locations() -> &'static [(u16, u8)] {
    static T: std::sync::OnceLock<Vec<(u16, u8)>> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut v = Vec::with_capacity(CODEWORDS * SBS_PER_TRACK);
        for n in 0..CODEWORDS {
            for j in 0..SBS_PER_TRACK {
                let (t, s, b) = cw_location(n, j);
                v.push(((t * SBS_PER_TRACK + s) as u16, (b - 5) as u8));
            }
        }
        v
    })
}

/// Statistics of one ECC unit decode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EccStats {
    /// Tracks that were present (bit t set).
    pub tracks_present: u16,
    /// Rows flagged bad on input (including whole missing tracks).
    pub rows_bad_in: u32,
    /// Bad *data* rows that the outer code recovered.
    pub rows_recovered: u32,
    /// Data rows still invalid after the outer decode.
    pub rows_lost: u32,
    /// Codewords with no erasure and an all-zero syndrome (no correction needed).
    pub cw_clean: u32,
    /// Codewords that needed (and got) correction.
    pub cw_corrected: u32,
    /// Codewords that could not be corrected.
    pub cw_failed: u32,
    /// Bytes changed in rows that the inner decoder had reported good.
    pub good_row_bytes_changed: u32,
}

/// A decoded ECC unit: 16 x 121 data SBs (96 bytes each: SB header + 95 data bytes) in
/// logical order, with per-SB validity.
#[derive(Clone, Debug)]
pub struct EccUnit {
    /// Absolute number of track 0 of this unit (`ABST & !15`), if known.
    pub abs_track: Option<u64>,
    /// Unit identifier: `ABST >> 4` when known, else `Trp >> 3` (2 bits, wraps).
    pub unit_id: u32,
    /// `16 * 121` SB areas, index `t * 121 + (s - 18)`.
    pub sbs: Vec<[u8; SB_AREA]>,
    /// Validity per SB.
    pub valid: Vec<bool>,
    pub stats: EccStats,
}

impl EccUnit {
    /// All-invalid unit (used when nothing could be decoded).
    pub fn blank(abs_track: Option<u64>, unit_id: u32) -> Self {
        EccUnit {
            abs_track,
            unit_id,
            sbs: vec![[0; SB_AREA]; UNIT_DATA_SBS],
            valid: vec![false; UNIT_DATA_SBS],
            stats: EccStats::default(),
        }
    }

    /// Number of valid data SBs.
    pub fn valid_count(&self) -> usize {
        self.valid.iter().filter(|&&v| v).count()
    }
}

/// Run the outer decode over 16 (possibly missing) tracks.
pub fn decode_unit(tracks: &[Option<Hd2TrackIn>; TRACKS_PER_UNIT], abs_track: Option<u64>, unit_id: u32) -> EccUnit {
    let _p = crate::prof::scope(crate::prof::Stage::OuterUnit);
    let code = RsCode::hdv_outer();
    let mut grid = vec![[0u8; SB_AREA]; TRACKS_PER_UNIT * SBS_PER_TRACK];
    let mut good = vec![false; TRACKS_PER_UNIT * SBS_PER_TRACK];
    let mut stats = EccStats::default();
    for (t, tr) in tracks.iter().enumerate() {
        if let Some(tr) = tr {
            stats.tracks_present |= 1 << t;
            for s in 0..SBS_PER_TRACK {
                if s < tr.rows.len() && tr.good.get(s).copied().unwrap_or(false) {
                    grid[t * SBS_PER_TRACK + s].copy_from_slice(&tr.rows[s][5..5 + SB_AREA]);
                    good[t * SBS_PER_TRACK + s] = true;
                }
            }
        }
    }
    stats.rows_bad_in = good.iter().filter(|&&g| !g).count() as u32;
    let mut lost = vec![false; grid.len()];
    let mut cw = [0u8; SBS_PER_TRACK];
    let mut loc = [(0usize, 0usize); SBS_PER_TRACK];
    let mut era = [0usize; SBS_PER_TRACK];
    let locs = cw_locations();
    for n in 0..CODEWORDS {
        let mut ne = 0;
        for j in 0..SBS_PER_TRACK {
            let (gi, b) = locs[n * SBS_PER_TRACK + j];
            let (gi, b) = (gi as usize, b as usize);
            loc[j] = (gi, b);
            cw[j] = grid[gi][b];
            if !good[gi] {
                era[ne] = j;
                ne += 1;
            }
        }
        if ne == 0 && code.is_valid(&cw) {
            stats.cw_clean += 1;
            continue;
        }
        let orig = cw;
        match code.decode(&mut cw, &era[..ne]) {
            Ok(_) => {
                stats.cw_corrected += 1;
                for j in 0..SBS_PER_TRACK {
                    if cw[j] != orig[j] {
                        let (gi, b) = loc[j];
                        grid[gi][b] = cw[j];
                        if good[gi] {
                            stats.good_row_bytes_changed += 1;
                        }
                    }
                }
            }
            Err(_) => {
                stats.cw_failed += 1;
                for &j in &era[..ne] {
                    lost[loc[j].0] = true;
                }
            }
        }
    }
    let mut unit = EccUnit::blank(abs_track, unit_id);
    for t in 0..TRACKS_PER_UNIT {
        for d in 0..DATA_SBS {
            let gi = t * SBS_PER_TRACK + PARITY_SBS + d;
            let i = t * DATA_SBS + d;
            unit.sbs[i] = grid[gi];
            let ok = good[gi] || !lost[gi];
            unit.valid[i] = ok;
            if ok && !good[gi] {
                stats.rows_recovered += 1;
            }
            if !ok {
                stats.rows_lost += 1;
            }
        }
    }
    unit.stats = stats;
    unit
}

/// Encode 16 x 121 data SB areas (logical order) into 16 tracks of 139 rows each:
/// computes the outer parity, ID bytes and the inner parity RS(109,99).
///
/// `unit_id` is `ABST >> 4` of the unit; the produced tracks carry `abst`, `trp`,
/// `second_of_pair` and `owp`.
pub fn encode_unit(sbs: &[[u8; SB_AREA]], unit_id: u32, ftyp: u8, owp: u8) -> Vec<Hd2TrackIn> {
    assert_eq!(sbs.len(), UNIT_DATA_SBS);
    let outer = RsCode::hdv_outer();
    let inner = RsCode::hdv_inner();
    let mut grid = vec![[0u8; SB_AREA]; TRACKS_PER_UNIT * SBS_PER_TRACK];
    for t in 0..TRACKS_PER_UNIT {
        for d in 0..DATA_SBS {
            grid[t * SBS_PER_TRACK + PARITY_SBS + d] = sbs[t * DATA_SBS + d];
        }
    }
    let mut cw = [0u8; SBS_PER_TRACK];
    for n in 0..CODEWORDS {
        for j in 0..DATA_SBS {
            let (t, s, b) = cw_location(n, j);
            cw[j] = grid[t * SBS_PER_TRACK + s][b - 5];
        }
        let (d, p) = cw.split_at_mut(DATA_SBS);
        outer.encode(d, p);
        for j in DATA_SBS..SBS_PER_TRACK {
            let (t, s, b) = cw_location(n, j);
            grid[t * SBS_PER_TRACK + s][b - 5] = cw[j];
        }
    }
    let mut out = Vec::with_capacity(TRACKS_PER_UNIT);
    for t in 0..TRACKS_PER_UNIT {
        let trp = (((unit_id & 3) << 3) as u8) | (t as u8 / 2);
        let mut rows = vec![[0u8; ROW_LEN]; SBS_PER_TRACK];
        for s in 0..SBS_PER_TRACK {
            let r = &mut rows[s];
            r[0] = 0x5F; // sync bytes are not modelled
            r[1] = 0xF8;
            r[2] = (ftyp << 5) | trp;
            r[3] = s as u8;
            r[4] = owp;
            r[5..5 + SB_AREA].copy_from_slice(&grid[t * SBS_PER_TRACK + s]);
            let (head, par) = r.split_at_mut(101);
            inner.encode(&head[2..101], &mut par[..10]);
        }
        out.push(Hd2TrackIn {
            rows,
            good: vec![true; SBS_PER_TRACK],
            trp: Some(trp),
            second_of_pair: Some(t & 1 == 1),
            abst: Some(unit_id.wrapping_mul(16).wrapping_add(t as u32)),
            owp: Some(owp),
        });
    }
    out
}

/// Groups a stream of tracks into ECC units and runs the outer decoder.
///
/// Tracks may arrive with gaps, in either pair order, and may be re-reads of the same
/// track (the better rows win). Tracks of an already finished unit are ignored.
#[derive(Default)]
pub struct EccUnitAssembler {
    cur: Option<Pending>,
    /// (key, unit_id) of the last finished unit.
    last: Option<(u64, u32)>,
    /// Tracks dropped because they belonged to a finished unit (or had no identity).
    pub stale_tracks: u64,
    /// Tracks merged into an already filled slot (re-reads).
    pub merged_tracks: u64,
    /// Units emitted so far.
    pub units: u64,
}

struct Pending {
    key: u64,
    from_abst: bool,
    unit_id: u32,
    tracks: [Option<Hd2TrackIn>; TRACKS_PER_UNIT],
    count: usize,
}

impl EccUnitAssembler {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed one track; returns the units that became complete (0, 1 or 2).
    pub fn push_track(&mut self, tr: Hd2TrackIn) -> Vec<EccUnit> {
        let mut out = Vec::new();
        let reference = self.cur.as_ref().map(|c| (c.key, c.unit_id)).or(self.last);
        // Unit key (monotonic), wire unit id and slot (None = pair order unknown, `pair` set).
        let (key, from_abst, unit_id, slot, pair) = match (tr.abst, tr.trp) {
            (Some(a), _) => ((a >> 4) as u64, true, a >> 4, Some((a & 15) as usize), 0),
            (None, Some(trp)) => {
                let uid = ((trp >> 3) & 3) as u32;
                let key = match reference {
                    Some((k, u)) => {
                        let d = (uid as i64 - (u & 3) as i64).rem_euclid(4) as u64;
                        if d == 3 {
                            self.stale_tracks += 1;
                            return out;
                        }
                        k + d
                    }
                    None => uid as u64,
                };
                let pair = (trp & 7) as usize;
                (key, false, uid, tr.second_of_pair.map(|sec| 2 * pair + sec as usize), pair)
            }
            (None, None) => {
                self.stale_tracks += 1;
                return out;
            }
        };
        match (&self.cur, self.last) {
            (Some(c), _) if key < c.key => {
                self.stale_tracks += 1;
                return out;
            }
            (None, Some((lk, _))) if key <= lk => {
                self.stale_tracks += 1;
                return out;
            }
            (Some(c), _) if key > c.key => out.push(self.finish_cur()),
            _ => {}
        }
        let c = self.cur.get_or_insert_with(|| Pending {
            key,
            from_abst,
            unit_id,
            tracks: Default::default(),
            count: 0,
        });
        let slot = match slot {
            Some(s) => s,
            None => {
                if c.tracks[2 * pair].is_none() { 2 * pair } else { 2 * pair + 1 }
            }
        };
        match &mut c.tracks[slot] {
            None => {
                c.tracks[slot] = Some(tr);
                c.count += 1;
            }
            Some(old) => {
                self.merged_tracks += 1;
                old.rows.resize(SBS_PER_TRACK, [0; ROW_LEN]);
                old.good.resize(SBS_PER_TRACK, false);
                for s in 0..SBS_PER_TRACK.min(tr.rows.len()).min(tr.good.len()) {
                    if tr.good[s] && !old.good[s] {
                        old.rows[s] = tr.rows[s];
                        old.good[s] = true;
                    }
                }
            }
        }
        if c.count == TRACKS_PER_UNIT {
            out.push(self.finish_cur());
        }
        out
    }

    /// Emit the pending (possibly incomplete) unit, if any.
    pub fn flush(&mut self) -> Vec<EccUnit> {
        if self.cur.is_some() { vec![self.finish_cur()] } else { Vec::new() }
    }

    fn finish_cur(&mut self) -> EccUnit {
        let c = self.cur.take().expect("pending unit");
        self.units += 1;
        self.last = Some((c.key, c.unit_id));
        let abs = if c.from_abst { Some(c.key * 16) } else { None };
        decode_unit(&c.tracks, abs, c.unit_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    fn random_unit(rng: &mut Rng) -> Vec<[u8; SB_AREA]> {
        (0..UNIT_DATA_SBS)
            .map(|_| {
                let mut a = [0u8; SB_AREA];
                for b in a.iter_mut() {
                    *b = rng.next() as u8;
                }
                a
            })
            .collect()
    }

    fn assemble(tracks: Vec<Hd2TrackIn>) -> Vec<EccUnit> {
        let mut asm = EccUnitAssembler::new();
        let mut out = Vec::new();
        for t in tracks {
            out.extend(asm.push_track(t));
        }
        out.extend(asm.flush());
        out
    }

    #[test]
    fn interleave_is_a_bijection() {
        let mut seen = vec![false; TRACKS_PER_UNIT * SBS_PER_TRACK * 96];
        for n in 0..CODEWORDS {
            for j in 0..SBS_PER_TRACK {
                let (t, s, b) = cw_location(n, j);
                let i = (t * SBS_PER_TRACK + s) * 96 + (b - 5);
                assert!(!seen[i]);
                seen[i] = true;
            }
        }
        assert!(seen.iter().all(|&x| x));
    }

    #[test]
    fn inner_rows_are_valid_codewords() {
        let mut rng = Rng(11);
        let tracks = encode_unit(&random_unit(&mut rng), 5, 0, 0x33);
        for t in &tracks {
            for r in &t.rows {
                assert!(RsCode::hdv_inner().is_valid(&r[2..111]));
            }
        }
    }

    #[test]
    fn clean_roundtrip() {
        let mut rng = Rng(1);
        let data = random_unit(&mut rng);
        let units = assemble(encode_unit(&data, 3, 0, 0));
        assert_eq!(units.len(), 1);
        assert_eq!(units[0].sbs, data);
        assert!(units[0].valid.iter().all(|&v| v));
        assert_eq!(units[0].abs_track, Some(48));
    }

    #[test]
    fn erased_rows_and_tracks_recovered() {
        let mut rng = Rng(2);
        let data = random_unit(&mut rng);
        let mut tracks = encode_unit(&data, 1, 0, 0);
        // Whole track 7 missing plus scattered bad rows in other tracks, at most
        // 18 erased bytes per codeword: track 7 costs ~8-9, add random rows.
        tracks.remove(7);
        for t in tracks.iter_mut() {
            for _ in 0..3 {
                let s = rng.below(SBS_PER_TRACK);
                t.good[s] = false;
                t.rows[s] = [0xEE; ROW_LEN];
            }
        }
        let units = assemble(tracks);
        assert_eq!(units.len(), 1);
        let u = &units[0];
        assert_eq!(u.stats.tracks_present.count_ones(), 15);
        // Anything claimed valid must be right.
        for i in 0..UNIT_DATA_SBS {
            if u.valid[i] {
                assert_eq!(u.sbs[i], data[i], "sb {i}");
            }
        }
        assert_eq!(u.stats.cw_failed, 0, "{:?}", u.stats);
        assert!(u.valid.iter().all(|&v| v));
        assert!(u.stats.rows_recovered > 100);
    }

    #[test]
    fn too_many_erasures_are_flagged_not_hidden() {
        let mut rng = Rng(3);
        let data = random_unit(&mut rng);
        let mut tracks = encode_unit(&data, 0, 0, 0);
        tracks.remove(9);
        tracks.remove(3);
        tracks.remove(0);
        let units = assemble(tracks);
        let u = &units[0];
        assert!(u.stats.cw_failed > 0);
        assert!(u.stats.rows_lost > 0);
        for i in 0..UNIT_DATA_SBS {
            if u.valid[i] {
                assert_eq!(u.sbs[i], data[i]);
            }
        }
    }

    #[test]
    fn units_split_and_duplicates_merge() {
        let mut rng = Rng(4);
        let d0 = random_unit(&mut rng);
        let d1 = random_unit(&mut rng);
        let mut t0 = encode_unit(&d0, 6, 0, 0);
        let t1 = encode_unit(&d1, 7, 0, 0);
        // Re-read of track 4 with rows 20..40 bad in the first read and all good in the second.
        let dup = t0[4].clone();
        for s in 20..40 {
            t0[4].good[s] = false;
        }
        // Drop abst so only Trp (+ pair order unknown) identifies tracks.
        let mut seq: Vec<Hd2TrackIn> = Vec::new();
        for mut t in t0.into_iter().chain(std::iter::once(dup)).chain(t1) {
            t.abst = None;
            t.second_of_pair = None;
            seq.push(t);
        }
        // Move the duplicate to the end of unit 0 (after track 15): it arrives late.
        let mut asm = EccUnitAssembler::new();
        let mut units = Vec::new();
        for t in seq {
            units.extend(asm.push_track(t));
        }
        units.extend(asm.flush());
        assert_eq!(units.len(), 2);
        assert_eq!(units[0].sbs, d0);
        assert_eq!(units[1].sbs, d1);
        assert_eq!(units[0].unit_id, 2);
        assert_eq!(units[1].unit_id, 3);
    }

    #[test]
    fn missing_tracks_do_not_merge_units() {
        let mut rng = Rng(5);
        let d0 = random_unit(&mut rng);
        let d1 = random_unit(&mut rng);
        let mut a = encode_unit(&d0, 10, 0, 0);
        let b = encode_unit(&d1, 11, 0, 0);
        a.truncate(13); // unit 10 lost its last three tracks
        let units = assemble(a.into_iter().chain(b).collect());
        assert_eq!(units.len(), 2);
        assert_eq!(units[0].stats.tracks_present.count_ones(), 13);
        assert_eq!(units[1].sbs, d1);
    }
}
