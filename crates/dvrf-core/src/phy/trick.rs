//! Scan-agnostic block reader for trick play (search / slow / reverse modes).
//!
//! In trick play a head scan crosses several tracks, so the per-track line fit of
//! [`ReadChannel::read_track`] fails. Here every sync block is decoded on its own: sync
//! correlation peaks over the whole scan are probed (ID BCH), every validated block seeds a
//! local flywheel that walks to the neighbouring sync blocks of the same sector (nominal
//! bit distance, re-measured at every block it finds), and every block whose ID names the
//! expected sync block number is kept. Works for every SD sector (audio, video, subcode);
//! placing the blocks on absolute tracks is left to the caller (a scan carries blocks of
//! several tracks: the IDs' track pair number and the scan's head azimuth identify them).

use super::reader::{IdStatus, RawSyncBlock, ReadChannel};
use crate::format::SectorKind;

/// A candidate within this many bits of an already decoded block is that block.
const SAME_BITS: f64 = 30.0;
/// Consecutive undecodable blocks that end a flywheel walk.
const MAX_MISSES: u32 = 3;
/// Largest relative deviation of a measured block spacing from the channel's rate that is
/// still followed (head-to-tape speed differs by a few 0.1 % between play modes).
const RATE_TOL: f64 = 0.012;

impl ReadChannel {
    /// Decode every sync block of an SD head scan independently (see module docs). Blocks
    /// are appended to `out` (ID validated and naming the expected block; not necessarily
    /// inner-clean). Trains the channel's statistics on validated blocks (see
    /// [`Self::absorb_training`]). Returns the bit rate (samples per bit) measured between
    /// neighbouring blocks, if enough were found: in trick play the per-track read cannot
    /// measure it, and it differs from normal play.
    pub fn scan_blocks(&mut self, x: &[f32], out: &mut Vec<RawSyncBlock>) -> Option<f64> {
        if self.is_hd2() {
            return None;
        }
        let mut rates = Vec::new();
        let r0 = self.rate_now();
        let len = x.len() as f64;
        let thr = self.cfg.sync_thr;
        let mut seeds = Vec::new();
        let (mut hf, mut hd) = (Vec::new(), Vec::new());
        let tsync = crate::prof::start();
        self.det_primary().scan_pair(self.det_subcode(), x, 0.0, len, thr, 40.0 * r0, &mut hf, &mut hd);
        seeds.extend(hf.into_iter().map(|h| (h, false)));
        seeds.extend(hd.into_iter().map(|h| (h, true)));
        seeds.sort_by(|a, b| b.0.score.abs().total_cmp(&a.0.score.abs()));
        crate::prof::add(crate::prof::Stage::TrickSync, tsync);
        let mut taken: Vec<f64> = Vec::new();
        for (h, sub) in seeds {
            if covered(&taken, h.pos, r0) {
                continue;
            }
            let tp = crate::prof::start();
            let pr = self.probe_id_pub(x, h.pos, r0, sub);
            crate::prof::add(crate::prof::Stage::TrickProbe, tp);
            let Some((kind, syb)) = pr else { continue };
            let nb = super::reader::nbytes_of(kind, syb);
            let t0 = crate::prof::start();
            let mut b = self.trick_decode(x, h.pos, r0, nb, kind, syb);
            crate::prof::add(crate::prof::Stage::TrickSeed, t0);
            if !id_names(&b, kind, syb) {
                continue;
            }
            b.sync_score = h.score.abs();
            let p0 = self.last_refined().0;
            taken.push(h.pos);
            out.push(b);
            self.walk(x, kind, syb, p0, r0, &mut taken, out, &mut rates);
        }
        if rates.len() < 8 {
            return None;
        }
        rates.sort_by(f64::total_cmp);
        Some(rates[rates.len() / 2])
    }

    /// Flywheel from a decoded block to its neighbours in both directions.
    #[allow(clippy::too_many_arguments)]
    fn walk(&mut self, x: &[f32], kind: SectorKind, syb0: u8, pos0: f64, r0: f64, taken: &mut Vec<f64>, out: &mut Vec<RawSyncBlock>, rates: &mut Vec<f64>) {
        use super::reader::{bitpos, nbytes_of, syb_range};
        let len = x.len() as f64;
        let range = syb_range(kind);
        let det = if kind == SectorKind::Subcode { self.det_subcode().clone() } else { self.det_primary().clone() };
        for dir in [1i32, -1] {
            let (mut lsyb, mut lpos, mut rl) = (syb0, pos0, r0);
            let mut misses = 0;
            let mut s = syb0 as i32;
            loop {
                s += dir;
                if s < 0 || s > 255 || !range.contains(&(s as u8)) {
                    break;
                }
                let syb = s as u8;
                let (Some(b1), Some(b0)) = (bitpos(kind, syb), bitpos(kind, lsyb)) else { break };
                let dbits = b1 as f64 - b0 as f64;
                let pred = lpos + dbits * rl;
                let nb = nbytes_of(kind, syb);
                let span = (nb / 3 * 25) as f64 + 40.0;
                if pred - 20.0 * rl < 0.0 || pred + span * rl > len {
                    break;
                }
                if covered(taken, pred, r0) {
                    break; // another walk got here first
                }
                // search window: the rate error over this distance plus a few bits
                let w = 3.0 + (dbits.abs() * RATE_TOL * 0.5).min(12.0);
                let hit = det.best_in(x, pred - w * rl, pred + w * rl);
                let (p, score) = match hit {
                    Some(h) if h.score.abs() > 0.3 => (h.pos, h.score.abs()),
                    _ => (pred, 0.0),
                };
                let t0 = crate::prof::start();
                let mut b = self.trick_decode(x, p, rl, nb, kind, syb);
                let named = id_names(&b, kind, syb);
                crate::prof::add(if named { crate::prof::Stage::TrickWalk } else { crate::prof::Stage::TrickWalkMiss }, t0);
                if named {
                    b.sync_score = score;
                    let pr = self.last_refined().0;
                    let cand = (pr - lpos) / dbits;
                    if (cand / r0 - 1.0).abs() < RATE_TOL {
                        rl = cand;
                        if b.inner_clean && score > 0.0 {
                            rates.push(cand);
                        }
                    }
                    lpos = pr;
                    lsyb = syb;
                    taken.push(pr);
                    out.push(b);
                    misses = 0;
                } else {
                    misses += 1;
                    if misses >= MAX_MISSES {
                        break;
                    }
                }
            }
        }
    }

    /// `decode_refined` with the sector's equalizer set, never training.
    fn trick_decode(&mut self, x: &[f32], pos: f64, r: f64, nb: usize, kind: SectorKind, syb: u8) -> RawSyncBlock {
        // trains on the block if its ID checks (validated against `syb`) and it is clean or
        // nearly so: a reverse / slow capture can train the channel this way
        self.decode_with_sector_eq(x, pos, r, nb, kind, syb, true)
    }
}

fn covered(taken: &[f64], p: f64, r: f64) -> bool {
    taken.iter().any(|&q| (q - p).abs() < SAME_BITS * r)
}

/// The block's ID checks and carries sync block number `syb` of `kind`.
fn id_names(b: &RawSyncBlock, kind: SectorKind, syb: u8) -> bool {
    if b.id_status == IdStatus::Inferred {
        return false;
    }
    let s = if kind == SectorKind::Subcode { b.id[1] & 0x0f } else { b.id[1] };
    // decode_block demotes a corrected ID that disagrees with the hint to Inferred, and a
    // valid one that disagrees keeps the hint as syb: check the ID itself
    s == syb && (b.id_status == IdStatus::Ok || b.inner_clean)
}
