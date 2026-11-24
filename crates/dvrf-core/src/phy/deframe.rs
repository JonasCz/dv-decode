//! NRZ bits -> bytes: interleaved-NRZI decode, 24/25 extra-bit removal, de-randomization.

use crate::format::randomizer;

/// Decode one sync block from NRZ (magnetization) bits.
///
/// `a` must hold the block's bits starting two bits *before* the sync pattern
/// (`a[0..2]` = the last two bits of the preceding data, needed for I-NRZI) followed by
/// `nbytes / 3 * 25` bits. Writes `nbytes` bytes (positions 0,1 = raw sync data bits,
/// meaningless) and returns them de-randomized from position 2 on. `rel_bits` (same
/// indexing as `a`) gives per-bit reliabilities; per-byte minimum goes to `rel_bytes`.
pub fn deframe(a: &[u8], rel_bits: Option<&[f32]>, nbytes: usize, bytes: &mut [u8], rel_bytes: Option<&mut [f32]>) {
    let ncw = nbytes / 3;
    debug_assert!(a.len() >= 2 + ncw * 25);
    let d = |k: usize| a[k + 2] ^ a[k]; // d_k = a_k xor a_{k-2}, k relative to sync start
    let mut relb = [0f32; 111];
    let rl = |k: usize| -> f32 {
        match rel_bits {
            // I-NRZI: data bit depends on two NRZ bits
            Some(r) => r[k + 2].min(r[k]),
            None => 1e3,
        }
    };
    bytes[0] = 0;
    bytes[1] = 0;
    // codeword 0: 17 sync bits + byte 2
    let mut put = |pos: usize, start: usize, bytes: &mut [u8]| {
        let mut v = 0u8;
        let mut m = f32::INFINITY;
        for i in 0..8 {
            v = (v << 1) | d(start + i);
            m = m.min(rl(start + i));
        }
        bytes[pos] = v;
        relb[pos] = m;
    };
    put(2, 17, bytes);
    for c in 1..ncw {
        let base = c * 25 + 1;
        put(3 * c, base, bytes);
        put(3 * c + 1, base + 8, bytes);
        put(3 * c + 2, base + 16, bytes);
    }
    randomizer::apply_from_pos2(&mut bytes[2..nbytes]);
    if let Some(rb) = rel_bytes {
        rb[..nbytes].copy_from_slice(&relb[..nbytes]);
    }
}
