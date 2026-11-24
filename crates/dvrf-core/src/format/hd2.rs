//! HDV HD2 (1080i) main-sector constants and inner code.
//!
//! Main sync block (111 bytes): 0-1 sync, 2 ID0 (Ftyp[2:0] | Trp[4:0]), 3 ID1 (sync block
//! number 0..138), 4 ID2 (OWP), 5..100 data (96), 101..110 inner parity (10). The inner code
//! RS(109,99) over GF(256) covers bytes 2..110 (ID included), first byte = highest power.

use crate::ecc::{GF256, RsCode};

/// Inner code RS(109,99), 10 parity bytes, roots alpha^0..alpha^9.
pub static HD2_INNER: RsCode = RsCode::new(109, 99, &GF256);

/// Inner codeword length (bytes 2..110 of the sync block).
pub const INNER_N: usize = 109;

#[inline]
pub fn inner() -> &'static RsCode {
    &HD2_INNER
}

/// Split ID0 into (Ftyp, track pair number).
#[inline]
pub fn split_id0(id0: u8) -> (u8, u8) {
    (id0 >> 5, id0 & 0x1f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_check() {
        let mut cw = [0u8; INNER_N];
        for (i, v) in cw.iter_mut().take(99).enumerate() {
            *v = (i as u8).wrapping_mul(37).wrapping_add(11);
        }
        let (d, p) = cw.split_at_mut(99);
        HD2_INNER.encode(d, p);
        let mut s = [0u8; 16];
        assert!(HD2_INNER.syndromes(&cw, &mut s));
        cw[40] ^= 0x55;
        cw[100] ^= 0x01;
        assert!(!HD2_INNER.syndromes(&cw, &mut s));
        let info = HD2_INNER.decode(&mut cw, &[]).unwrap();
        assert_eq!(info.corrected(), 2);
    }
}
