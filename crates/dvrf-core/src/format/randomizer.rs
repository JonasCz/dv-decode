//! Data randomization (IEC 61834-1 5.1): XOR with the x^7+x^3+1 PRBS.
//!
//! The pattern starts at byte position 2 of every sync block with LFSR state
//! 0b0010100, producing 29h 7Dh 50h B7h 9Ch ACh … (verified against IEC 61834-2
//! tables 11/12/28). Index 0 of [`PATTERN`] corresponds to byte position 2.

/// Number of pattern bytes: enough for the 111-byte HDV main sync block (positions 2..=110);
/// 90-byte DV blocks use the first 88.
pub const PATTERN_LEN: usize = 109;

const fn build() -> [u8; PATTERN_LEN] {
    let mut out = [0u8; PATTERN_LEN];
    let mut s: u32 = 0b001_0100;
    let mut i = 0;
    while i < PATTERN_LEN * 8 {
        let bit = (s >> 6) & 1;
        out[i / 8] |= (bit as u8) << (7 - (i % 8));
        let fb = ((s >> 6) ^ (s >> 2)) & 1;
        s = ((s << 1) | fb) & 0x7f;
        i += 1;
    }
    out
}

/// Randomization bytes for byte positions 2..=89.
pub static PATTERN: [u8; PATTERN_LEN] = build();

/// De-randomize (or randomize — the operation is its own inverse) bytes starting at
/// byte position 2.
#[inline]
pub fn apply_from_pos2(bytes: &mut [u8]) {
    for (b, r) in bytes.iter_mut().zip(PATTERN.iter()) {
        *b ^= *r;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matches_spec_table() {
        let want = [0x29, 0x7D, 0x50, 0xB7, 0x9C, 0xAC, 0xC1, 0xB5, 0xD1, 0x91, 0x02, 0x4D];
        assert_eq!(&PATTERN[..12], &want);
        // table 12, byte positions 46.. and 89
        assert_eq!(PATTERN[46 - 2], 0xF7);
        assert_eq!(PATTERN[89 - 2], 0xBA);
        // IEC 61834-11 table 6
        assert_eq!(PATTERN[90 - 2], 0x32);
        assert_eq!(PATTERN[100 - 2], 0x2D);
        assert_eq!(PATTERN[101 - 2], 0xE7);
        assert_eq!(PATTERN[110 - 2], 0x70);
    }
}
