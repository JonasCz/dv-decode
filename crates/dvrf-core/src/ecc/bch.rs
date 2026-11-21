//! ID-part BCH(12,8,3) with g(x) = x^4 + x + 1.
//!
//! The 24 ID bits (ID0, ID1, IDP) form two interleaved codewords:
//!
//! ```text
//! CW0: C14 C12 C10 C8 C6 C4 C2 C0 P6 P4 P2 P0   (even bits)
//! CW1: C15 C13 C11 C9 C7 C5 C3 C1 P7 P5 P3 P1   (odd bits)
//! ```
//!
//! where `C15..C8 = ID0`, `C7..C0 = ID1`, `P7..P0 = IDP` (MSB first). Minimum
//! distance 3, so each codeword corrects one bit error; a non-zero syndrome
//! that matches no single-bit pattern is reported as uncorrectable.

/// For each parity bit Pk (index k = 0..=7): mask over `C = ID0<<8 | ID1`.
const PARITY_MASK: [u16; 8] = [
    bits(&[12, 8, 6, 0]),            // P0
    bits(&[13, 9, 7, 1]),            // P1
    bits(&[14, 12, 10, 6, 2, 0]),    // P2
    bits(&[15, 13, 11, 7, 3, 1]),    // P3
    bits(&[14, 12, 8, 4, 2]),        // P4
    bits(&[15, 13, 9, 5, 3]),        // P5
    bits(&[14, 10, 6, 4]),           // P6
    bits(&[15, 11, 7, 5]),           // P7
];

const fn bits(list: &[u8]) -> u16 {
    let mut m = 0u16;
    let mut i = 0;
    while i < list.len() {
        m |= 1 << list[i];
        i += 1;
    }
    m
}

const NO_FIX: u32 = u32::MAX;

/// Syndrome (restricted to one codeword's parity bits) -> single-bit fix:
/// low 16 bits = data flip mask over C, bits 16..24 = IDP flip mask.
const FIX: [u32; 256] = build_fix();

const fn build_fix() -> [u32; 256] {
    let mut t = [NO_FIX; 256];
    t[0] = 0;
    let mut i = 0;
    while i < 16 {
        // syndrome caused by a flipped data bit i
        let mut s = 0u32;
        let mut k = 0;
        while k < 8 {
            if (PARITY_MASK[k] >> i) & 1 == 1 {
                s |= 1 << k;
            }
            k += 1;
        }
        t[s as usize] = 1 << i;
        i += 1;
    }
    let mut k = 0;
    while k < 8 {
        t[1 << k] = 1 << (16 + k);
        k += 1;
    }
    t
}

/// Compute IDP for the given ID0, ID1.
#[inline]
pub fn id_parity(id0: u8, id1: u8) -> u8 {
    let c = (u16::from(id0) << 8) | u16::from(id1);
    let mut p = 0u8;
    for (k, &m) in PARITY_MASK.iter().enumerate() {
        p |= (((c & m).count_ones() & 1) as u8) << k;
    }
    p
}

/// 8-bit syndrome: received IDP xor recomputed parity. Bits 0,2,4,6 belong to
/// CW0, bits 1,3,5,7 to CW1. Its popcount is a cheap confidence measure
/// (0 = clean; 1-2 = corrected single-bit errors; more = suspicious).
#[inline]
pub fn id_syndrome(id0: u8, id1: u8, idp: u8) -> u8 {
    idp ^ id_parity(id0, id1)
}

/// Outcome of checking an ID triple.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdCheck {
    /// Parity matches.
    Ok,
    /// One bit error was corrected in each of `bits` (1 or 2) codewords.
    Corrected { id0: u8, id1: u8, idp: u8, bits: u8 },
    /// A codeword has a syndrome matching no single-bit error.
    Uncorrectable,
}

/// Check (and if possible correct) an ID triple.
pub fn id_check(id0: u8, id1: u8, idp: u8) -> IdCheck {
    let s = id_syndrome(id0, id1, idp) as usize;
    if s == 0 {
        return IdCheck::Ok;
    }
    let fe = FIX[s & 0x55];
    let fo = FIX[s & 0xAA];
    if fe == NO_FIX || fo == NO_FIX {
        return IdCheck::Uncorrectable;
    }
    let fix = fe | fo;
    let c = ((u16::from(id0) << 8) | u16::from(id1)) ^ (fix as u16);
    IdCheck::Corrected {
        id0: (c >> 8) as u8,
        id1: c as u8,
        idp: idp ^ ((fix >> 16) as u8),
        bits: (fe != 0) as u8 + (fo != 0) as u8,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference implementation straight from the normative equations.
    fn ref_parity(id0: u8, id1: u8) -> u8 {
        let c = |i: u32| -> u8 {
            let v = (u16::from(id0) << 8) | u16::from(id1);
            ((v >> i) & 1) as u8
        };
        let p6 = c(14) ^ c(10) ^ c(6) ^ c(4);
        let p4 = c(14) ^ c(12) ^ c(8) ^ c(4) ^ c(2);
        let p2 = c(14) ^ c(12) ^ c(10) ^ c(6) ^ c(2) ^ c(0);
        let p0 = c(12) ^ c(8) ^ c(6) ^ c(0);
        let p7 = c(15) ^ c(11) ^ c(7) ^ c(5);
        let p5 = c(15) ^ c(13) ^ c(9) ^ c(5) ^ c(3);
        let p3 = c(15) ^ c(13) ^ c(11) ^ c(7) ^ c(3) ^ c(1);
        let p1 = c(13) ^ c(9) ^ c(7) ^ c(1);
        (p7 << 7) | (p6 << 6) | (p5 << 5) | (p4 << 4) | (p3 << 3) | (p2 << 2) | (p1 << 1) | p0
    }

    #[test]
    fn parity_matches_equations() {
        for v in 0..=0xFFFFu32 {
            let (a, b) = ((v >> 8) as u8, v as u8);
            assert_eq!(id_parity(a, b), ref_parity(a, b));
            assert_eq!(id_check(a, b, id_parity(a, b)), IdCheck::Ok);
        }
    }

    #[test]
    fn known_vector() {
        // ID0 = 0x03, ID1 = 112 (0x70).
        // C = 0000_0011 0111_0000: set bits 9,8,6,5,4.
        // P0 = C12^C8^C6^C0 = 0^1^1^0 = 0; P1 = C13^C9^C7^C1 = 0^1^0^0 = 1
        // P2 = C14^C12^C10^C6^C2^C0 = 1 ; P3 = C15^C13^C11^C7^C3^C1 = 0
        // P4 = C14^C12^C8^C4^C2 = 0 ; P5 = C15^C13^C9^C5^C3 = 1^1 = 0
        // P6 = C14^C10^C6^C4 = 0 ; P7 = C15^C11^C7^C5 = 1
        assert_eq!(id_parity(0x03, 112), 0b1000_0110);
    }

    #[test]
    fn corrects_all_single_bit_errors() {
        for v in (0..=0xFFFFu32).step_by(37) {
            let (a, b) = ((v >> 8) as u8, v as u8);
            let p = id_parity(a, b);
            // 24 single-bit errors
            for bit in 0..24 {
                let (mut ea, mut eb, mut ep) = (a, b, p);
                match bit {
                    0..=7 => eb ^= 1 << bit,
                    8..=15 => ea ^= 1 << (bit - 8),
                    _ => ep ^= 1 << (bit - 16),
                }
                assert_eq!(
                    id_check(ea, eb, ep),
                    IdCheck::Corrected { id0: a, id1: b, idp: p, bits: 1 },
                    "bit {bit} of {v:04x}"
                );
            }
        }
    }

    #[test]
    fn two_errors_in_different_codewords() {
        let (a, b) = (0x03, 112);
        let p = id_parity(a, b);
        // bit 0 (CW0) and bit 1 (CW1)
        assert_eq!(
            id_check(a, b ^ 0b11, p),
            IdCheck::Corrected { id0: a, id1: b, idp: p, bits: 2 }
        );
    }

    #[test]
    fn double_errors_in_one_codeword_never_ok_or_silent() {
        // Two errors in the same codeword: never reported Ok; and any "correction"
        // must differ from the original (d=3 cannot fix it).
        let (a, b) = (0xA5, 0x3C);
        let p = id_parity(a, b);
        let mut uncorr = 0;
        let mut total = 0;
        for i in 0..24u32 {
            for j in (i + 1)..24 {
                if i % 2 != j % 2 {
                    continue; // same codeword only (bit index parity within the 24-bit space)
                }
                let flip = |v: u32| -> (u8, u8, u8) {
                    let x = ((u32::from(a) << 16) | (u32::from(b) << 8) | u32::from(p)) ^ v;
                    ((x >> 16) as u8, (x >> 8) as u8, x as u8)
                };
                // bit layout above: bit n of IDP/ID1/ID0 -> parity n%2 = codeword
                let (ea, eb, ep) = flip((1 << i) | (1 << j));
                total += 1;
                match id_check(ea, eb, ep) {
                    IdCheck::Ok => panic!("double error accepted"),
                    IdCheck::Uncorrectable => uncorr += 1,
                    IdCheck::Corrected { id0, id1, .. } => assert!((id0, id1) != (a, b)),
                }
            }
        }
        assert!(total > 0 && uncorr <= total);
    }
}
