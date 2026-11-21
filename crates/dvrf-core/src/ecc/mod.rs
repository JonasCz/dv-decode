//! Error-correcting codes used by IEC 61834 (DV) and relatives.
//!
//! * `gf`  — GF(2^8) (poly 0x11D) and GF(2^4) (poly 0x13) arithmetic, table based.
//! * `rs`  — Reed-Solomon encoder/decoder with errors-and-erasures decoding.
//! * `bch` — ID-part BCH(12,8,3) parity (two interleaved codewords per ID).
