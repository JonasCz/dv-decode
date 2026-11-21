//! Error-correcting codes used by IEC 61834 (DV) and relatives.
//!
//! * `gf`  — GF(2^8) (poly 0x11D) and GF(2^4) (poly 0x13) arithmetic, table based.
//! * `rs`  — Reed-Solomon encoder/decoder with errors-and-erasures decoding.
//! * `bch` — ID-part BCH(12,8,3) parity (two interleaved codewords per ID).

pub mod bch;
pub mod gf;
pub mod rs;

pub use bch::{IdCheck, id_check, id_parity, id_syndrome};
pub use gf::{GF16, GF256, Gf, Gf16, Gf256};
pub use rs::{DecodeInfo, RsCode, RsError};
