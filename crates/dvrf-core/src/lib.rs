//! dvrf-core: format-agnostic core of the DV-family RF decoder.
//!
//! See `ARCHITECTURE.md` at the repository root for the overall design.

pub mod assemble;
pub mod detect;
pub mod dif;
pub mod ecc;
pub mod format;
pub mod hdv;
pub mod phy;
pub mod pipeline;
pub mod prof;
pub mod track;
