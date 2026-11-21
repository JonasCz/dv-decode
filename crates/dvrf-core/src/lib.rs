//! dvrf-core: format-agnostic core of the DV-family RF decoder.
//!
//! See `ARCHITECTURE.md` at the repository root for the overall design.

pub mod dif;
pub mod ecc;
pub mod format;
pub mod frame;
pub mod phy;
pub mod pipeline;
pub mod track;
