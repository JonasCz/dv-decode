//! Read channel: RF samples -> raw sync blocks.
//!
//! Everything here is parameterized by `sps` = samples per channel bit (fs / 41.85 MHz);
//! nothing assumes a particular ADC rate or bit depth (input is normalized `f32`).

pub mod deframe;
pub mod eq;
pub mod hpf;
pub mod interp;
pub mod linalg;
pub mod reader;
pub mod segment;
pub mod sync;
pub mod viterbi;

pub use reader::{RawSyncBlock, ReadChannel, ReadConfig, TrackReport};
pub use segment::{TrackSegmenter, TrackSpan};
