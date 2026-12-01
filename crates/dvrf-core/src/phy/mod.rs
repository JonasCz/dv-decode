//! Read channel: RF samples -> raw sync blocks.
//!
//! Everything here is parameterized by `sps` = samples per channel bit (fs / 41.85 MHz);
//! nothing assumes a particular ADC rate or bit depth (input is normalized `f32`).

pub mod deframe;
pub mod eq;
pub mod fused;
pub mod hpf;
pub mod input;
pub mod interp;
pub mod linalg;
pub mod reader;
pub mod segment;
pub mod sync;
pub mod trick;
pub mod viterbi;

pub use reader::{RawSyncBlock, ReadChannel, ReadConfig, TrackReport};

/// Input sample storage type: converted to the normalized `f32` domain (full scale ±1) on
/// load. `i16` holds every integer capture format up to 16 bits (8-bit formats shifted
/// left by 8, exact) at half the memory traffic of `f32`.
pub trait Sample: Copy + Send + Sync + 'static {
    fn f(self) -> f32;
    /// `[x[0].f(), .., x[7].f()]` as a vector (`x.len() >= 8`; same values as `f`).
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    fn load8(x: &[Self]) -> std::arch::x86_64::__m256;
}

impl Sample for f32 {
    #[inline(always)]
    fn f(self) -> f32 {
        self
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    fn load8(x: &[Self]) -> std::arch::x86_64::__m256 {
        let x = &x[..8];
        // SAFETY: bounds-checked 8-float slice; AVX is enabled for the whole build (cfg).
        unsafe { std::arch::x86_64::_mm256_loadu_ps(x.as_ptr()) }
    }
}

impl Sample for i16 {
    #[inline(always)]
    fn f(self) -> f32 {
        self as f32 * (1.0 / 32768.0)
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    fn load8(x: &[Self]) -> std::arch::x86_64::__m256 {
        use std::arch::x86_64::*;
        let x = &x[..8];
        // SAFETY: bounds-checked 8 x i16 (16-byte) slice; AVX2 is enabled for the whole
        // build (cfg). int -> float conversion is exact, then the same multiply as `f`.
        unsafe {
            let v = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(x.as_ptr() as *const __m128i)));
            _mm256_mul_ps(v, _mm256_set1_ps(1.0 / 32768.0))
        }
    }
}
pub use segment::{TrackSegmenter, TrackSpan};
