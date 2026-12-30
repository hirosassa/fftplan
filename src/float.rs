use core::fmt::Debug;
use core::ops::{Add, Mul, Neg, Sub};

use crate::{Complex, Direction, codelet};

/// Scalar type usable as the component of a [`crate::Complex`].
pub trait Float:
    Copy
    + Debug
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Neg<Output = Self>
    + Send
    + Sync
    + 'static
{
    const ZERO: Self;

    /// Converts an `f64` (used for accurate twiddle computation) to `Self`,
    /// rounding to nearest when `Self` is narrower.
    fn from_f64(x: f64) -> Self;

    /// `self * a + b`, fused where the target has a hardware FMA (otherwise two roundings,
    /// since software `fma` is far slower than a multiply and an add).
    #[must_use]
    fn mul_add(self, a: Self, b: Self) -> Self;

    /// 5-point DFT; scalar by default, overridden with a vector kernel where one exists.
    #[must_use]
    fn dft5(x: [Complex<Self>; 5], dir: Direction) -> [Complex<Self>; 5] {
        codelet::dft5(x, dir)
    }

    /// 7-point DFT (see [`Self::dft5`]).
    #[must_use]
    fn dft7(x: [Complex<Self>; 7], dir: Direction) -> [Complex<Self>; 7] {
        codelet::dft7(x, dir)
    }

    /// 11-point DFT (see [`Self::dft5`]).
    #[must_use]
    fn dft11(x: [Complex<Self>; 11], dir: Direction) -> [Complex<Self>; 11] {
        codelet::dft11(x, dir)
    }

    /// 13-point DFT (see [`Self::dft5`]).
    #[must_use]
    fn dft13(x: [Complex<Self>; 13], dir: Direction) -> [Complex<Self>; 13] {
        codelet::dft13(x, dir)
    }
}

impl Float for f64 {
    const ZERO: Self = 0.0;

    fn dft5(x: [Complex<Self>; 5], dir: Direction) -> [Complex<Self>; 5] {
        crate::simd::dft5(x, dir)
    }

    fn dft7(x: [Complex<Self>; 7], dir: Direction) -> [Complex<Self>; 7] {
        crate::simd::dft7(x, dir)
    }

    fn dft11(x: [Complex<Self>; 11], dir: Direction) -> [Complex<Self>; 11] {
        crate::simd::dft11(x, dir)
    }

    fn dft13(x: [Complex<Self>; 13], dir: Direction) -> [Complex<Self>; 13] {
        crate::simd::dft13(x, dir)
    }

    fn from_f64(x: f64) -> Self {
        x
    }

    fn mul_add(self, a: Self, b: Self) -> Self {
        if cfg!(any(target_feature = "fma", target_arch = "aarch64")) {
            f64::mul_add(self, a, b)
        } else {
            self * a + b
        }
    }
}

impl Float for f32 {
    const ZERO: Self = 0.0;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "documented round-to-nearest narrowing of precomputed f64 twiddles"
    )]
    fn from_f64(x: f64) -> Self {
        x as f32
    }

    fn mul_add(self, a: Self, b: Self) -> Self {
        if cfg!(any(target_feature = "fma", target_arch = "aarch64")) {
            f32::mul_add(self, a, b)
        } else {
            self * a + b
        }
    }
}
