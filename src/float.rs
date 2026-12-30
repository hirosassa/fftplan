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

/// `a * b + c` with two roundings, used where there is no hardware FMA.
fn unfused_f64(a: f64, b: f64, c: f64) -> f64 {
    a * b + c
}

/// `a * b + c` with two roundings, used where there is no hardware FMA.
fn unfused_f32(a: f32, b: f32, c: f32) -> f32 {
    a * b + c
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
            unfused_f64(self, a, b)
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
            unfused_f32(self, a, b)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_unfused_fallbacks_compute_multiply_then_add() {
        // 2*3+4 = 10 distinguishes the operators from +, -, / and swapped operands.
        assert_eq!(unfused_f64(2.0, 3.0, 4.0), 10.0);
        assert_eq!(unfused_f32(2.0, 3.0, 4.0), 10.0);
        assert_eq!(unfused_f64(5.0, 0.5, -1.0), 1.5);
    }

    #[test]
    fn mul_add_agrees_with_the_unfused_formula_on_exact_inputs() {
        assert_eq!(<f64 as Float>::mul_add(2.0, 3.0, 4.0), 10.0);
        assert_eq!(<f32 as Float>::mul_add(2.0, 3.0, 4.0), 10.0);
    }
}
