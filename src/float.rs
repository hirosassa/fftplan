use core::fmt::Debug;
use core::ops::{Add, Div, Mul, Neg, Sub};

/// Scalar type usable as the component of a [`crate::Complex`].
pub trait Float:
    Copy
    + Debug
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + Send
    + Sync
    + 'static
{
    const ZERO: Self;
    const ONE: Self;

    /// Converts an `f64` (used for accurate twiddle computation) to `Self`,
    /// rounding to nearest when `Self` is narrower.
    fn from_f64(x: f64) -> Self;

    #[must_use]
    fn abs(self) -> Self;
}

impl Float for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;

    fn from_f64(x: f64) -> Self {
        x
    }

    fn abs(self) -> Self {
        f64::abs(self)
    }
}

impl Float for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "documented round-to-nearest narrowing of precomputed f64 twiddles"
    )]
    fn from_f64(x: f64) -> Self {
        x as f32
    }

    fn abs(self) -> Self {
        f32::abs(self)
    }
}
