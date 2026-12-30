use core::fmt::Debug;
use core::ops::{Add, Mul, Neg, Sub};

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
}

impl Float for f64 {
    const ZERO: Self = 0.0;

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
