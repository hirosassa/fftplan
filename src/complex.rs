use crate::Float;
use core::ops::{Add, Mul, Neg, Sub};

/// A complex number with `re` and `im` components.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Complex<T> {
    pub re: T,
    pub im: T,
}

impl<T: Float> Complex<T> {
    pub const ZERO: Self = Self::new(T::ZERO, T::ZERO);

    #[must_use]
    pub const fn new(re: T, im: T) -> Self {
        Self { re, im }
    }

    /// Multiplies both components by the real scalar `k`.
    #[must_use]
    #[expect(clippy::arithmetic_side_effects, reason = "float math cannot overflow")]
    pub fn scale(self, k: T) -> Self {
        Self::new(self.re * k, self.im * k)
    }

    /// `self * k + acc` with one fused multiply-add per component.
    #[must_use]
    pub fn scale_add(self, k: T, acc: Self) -> Self {
        Self::new(self.re.mul_add(k, acc.re), self.im.mul_add(k, acc.im))
    }

    /// Complex conjugate.
    #[must_use]
    #[expect(clippy::arithmetic_side_effects, reason = "float math cannot overflow")]
    pub fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }

    /// Multiplies by `i` (a quarter turn, no multiplications).
    #[must_use]
    #[expect(clippy::arithmetic_side_effects, reason = "float math cannot overflow")]
    pub fn times_i(self) -> Self {
        Self::new(-self.im, self.re)
    }

    /// Multiplies by `-i`.
    #[must_use]
    #[expect(clippy::arithmetic_side_effects, reason = "float math cannot overflow")]
    pub fn times_neg_i(self) -> Self {
        Self::new(self.im, -self.re)
    }
}

impl<T: Float> Add for Complex<T> {
    type Output = Self;

    #[expect(clippy::arithmetic_side_effects, reason = "float math cannot overflow")]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl<T: Float> Sub for Complex<T> {
    type Output = Self;

    #[expect(clippy::arithmetic_side_effects, reason = "float math cannot overflow")]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }
}

impl<T: Float> Mul for Complex<T> {
    type Output = Self;

    #[expect(clippy::arithmetic_side_effects, reason = "float math cannot overflow")]
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}

impl<T: Float> Neg for Complex<T> {
    type Output = Self;

    #[expect(clippy::arithmetic_side_effects, reason = "float math cannot overflow")]
    fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(re: f64, im: f64) -> Complex<f64> {
        Complex::new(re, im)
    }

    #[test]
    fn arithmetic_follows_the_complex_field_rules() {
        let (a, b) = (c(1.0, 2.0), c(3.0, -1.0));
        assert_eq!(a + b, c(4.0, 1.0));
        assert_eq!(a - b, c(-2.0, 3.0));
        // (1 + 2i)(3 - i) = 3 - i + 6i - 2i^2 = 5 + 5i
        assert_eq!(a * b, c(5.0, 5.0));
        assert_eq!(-a, c(-1.0, -2.0));
    }

    #[test]
    fn negation_flips_both_components_even_when_only_one_is_nonzero() {
        assert_eq!(-c(0.0, 5.0), c(-0.0, -5.0));
        assert_eq!(-c(4.0, 0.0), c(-4.0, -0.0));
    }

    #[test]
    fn helpers_match_their_definitions() {
        let z = c(2.0, -3.0);
        assert_eq!(z.conj(), c(2.0, 3.0));
        assert_eq!(z.scale(2.0), c(4.0, -6.0));
        assert_eq!(z.times_i(), c(3.0, 2.0)); // i(2 - 3i) = 3 + 2i
        assert_eq!(z.times_neg_i(), c(-3.0, -2.0)); // -i(2 - 3i) = -3 - 2i
        assert_eq!(z.scale_add(2.0, c(1.0, 1.0)), c(5.0, -5.0));
    }
}
