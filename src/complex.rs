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
