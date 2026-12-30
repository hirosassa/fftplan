use crate::{Complex, Error, Float};

/// Sign convention of the transform exponent, as in FFTW.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Direction {
    /// `exp(-2πi jk/n)`
    Forward,
    /// `exp(+2πi jk/n)`
    Backward,
}

/// Exact `usize` to `f64` conversion; sizes above `u32::MAX` are rejected rather than rounded.
pub(crate) fn usize_to_f64(n: usize) -> Result<f64, Error> {
    Ok(f64::from(u32::try_from(n).map_err(|_| Error::Overflow)?))
}

/// Returns `exp(±2πi k/n)` with `k` reduced modulo `n`.
///
/// The angle is evaluated in `f64` and narrowed afterwards so `f32` plans get
/// correctly rounded twiddles.
pub(crate) fn twiddle<T: Float>(k: usize, n: usize, dir: Direction) -> Result<Complex<T>, Error> {
    let k = k.checked_rem(n).ok_or(Error::InvalidLength)?;
    let k = usize_to_f64(k)?;
    let n = usize_to_f64(n)?;
    let exponent_sign = match dir {
        Direction::Forward => -1.0,
        Direction::Backward => 1.0,
    };
    let (sin, cos) = (exponent_sign * core::f64::consts::TAU * k / n).sin_cos();
    Ok(Complex::new(T::from_f64(cos), T::from_f64(sin)))
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test code")]
mod tests {
    use super::*;

    #[test]
    fn exponent_is_reduced_modulo_n_and_signed_by_direction() {
        // exp(-2*pi*i * 1/4) = -i, and k = 5 is the same point as k = 1 modulo 4.
        let w = twiddle::<f64>(5, 4, Direction::Forward).unwrap();
        assert!(w.re.abs() < 1e-15 && (w.im + 1.0).abs() < 1e-15, "{w:?}");
        let w = twiddle::<f64>(1, 4, Direction::Backward).unwrap();
        assert!(w.re.abs() < 1e-15 && (w.im - 1.0).abs() < 1e-15, "{w:?}");
    }

    #[test]
    fn a_zero_length_is_rejected_rather_than_dividing_by_zero() {
        assert_eq!(
            twiddle::<f64>(3, 0, Direction::Forward).unwrap_err(),
            Error::InvalidLength
        );
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn sizes_beyond_u32_are_rejected_instead_of_rounded() {
        let too_big = usize::try_from(u64::from(u32::MAX) + 1).unwrap();
        assert_eq!(usize_to_f64(too_big).unwrap_err(), Error::Overflow);
        assert_eq!(
            usize_to_f64(usize::try_from(u32::MAX).unwrap()).unwrap(),
            f64::from(u32::MAX)
        );
        assert_eq!(
            twiddle::<f64>(1, too_big, Direction::Forward).unwrap_err(),
            Error::Overflow
        );
    }
}
