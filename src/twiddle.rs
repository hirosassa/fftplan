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
