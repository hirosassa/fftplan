//! Bluestein's chirp-z algorithm: a length-`n` DFT as a convolution evaluated
//! with power-of-two FFTs, so any `n` (notably large primes) costs `O(n log n)`.

use crate::twiddle::{twiddle, usize_to_f64};
use crate::{Complex, Direction, Error, Float, Plan};

#[derive(Debug, Clone)]
pub(crate) struct Bluestein<T> {
    n: usize,
    /// `exp(±iπ j²/n)` for `j` in `0..n`.
    chirp: Vec<Complex<T>>,
    /// FFT of the conjugate-chirp convolution kernel, pre-scaled by `1/m`.
    kernel_spectrum: Vec<Complex<T>>,
    forward: Box<Plan<T>>,
    backward: Box<Plan<T>>,
}

impl<T: Float> Bluestein<T> {
    pub(crate) fn new(n: usize, dir: Direction) -> Result<Self, Error> {
        if n == 0 {
            return Err(Error::InvalidLength);
        }
        let two_n = n.checked_mul(2).ok_or(Error::Overflow)?;
        // j² mod 2n keeps the angle small and exact before the f64 sin/cos.
        let chirp = (0..n)
            .map(|j| {
                let j2 = j.checked_mul(j).ok_or(Error::Overflow)?;
                twiddle(
                    j2.checked_rem(two_n).ok_or(Error::InvalidLength)?,
                    two_n,
                    dir,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let m = two_n
            .checked_sub(1)
            .and_then(usize::checked_next_power_of_two)
            .ok_or(Error::Overflow)?;
        let forward = Box::new(Plan::new(m, Direction::Forward)?);
        let backward = Box::new(Plan::new(m, Direction::Backward)?);

        let mut kernel = vec![Complex::ZERO; m];
        for (j, w) in chirp.iter().enumerate() {
            *kernel.get_mut(j).ok_or(Error::Overflow)? = w.conj();
            if j > 0 {
                let mirrored = m.checked_sub(j).ok_or(Error::Overflow)?;
                *kernel.get_mut(mirrored).ok_or(Error::Overflow)? = w.conj();
            }
        }
        let mut kernel_spectrum = vec![Complex::ZERO; m];
        forward.execute(&kernel, &mut kernel_spectrum)?;
        let inv_m = T::from_f64(1.0 / usize_to_f64(m)?);
        for v in &mut kernel_spectrum {
            *v = v.scale(inv_m);
        }
        Ok(Self {
            n,
            chirp,
            kernel_spectrum,
            forward,
            backward,
        })
    }

    #[expect(
        clippy::arithmetic_side_effects,
        reason = "complex float math cannot overflow"
    )]
    pub(crate) fn execute(
        &self,
        input: &[Complex<T>],
        output: &mut [Complex<T>],
    ) -> Result<(), Error> {
        let m = self.kernel_spectrum.len();
        let mut padded = vec![Complex::ZERO; m];
        for ((slot, &x), &w) in padded.iter_mut().zip(input).zip(&self.chirp) {
            *slot = x * w;
        }
        let mut spectrum = vec![Complex::ZERO; m];
        self.forward.execute(&padded, &mut spectrum)?;
        for (s, &k) in spectrum.iter_mut().zip(&self.kernel_spectrum) {
            *s = *s * k;
        }
        self.backward.execute(&spectrum, &mut padded)?;
        for ((o, &c), &w) in output.iter_mut().zip(&padded).zip(&self.chirp) {
            *o = c * w;
        }
        debug_assert_eq!(output.len(), self.n);
        Ok(())
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test code")]
mod tests {
    use super::*;

    #[test]
    fn a_zero_length_is_rejected() {
        assert_eq!(
            Bluestein::<f64>::new(0, Direction::Forward).unwrap_err(),
            Error::InvalidLength
        );
    }

    #[test]
    fn length_one_is_the_identity() {
        let plan = Bluestein::<f64>::new(1, Direction::Forward).unwrap();
        let mut out = [Complex::ZERO];
        plan.execute(&[Complex::new(2.0, -3.0)], &mut out).unwrap();
        assert_eq!(out, [Complex::new(2.0, -3.0)]);
    }
}
